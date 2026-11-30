"""Quantitative evaluation of the DDColor colorization pipeline.

Runs the same DDColor inference path as app.py on a held-out set of color
images. Each ground-truth color image is converted to grayscale, colorized,
and compared against the original with two metrics:

- CIEDE2000 (Delta E 00): perceptual color difference in CIELAB space.
  Lower is better; 0 means identical. Roughly, <1 is imperceptible,
  1-2 small, 2-10 noticeable.
- LPIPS (alex): learned perceptual similarity. Lower is better; 0 means
  identical.

Results are written as a per-image CSV and a summary JSON.

Usage:
    python evaluate.py --data-dir /path/to/color/images
    python evaluate.py --data-dir datasets/kodak --max-images 10 --device cpu

The data directory should contain only the held-out color ground truths
(.png/.jpg/.jpeg/.bmp/.webp). Grayscale inputs are derived from them.
"""

import argparse
import csv
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", required=True,
                        help="Directory of held-out color ground-truth images.")
    parser.add_argument("--output-dir", default=str(ROOT / "evaluation"),
                        help="Where CSV/JSON results are written.")
    parser.add_argument("--ddcolor-root", default=str(ROOT / "services" / "ddcolor"),
                        help="Path to a checkout of the DDColor repo "
                             "(the services/ddcolor submodule).")
    parser.add_argument("--model-name", default="piddnad/ddcolor_paper_tiny",
                        help="Hugging Face model id, same as app.py.")
    parser.add_argument("--input-size", type=int, default=512,
                        help="Model input resolution, same as app.py.")
    parser.add_argument("--max-images", type=int, default=None,
                        help="Evaluate at most this many images.")
    parser.add_argument("--device", default=None, help="cpu or cuda (default: auto).")
    return parser.parse_args()


def load_colorizer(args, device):
    """Load DDColor exactly the way app.py does."""
    sys.path.insert(0, str(Path(args.ddcolor_root).resolve()))
    try:
        from ddcolor import ColorizationPipeline, DDColor
    except ImportError as error:
        raise SystemExit(
            f"Could not import DDColor from {args.ddcolor_root}: {error}\n"
            "Fetch the submodule first: git submodule update --init --recursive"
        )
    from huggingface_hub import PyTorchModelHubMixin

    class DDColorHF(DDColor, PyTorchModelHubMixin):
        def __init__(self, config=None, **kwargs):
            if isinstance(config, dict):
                kwargs = {**config, **kwargs}
            super().__init__(**kwargs)

    print(f"Loading {args.model_name} on {device}. First run downloads the model.")
    model = DDColorHF.from_pretrained(args.model_name).to(device).eval()
    return ColorizationPipeline(model, input_size=args.input_size, device=device)


def to_gray_bgr(img_bgr):
    """Grayscale 3-channel BGR, as an old scanned photo would look."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def delta_e_00(gt_rgb, pred_rgb):
    """Mean CIEDE2000 between two uint8 RGB images of equal shape."""
    from skimage.color import deltaE_ciede2000, rgb2lab

    gt_lab = rgb2lab(gt_rgb)
    pred_lab = rgb2lab(pred_rgb)
    return float(deltaE_ciede2000(gt_lab, pred_lab).mean())


def build_lpips(device):
    import lpips

    return lpips.LPIPS(net="alex", verbose=False).to(device)


def lpips_distance(loss_fn, gt_rgb, pred_rgb, device):
    gt = torch.from_numpy(gt_rgb).permute(2, 0, 1).unsqueeze(0).float() / 127.5 - 1.0
    pred = torch.from_numpy(pred_rgb).permute(2, 0, 1).unsqueeze(0).float() / 127.5 - 1.0
    with torch.no_grad():
        return float(loss_fn(gt.to(device), pred.to(device)).item())


def summarize(values):
    arr = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(arr.mean()),
        "std": float(arr.std()),
        "median": float(np.median(arr)),
        "min": float(arr.min()),
        "max": float(arr.max()),
    }


def main():
    args = parse_args()
    device = torch.device(args.device) if args.device else torch.device(
        "cuda" if torch.cuda.is_available() else "cpu")

    data_dir = Path(args.data_dir)
    if not data_dir.is_dir():
        raise SystemExit(f"Data directory not found: {data_dir}")
    image_paths = sorted(p for p in data_dir.iterdir()
                         if p.suffix.lower() in IMAGE_EXTS)
    if args.max_images:
        image_paths = image_paths[: args.max_images]
    if not image_paths:
        raise SystemExit(f"No images found in {data_dir}")

    colorizer = load_colorizer(args, device)
    lpips_fn = build_lpips(device)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for index, path in enumerate(image_paths, 1):
        gt_bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if gt_bgr is None:
            print(f"[{index}/{len(image_paths)}] Skipping unreadable file: {path.name}")
            continue
        started = time.time()
        pred_bgr = colorizer.process(to_gray_bgr(gt_bgr))

        gt_rgb = cv2.cvtColor(gt_bgr, cv2.COLOR_BGR2RGB)
        pred_rgb = cv2.cvtColor(pred_bgr, cv2.COLOR_BGR2RGB)

        de00 = delta_e_00(gt_rgb, pred_rgb)
        lpips_val = lpips_distance(lpips_fn, gt_rgb, pred_rgb, device)
        elapsed = time.time() - started

        rows.append({
            "image": path.name,
            "width": gt_bgr.shape[1],
            "height": gt_bgr.shape[0],
            "delta_e_00": round(de00, 4),
            "lpips_alex": round(lpips_val, 4),
            "seconds": round(elapsed, 2),
        })
        print(f"[{index}/{len(image_paths)}] {path.name}: "
              f"dE00={de00:.3f} LPIPS={lpips_val:.4f} ({elapsed:.1f}s)")

    if not rows:
        raise SystemExit("No images could be evaluated.")

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    csv_path = output_dir / f"results_{stamp}.csv"
    json_path = output_dir / f"results_{stamp}.json"

    with open(csv_path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "model": args.model_name,
        "input_size": args.input_size,
        "device": str(device),
        "dataset": args.data_dir,
        "num_images": len(rows),
        "evaluated_at": stamp,
        "delta_e_00": summarize([r["delta_e_00"] for r in rows]),
        "lpips_alex": summarize([r["lpips_alex"] for r in rows]),
        "per_image_csv": csv_path.name,
    }
    with open(json_path, "w") as handle:
        json.dump(summary, handle, indent=2)

    print("\nSummary")
    print(f"  images evaluated : {len(rows)}")
    print(f"  mean dE00        : {summary['delta_e_00']['mean']:.3f} "
          f"(+- {summary['delta_e_00']['std']:.3f})")
    print(f"  mean LPIPS (alex): {summary['lpips_alex']['mean']:.4f} "
          f"(+- {summary['lpips_alex']['std']:.4f})")
    print(f"\nWrote {csv_path}\nWrote {json_path}")


if __name__ == "__main__":
    main()
