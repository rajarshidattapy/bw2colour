# AI-Based Image Restoration &amp; Colorization

A deep learning project for restoring and colorizing grayscale and historical photographs.

## Project Overview

The project combines three concepts:

1. **Automatic Image Colorization**  
 Converts grayscale images into realistic color images.
2. **Exemplar-Based Colorization**  
 Uses a reference color image to guide the colorization of a grayscale target image.
3. **Old Photo Restoration**  
 Restores degraded historical photographs by removing scratches, noise, blur, and other artifacts before colorization.

## Fast local demo (no training)

This repository now includes a pretrained DDColor demo for automatic colorization.

```bash
pip install -r requirements.txt
python app.py
```

Open `http://localhost:5000`, upload one black-and-white image, and select **Colorize photo**. The compact DDColor model downloads from Hugging Face on its first run, then remains cached locally. The current demo colorizes images; it does not claim to repair scratches or perform reference-guided color transfer.

## Quantitative Evaluation

The colorization model is evaluated quantitatively with `evaluate.py`, which runs the same DDColor inference path as `app.py` on a held-out set of color images. Each ground-truth image is converted to grayscale, colorized, and compared against the original.

### Metrics

- **CIEDE2000 (ΔE00)** — perceptual color difference computed in CIELAB space (`skimage.color.deltaE_ciede2000`), averaged over all pixels. Lower is better; 0 is identical. As a rough guide, differences below ~2 are barely noticeable, while values above ~10 are clearly visible. It captures how wrong the predicted colors are, including plausible-but-different hues.
- **LPIPS (AlexNet backbone)** — learned perceptual similarity (`lpips` package). Lower is better; 0 is identical. It compares deep-feature activations, so it reflects structural and textural similarity rather than exact color match.

### Dataset

[Kodak Lossless True Color Image Suite](http://r0k.us/graphics/kodak/) (`kodim01`–`kodim24`): 24 color photographs at 768×512, a standard benchmark for colorization research. It is fully disjoint from any DDColor training data. The images are not committed to this repository; download them into `datasets/kodak/` (that folder is git-ignored):

```bash
mkdir -p datasets/kodak
cd datasets/kodak
for i in $(seq -w 1 24); do
  curl -sfLO "https://r0k.us/graphics/kodak/kodak/kodim$i.png"
done
```

### Running the evaluation

```bash
pip install -r requirements.txt
git submodule update --init --recursive   # provides services/ddcolor
python evaluate.py --data-dir datasets/kodak
```

Each run writes a per-image CSV and a summary JSON to `evaluation/`. Useful flags: `--max-images N`, `--device cuda`, `--input-size 512`.

### Measured results

Model `piddnad/ddcolor_paper_tiny` at input size 512, evaluated 2026-11-30 on all 24 Kodak images:

| Metric | Mean | Std | Median | Min | Max |
| --- | --- | --- | --- | --- | --- |
| ΔE00 | 12.40 | 2.12 | 12.26 | 7.20 | 16.34 |
| LPIPS (alex) | 0.184 | 0.045 | 0.187 | 0.091 | 0.256 |

Per-image numbers: [`evaluation/results_20261130T051537Z.csv`](../evaluation/results_20261130T051537Z.csv); run metadata: [`evaluation/results_20261130T051537Z.json`](../evaluation/results_20261130T051537Z.json).

These are measured on CPU with the exact command above; they are real outputs, not reference numbers from the DDColor paper. A mean ΔE00 of ~12 is expected for automatic colorization without a reference image: the model must guess hues it cannot recover from luminance alone, so even good outputs differ visibly from the ground truth.

## Pipeline

```text
Input Image
     │
     ├── Grayscale ──────────► Automatic Colorization
     │
     ├── Grayscale + Reference ► Exemplar-Based Colorization
     │
     └── Damaged Old Photo ───► Restoration ──► Colorization
                                      │
                                      ▼
                              Final Color Image
```

## Research Papers

### 1. Deep Exemplar-based Colorization

He et al., 2018

- Paper: [https://arxiv.org/abs/1807.06587](https://arxiv.org/abs/1807.06587)
- Implementation: [https://github.com/msracver/Deep-Exemplar-based-Colorization](https://github.com/msracver/Deep-Exemplar-based-Colorization)

### 2. Bringing Old Photos Back to Life

Wan et al., CVPR 2020

- Paper: [https://arxiv.org/abs/2004.09484](https://arxiv.org/abs/2004.09484)
- Implementation: [https://github.com/microsoft/Bringing-Old-Photos-Back-to-Life](https://github.com/microsoft/Bringing-Old-Photos-Back-to-Life)

## Tech Stack

- Python
- PyTorch
- OpenCV
- NumPy
- Deep Learning
- Computer Vision

## Future Work

- Improve color realism and semantic consistency
- Extend the quantitative evaluation (PSNR, SSIM; larger held-out sets such as DIV2K)
- Build an interactive web interface
- Experiment with modern generative colorization methods

