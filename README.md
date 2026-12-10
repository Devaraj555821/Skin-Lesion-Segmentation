# Boundary-Aware Deep Learning for Skin Lesion Segmentation

**An Attention-Driven UNet++ Approach**

This repository contains the course project implementation and report for binary skin-lesion segmentation from dermoscopic images. The project compares four segmentation architectures and studies an encoder-attention design, a hybrid boundary-aware loss, and test-time augmentation (TTA).

> **Project naming:** The project is titled *Skin Lesion Segmentation*. DAC-202 is the course code, not the project title or repository name.

## Project overview

Skin-lesion segmentation is challenging because lesion boundaries can be low contrast and lesion pixels may occupy a relatively small portion of an image. The project investigates a CBAM-enhanced UNet++ model and evaluates it against UNet, UNet++, and Attention UNet baselines on the ISIC 2018 Task 1 dataset.

The proposed model places Convolutional Block Attention Module (CBAM) blocks after the ResNet-34 encoder stages of UNet++, then uses a hybrid loss that combines weighted binary cross-entropy, soft Dice loss, and a Sobel-derived boundary term. An eight-view deterministic test-time augmentation ensemble is also evaluated.

## Main components

- **UNet baseline:** UNet with a ResNet-34 encoder initialized with ImageNet weights.
- **UNet++:** Nested/dense skip connections with a ResNet-34 ImageNet-pretrained encoder.
- **Attention UNet:** A custom encoder-decoder model with additive attention gates on skip connections; the notebook trains this model from scratch.
- **CBAM-UNet++:** UNet++ with sequential channel and spatial CBAM attention applied at encoder stages.
- **Hybrid boundary-aware loss:** Weighted BCE + soft Dice + a Sobel-based boundary loss. The report specifies weights of 0.30, 0.50, and 0.20 respectively, with positive-class BCE weight 2.0.
- **Test-time augmentation:** Eight deterministic geometric transformations are applied at inference and their probability maps are averaged.

## Dataset

The accompanying report describes **ISIC 2018 Task 1**, with 2,594 dermoscopic RGB images and binary lesion masks. The reported stratified split is:

| Split | Images |
|---|---:|
| Train | 2,075 |
| Validation | 259 |
| Test | 260 |
| **Total** | **2,594** |

The notebook expects the image and mask directories to be provided locally. Dataset files are not included in this repository. In the notebook, update `IMG_DIR` and `MASK_DIR` to point to your downloaded ISIC 2018 Task 1 image and ground-truth mask directories.

Preprocessing described in the report includes aspect-ratio-preserving resize/padding to 256×256, ImageNet channel normalization, nearest-neighbour mask resizing, and binary mask thresholding. Training augmentations include flips, rotations, scale/elastic/grid distortions, colour jitter, blur, Gaussian noise, and coarse dropout.

## Reported results

The following are the results stated in the accompanying project report; they are reproduced here as report-reported values rather than independently re-run in this repository.

| Model / configuration | Dice | IoU |
|---|---:|---:|
| UNet + BCE only (report ablation row) | 0.8590 | 0.7862 |
| UNet + Dice loss | 0.8990 | 0.8262 |
| UNet++ | 0.9058 | 0.8360 |
| Attention UNet | 0.8908 | 0.8173 |
| CBAM-UNet++ | 0.9027 | 0.8324 |
| CBAM-UNet++ + hybrid loss | 0.9067 | 0.8354 |
| **CBAM-UNet++ + hybrid loss + TTA** | **0.9088** | **0.8413** |

The report gives the full system's additional metrics as precision **0.9147**, recall **0.9227**, and HD95 **12.02 pixels**. It also reports a reduction in Dice under heavy Gaussian noise (σ = 75) of 2.1% for the CBAM-UNet++ system versus 12.9% for the UNet baseline.

See the PDF report for training curves, qualitative overlays, ablation discussion, noise robustness analysis, limitations, and references.

## Training configuration in the notebook

The notebook's main configuration specifies 256×256 inputs, batch size 16, up to 50 epochs, AdamW with learning rate 1e-4 and weight decay 1e-5, cosine annealing, early stopping patience 8, and a ResNet-34 ImageNet-pretrained encoder where used. It uses CUDA when available and otherwise falls back to CPU, though training is intended for a suitable GPU environment.

## Repository structure

```text
Skin-Lesion-Segmentation/
├── README.md
├── .gitignore
├── requirements.txt
├── notebooks/
│   └── skin_lesion_segmentation.ipynb
└── report/
    └── Skin_Lesion_Segmentation_Report.pdf
```

## Setup

1. Clone this repository and create a Python environment.
2. Install the dependencies listed in `requirements.txt`.
3. Install a PyTorch build that matches your operating system and CUDA setup using the official PyTorch installation selector.
4. Download the ISIC 2018 Task 1 images and ground-truth masks under the dataset's terms.
5. Update `IMG_DIR` and `MASK_DIR` in the notebook.
6. Open and run `notebooks/skin_lesion_segmentation.ipynb` in Jupyter or VS Code.

The original notebook includes Kaggle-specific paths and package-install commands. Those paths must be changed when running outside the original Kaggle environment. Checkpoint and generated-output paths may also need to be adjusted for your machine.

## Important reproducibility note

The uploaded notebook's shared `run_training()` function constructs the same `HybridLoss` for each of the four model training calls. In addition, the ablation-summary cell derives some rows arithmetically from model metrics (for example, subtracting 0.04 from a Dice value or adding a fixed increment), rather than loading a separately trained checkpoint for each individual loss ablation. Therefore, the component-wise values in the report's stepwise ablation table should be described as **reported in the project report** and not presented as independently reproducible controlled ablations from the current notebook without further code changes or supporting experiment logs.

The report also describes an eight-fold TTA result as the full-system score. The notebook implements the eight transformations and evaluates TTA for the CBAM-UNet++ model.

## Limitations noted in the report

- Very small lesions remain difficult at 256×256 resolution.
- Hair, ruler/scale marks, and low-contrast/amelanotic lesions can affect boundary predictions.
- The reported experiments focus on ISIC 2018 Task 1 and binary segmentation.

## Credits and references

The project uses the ISIC 2018 Task 1 dataset and builds on established segmentation and attention methods, including UNet, UNet++, Attention UNet, and CBAM. Full bibliographic references are included in the accompanying report.

**Authors listed in the report:** Bhukya Devaraj and Kolli Prabhath.

## Disclaimer

This is an academic/course project for research and learning purposes. It is not a clinically validated diagnostic tool and should not be used to make medical decisions.
