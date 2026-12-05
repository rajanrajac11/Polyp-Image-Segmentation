# Polyp Image Segmentation

Semantic segmentation of gastrointestinal polyps from colonoscopy images using a **U-Net** architecture implemented in PyTorch on the **Kvasir-SEG** dataset.

## System Architecture

![System Architecture](SystemArchitecture.webp)

*Editable diagram source: [`SystemArchitecture.drawio`](SystemArchitecture.drawio)*

## Dataset

- **Source:** [Kvasir-SEG](https://www.kaggle.com/datasets/abdallahwagih/kvasir-dataset-for-classification-and-segmentation) (downloaded via `kagglehub`)
- **Samples:** 1,000 colonoscopy images and corresponding ground-truth segmentation masks
- **Preprocessing:** Images and masks resized to `256 × 256`, normalized to `[0, 1]` (masks binarized)
- **Data Split (`random_state=42`):**
  - Training: 700 images (70%)
  - Validation: 150 images (15%)
  - Testing: 150 images (15%)

## Model & Training

- **Architecture:** U-Net (`UNet`) with `DoubleConv` blocks (`Conv2d` → `BatchNorm2d` → `ReLU` × 2)
  - Encoder channels: `3 → 64 → 128 → 256 → 512`
  - Bottleneck: `1024`
  - Decoder: `ConvTranspose2d` upsampling with skip connections
- **Loss Function:** `BCEDiceLoss` (Binary Cross-Entropy + Dice Loss)
- **Optimizer:** Adam (`lr = 1e-4`)
- **LR Scheduler:** `ReduceLROnPlateau` (`mode='min'`, `patience=3`, `factor=0.5`)
- **Batch Size:** `8`
- **Epochs:** `25`
- **Checkpointing:** Saves the best model state (`best_unet.pth`) based on minimum validation loss.

## Evaluation Results

Evaluated on the 150-image test split using the best saved checkpoint:

| Metric | Score |
| --- | --- |
| **Test Dice Score** | `0.8006` |
| **Test IoU Score** | `0.7094` |

The notebook also plots training/validation loss, Dice score curves, learning rate schedule, and side-by-side visual predictions (input image, ground truth mask, predicted mask).

## Repository Structure

```text
.
├── polyp_segmentation.ipynb   # End-to-end data loading, U-Net training, evaluation & visualization
├── SystemArchitecture.drawio  # Editable system architecture diagram
├── SystemArchitecture.webp    # Rendered system architecture diagram
└── README.md                  # Project documentation
```

## Getting Started

1. Install dependencies:
   ```bash
   pip install torch torchvision opencv-python tqdm scikit-learn matplotlib kagglehub
   ```
2. Open and run [`polyp_segmentation.ipynb`](polyp_segmentation.ipynb) in Jupyter or Google Colab.
