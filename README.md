<div align="center">

# DRIVE Retinal Vessel Segmentation

**A custom multi-scale, patch-based, attention-gated U-Net for binary blood-vessel segmentation on the DRIVE dataset — built on 🤗 Transformers' `PreTrainedModel` scaffolding and trained with PyTorch Lightning.**

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![PyTorch Lightning](https://img.shields.io/badge/Lightning-792EE5?logo=lightning&logoColor=white)](https://lightning.ai/)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/YOUR-USERNAME/YOUR-REPO/blob/main/DRIVE_Vessel_Segmentation.ipynb)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](#-license)

</div>

## 📑 Table of Contents

- [Overview](#-overview)
- [Results at a Glance](#-results-at-a-glance)
- [Architecture](#-architecture)
- [Dataset](#-dataset)
- [Requirements](#-requirements)
- [Acknowledgments](#-acknowledgments)

## 🔎 Overview

This notebook trains a **binary segmentation model** that traces the retinal vasculature (vessels vs. background) in fundus images from the [DRIVE](https://drive.grand-challenge.org/) dataset.

Rather than a stock U-Net, the model (`VesselSegmentModel`) combines three ideas into one architecture:

1. **Patch-based, multi-scale input** — each image is sharpened, split into non-overlapping patches, and fed to the encoder at three resolutions simultaneously (full patch, ½, ¼ scale), so the network reasons about both fine vessel detail and broader retinal structure.
2. **Gated skip connections** — every encoder stage runs its features through a learned sigmoid gate (a channel-attention-style re-weighting) before passing them on, rather than passing raw features straight through.
3. **Soft attention-gated decoder** — each decoder stage uses an [Attention U-Net](https://arxiv.org/abs/1804.03999)-style gate that lets the decoder's coarser semantic signal suppress irrelevant regions of the encoder's skip connection before fusing them.

The model is defined with `transformers.PretrainedConfig` / `PreTrainedModel` as its base classes, and is wrapped in a `pytorch_lightning.LightningModule` for training — so it's structured to be trainable, checkpointable, and (with minor additions) push-able to the Hugging Face Hub.

---

## 🏆 Results at a Glance

| Metric | Value |
|---|:---:|
| **Dice Score** | **0.8140** |
| **Mean IoU** | **0.6866** |
| Best checkpoint | epoch 76 |
| Best validation loss | 0.119 |
| Total parameters | 5.9M |

<details>
<summary><b>Training run summary (click to expand)</b></summary>
<br>

- Hardware: single **NVIDIA L4** GPU (Colab)
- Validation loss dropped steadily from **0.325** (epoch 1) to a **best of 0.119**, with `EarlyStopping(patience=5)` halting training once `val_loss` stopped improving.
- Evaluation used a prediction threshold of **0.20** on the sigmoid output (rather than the conventional 0.5) — reasonable for vessel segmentation, where vessel pixels are a small minority of the image and a lower threshold recovers thinner, fainter capillaries at some cost to precision.

</details>

---

## 🧠 Architecture

```mermaid
flowchart TD
    IN["Input image (1×512×512)\ngrayscale"] --> SH["Sharpen (3×3 kernel)\n+ Patch (256×256)"]
    SH --> P1["Scale 1: 256×256 patch"]
    P1 --> D1["Downsample ×2"]
    D1 --> P2["Scale 2: 128×128"]
    P2 --> D2["Downsample ×4"]
    D2 --> P3["Scale 3: 64×64"]

    P1 --> E1["Encoder 1\nDoubleConv → Gate → MaxPool"]
    E1 -- skip1 --> DEC3
    E1 -- pooled --> CAT2["concat"]
    P2 --> DC2["DoubleConv"]
    DC2 --> CAT2
    CAT2 --> E2["Gate → MaxPool"]
    E2 -- skip2 --> DEC2
    E2 -- pooled --> CAT3["concat"]
    P3 --> DC3["DoubleConv"]
    DC3 --> CAT3
    CAT3 --> E3["Gate → MaxPool"]
    E3 -- skip3 --> DEC1

    E3 --> BN["Bottleneck\nConv → InstanceNorm → LeakyReLU"]

    BN --> DEC1["Decoder 1\nAttention Gate + Up-Conv + DoubleConv"]
    DEC1 --> DEC2["Decoder 2\nAttention Gate + Up-Conv + DoubleConv"]
    DEC2 --> DEC3["Decoder 3\nAttention Gate + Up-Conv + DoubleConv"]

    DEC3 --> HEAD["Segmentation Head\n1×1 Conv → Fold patches back"]
    HEAD --> OUT["Output mask (1×512×512)"]
```

### Key building blocks

| Block | What it does |
|---|---|
| `ImageSharp` | Fixed 3×3 sharpening convolution applied before patching |
| `ImagePatching` / `ImageFolding` | Splits the image into `patch_size×patch_size` tiles for processing, then folds predictions back into a full-resolution mask |
| `ImageDownSampling` | Produces the ½-scale and ¼-scale versions of the patch stream |
| `DoubleConvLayer` | `Conv → InstanceNorm → LeakyReLU`, twice |
| `EncoderFetureExtraction` | 1×1 conv → InstanceNorm → LeakyReLU → Sigmoid gate, multiplied back onto the features (soft channel attention on skip connections) |
| `AttentionGate` | Oktay et al.–style additive soft attention between an encoder skip connection and the decoder's upsampled signal |
| `BottleNeck` | `Conv → InstanceNorm → LeakyReLU` at the lowest resolution |
| `SegmentationHead` | 1×1 conv to `num_classes`, followed by `ImageFolding` to reassemble the full image |

### Default config (`VesselSegmentConfig`)

| Parameter | Value |
|---|:---:|
| `num_classes` | 1 |
| `input_channels` | 1 (grayscale) |
| `image_size` | 512 × 512 |
| `patch_size` | 256 |
| `features` | [64, 64, 128] |
| `attention_dims` | [64, 32, 16] |
| `batch_size` | 4 |

---

## 🩺 Dataset

**[DRIVE](https://drive.grand-challenge.org/)** (Digital Retinal Images for Vessel Extraction) — a standard retinal vessel segmentation benchmark built from a diabetic retinopathy screening program, consisting of color fundus photographs paired with pixel-level vessel masks.

- Images and masks are loaded as **grayscale** (`convert('L')`).
- Masks are normalized to `{0, 1}` (divided by 255 if needed).
- Both images and masks are resized to **512×512** and converted to tensors.
- **Split:** the training pool is split **70% train / 30% validation** via `random_split` (seed 42); a separate held-out test folder is used for final evaluation.
- Loaded from a zip archive on Google Drive (`.../drive_chase_hrf/Drive.zip`) — the parent folder name suggests this pipeline may also support CHASE_DB1 / HRF-style layouts, but **only DRIVE is used in this notebook**.

---

## ⚙️ Training Configuration

| Setting | Value |
|---|---|
| Framework | PyTorch Lightning |
| Loss | `BCEWithLogitsLoss` |
| Optimizer | `Adamax`, lr = 0.002469, weight decay = 0.00085 |
| LR Scheduler | `ReduceLROnPlateau` (factor 0.5, patience 3, min_lr 1e-4, monitors `val_loss`) |
| Early Stopping | monitors `val_loss`, patience 5 |
| Batch size | 4 |
| Max epochs | 100 (stopped early at ~epoch 76+patience) |
| Logger | TensorBoard (`pytorch_lightning.loggers.TensorBoardLogger`) |
| Eval metrics | `torchmetrics` `DiceScore` (macro) and `MeanIoU`, both `num_classes=2` |

---

---

## 📦 Requirements

- Python 3.10+
- `torch`, `torchvision`
- `pytorch-lightning`
- `transformers` (for `PretrainedConfig` / `PreTrainedModel`)
- `torchmetrics`
- `scikit-learn`, `scikit-image`
- `opencv-python`, `matplotlib`, `seaborn`
- `tqdm`

---

## ⚠️ Known Limitations

- The inference cell hard-codes a specific checkpoint path (`epoch=76-step=1078.ckpt`) — update this to match whatever checkpoint your own training run produces.
- The 0.20 decision threshold is set manually rather than swept/tuned on the validation set; worth treating as a hyperparameter to optimize (e.g. via a precision-recall curve) rather than a fixed constant.
- `VesselSegmentConfig.attention_dims` is defined and stored on the config object but is not currently wired into any layer — it's inert in the current forward pass.
- Only the DRIVE dataset is exercised end-to-end here, despite the source folder naming (`drive_chase_hrf`) hinting at CHASE_DB1/HRF support.

---

## 🙏 Acknowledgments

- **Dataset:** [DRIVE — Digital Retinal Images for Vessel Extraction](https://drive.grand-challenge.org/) (Staal et al., *Ridge-Based Vessel Segmentation in Color Images of the Retina*, IEEE TMI 2004)
- **Attention gate design:** inspired by Oktay et al., [*Attention U-Net: Learning Where to Look for the Pancreas*](https://arxiv.org/abs/1804.03999) (2018)
- [PyTorch Lightning](https://lightning.ai/) for the training loop
- [Hugging Face Transformers](https://github.com/huggingface/transformers) for the `PretrainedConfig` / `PreTrainedModel` scaffolding

---
