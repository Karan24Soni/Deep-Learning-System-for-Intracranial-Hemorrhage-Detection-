# RSNA 3D Intracranial Hemorrhage Detection 🧠

A high-performance deep learning system for detecting and classifying intracranial hemorrhages from 3D CT scans. This project leverages **hybrid ViT/CNN architectures**, **Hounsfield Unit (HU) fusion**, and **Test-Time Augmentation (TTA)** to achieve robust classification across 6 subtypes.

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-orange)
![Status](https://img.shields.io/badge/Status-Prototype%20Validated-green)

## 🖼️ Inference Demo
*Model predictions on unseen test data using HU-fused inputs (Brain/Subdural/Bone windows).*
![Model Inference](inference_demo.png)
*(Note: Visualization generated from the validation pipeline)*

## 🚀 Key Features 
* **Hybrid Architectures:** Support for **Vision Transformers (ViT)**, **SEResNeXt**, and **DenseNet169** backbones via `timm`.
* **3D/2.5D Pipeline:** Processes volumetric CT data using spatial slice stacking.
* **HU Windowing & Fusion:** Implements domain-specific preprocessing by fusing 3 distinct Hounsfield Unit windows (Brain, Subdural, Bone) into RGB channels to highlight soft tissue and fractures simultaneously.
* **SAM Integration:** Logic for **Segment Anything Model (SAM)** preprocessing to mask non-brain artifacts.
* **Production Ready:** Includes **ONNX export** capabilities and **Test-Time Augmentation (TTA)** ensembles for robust inference.
* **PyTorch Lightning:** Organized, scalable training loops with automatic checkpointing and mixed-precision support.

## 🛠️ Technical Approach

### 1. Data Preprocessing (HU Fusion)
Raw DICOM files are windowed into three specific ranges to capture different anatomical features, then stacked into a 3-channel tensor:
* **Brain Window:** (W:80, L:40) - for soft tissue.
* **Subdural Window:** (W:200, L:80) - for blood detection.
* **Bone Window:** (W:2800, L:600) - for fracture detection.

### 2. Model Architecture
The system uses a **SEResNeXt101_32x4d** (or swappable ViT) backbone. 
* **Input:** `[Batch, 3, 224, 224]` (Fused 2.5D Slices).
* **Head:** Multi-label classification (BCEWithLogitsLoss) for 6 targets: *Epidural, Intraparenchymal, Intraventricular, Subarachnoid, Subdural, and "Any".*

## ⚡ Efficiency & Demo Mode
The full RSNA dataset is **500GB+**. To facilitate rapid prototyping and CI/CD validation on standard hardware, this repository includes a `DEMO_MODE`.
* **Subset:** Trains on a stratified balanced subset (e.g., 500-5000 scans) to validate the pipeline.
* **Lazy Loading:** Converts heavy DICOMs to optimized PNG/Numpy arrays on-the-fly to reduce I/O overhead.

## 📂 Project Structure
```bash
├── data/
│   ├── stage_2_train_images/  # Raw DICOMs
│   └── stage_2_train.csv      # Labels
├── models/
│   └── ich_detection_model.onnx # Exported production model
├── src/
│   ├── dataset.py             # Custom Dataset & SamPreprocessor
│   ├── models.py              # LightningModule & Backbones
│   └── utils.py               # Windowing & Visualization
├── train.py                   # Main training entry point
└── requirements.txt
