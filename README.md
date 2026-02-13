# Deep Learning: Avd. PointNet++ Architecture for LiDAR Data Classification

## Overview
This repository contains an end-to-end deep learning pipeline utilizing a custom PointNet architecture to semantically classify 3D LiDAR point cloud data (`.laz`/`.las`). 

![LiDAR Point Cloud Example](link_to_your_header_image_here.png)

The pipeline handles raw data ingestion, robust feature extraction (including Cloth Simulation Filter-based Height Above Ground calculations), dataset auditing, model training, and highly optimized large-scale inference with boundary post-processing.

## 🏆 Model Performance
The model was trained over 100 epochs and achieved exceptional accuracy, effectively handling class imbalances and distinguishing complex boundaries between buildings and vegetation.

**Top Level Metrics:**
* **Best Overall mIoU:** 0.9519
* **Best Building IoU:** 0.9399
* **Peak Overall Accuracy:** ~97.5%

**Class-Level Performance (Epoch 99 Snapshot):**

| Class | Class Name | IoU | Precision | Recall | F1 Score |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | Ground | 0.9946 | 0.9967 | 0.9978 | 0.9973 |
| 2 | Low Vegetation | 0.9329 | 0.9452 | 0.9863 | 0.9653 |
| 3 | Medium Vegetation| 0.8564 | 0.9165 | 0.9289 | 0.9226 |
| 4 | High Vegetation | 0.9586 | 0.9985 | 0.9600 | 0.9789 |
| 5 | Building | 0.9347 | 0.9480 | 0.9853 | 0.9663 |

> **Note on Confusion:** The model exhibits highly robust feature separation. Confusion between `Building -> High Vegetation` and `High Vegetation -> Building` is strictly maintained at **< 0.5%**.

---

## Result:
# image 1:
<img width="1737" height="907" alt="image" src="https://github.com/user-attachments/assets/44e5b4c0-7236-47e1-a627-16abf7d85cbe" />

# image 2:
<img width="2808" height="1058" alt="image" src="https://github.com/user-attachments/assets/a77a80ba-6e20-46a8-9fcc-dd211ef7415a" />

# image 3:
<img width="2820" height="903" alt="image" src="https://github.com/user-attachments/assets/adf6d1bb-d3e9-411a-86e3-b1e2f6618881" />


## ⚙️ Installation & Requirements
Ensure your environment is set up with GPU support (CUDA) for optimal training and inference speeds.

**Key Dependencies:**
* `torch` (with CUDA support)
* `laspy` (for reading/writing `.laz`/`.las` files)
* `h5py` (for fast data loading during training)
* `cloth-simulation-filter` (Crucial for HAG geometric feature extraction)

```bash
pip install torch laspy[lazrs] h5py cloth-simulation-filter


