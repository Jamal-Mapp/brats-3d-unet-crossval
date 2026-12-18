# 3D Brain Tumor Segmentation – 3D U-Net with Cross Validation

This project implements a deep learning pipeline for 3D brain tumor segmentation using multi-modal MRI data from the BraTS dataset. A 3D U-Net model is trained to segment tumor regions into Enhancing Tumor (ET), Tumor Core (TC), and Whole Tumor (WT).

The workflow evaluates segmentation performance using Dice score and Hausdorff distance, while also analyzing convergence behavior through training loss curves across folds.

The goal of this project is to analyze segmentation performance under limited training time and class imbalance in volumetric medical imaging.

---

## Results

| Region | Dice | Hausdorff distance |
|--------|------|-----------|
| ET     | 0.4577 | 0.0 |
| TC     | 0.1438 | 84.74 |
| WT     | 0.1591 | 93.95 |

The model demonstrates stable convergence across folds, but segmentation performance is limited due to class imbalance and short training duration.

> **Note on HD(ET) = 0.0.** In `3d_tumor_crossval.py`, `safe_hd` returns `0.0` whenever the prediction or the ground truth for a region is empty. An HD(ET) of 0.0 in every fold (see Table 2 of the report) therefore reflects empty enhancing-tumor masks rather than perfect boundary agreement, and it should not be read as accurate ET boundary delineation.

> **Evidence class.** These values are as reported from the original run and in `3D_Brain_Tumor_Segmentation.pdf`. The run outputs are not stored in this repository, so the values have not been independently recomputed.

---

## The workflow includes:

- Download and prepare the BraTS brain tumor dataset using `gdown`
- Preprocess 3D MRI volumes (normalization, channel formatting, padding)
- Implement a 3D U-Net model using MONAI
- Train using 5-fold cross validation
- Track training loss across epochs
- Evaluate segmentation performance using:
  - Dice Score (ET, TC, WT)
  - Hausdorff Distance (ET, TC, WT)
- Visualize model predictions against ground truth

---

## Dataset

The dataset used is a subset of the Brain Tumor Segmentation (BraTS) dataset.

- Multi-modal MRI volumes:
  - T1
  - T1c (contrast-enhanced)
  - T2
  - FLAIR
- Voxel-wise segmentation labels
- Classes:
  - 0: Background
  - 1: Necrotic / non-enhancing tumor
  - 2: Edema
  - 4: Enhancing tumor

The dataset is downloaded programmatically from Google Drive using `gdown`.

---

## Setup

You can install dependencies using either **conda** or **pip**:

### Option 1: Conda (recommended for GPU support)

```bash
conda env create -f environment.yml
conda activate brats-3d-segmentation
```

Option 2: pip

```bash
pip install -r requirements.txt
```

---

## Usage

Run the script `3d_tumor_crossval.py` to:  

- Download and extract the dataset  
- Initialize the 3D U-Net model  
- Train the model using 5-fold cross validation  
- Plot training loss curves for each fold  
- Evaluate segmentation performance using Dice and Hausdorff metrics  
- Visualize predictions on MRI slices

---
  
## Output  

Loss curves:  

- Training Loss per fold  

Segmentation Results:  

- Dice Score (ET, TC, WT)  
- Hausdorff Distance (ET, TC, WT)  

Visualizations:  

- MRI slice
- Ground truth segmentation
- Model prediction
- Notes

This project was developed and tested in Google Colab using a GPU runtime.  
Library versions are intentionally not pinned to maintain compatibility across different environments.  

---

## Key Observations  

- The model shows consistent convergence across all folds
- Performance is limited by class imbalance in volumetric data
- Enhancing Tumor (ET) scores are highly variable due to empty-region cases
- Hausdorff distances indicate poor boundary precision for TC and WT regions

---

## Future Improvements  
- Class-weighted or focal loss functions
- Data augmentation for 3D volumes
- Longer training schedules
- Patch-based training for better memory efficiency
- Additional evaluation metrics (precision, recall, F1-score)

---

## Repository Contents

| File | Description |
|------|-------------|
| `3d_tumor_crossval.py` | Training and evaluation script. It was written for Google Colab: it contains `!` shell commands and uses `/content/` paths, so it does not run as plain local Python without adapting those lines. |
| `3D_Brain_Tumor_Segmentation.pdf` | Project report (2 pages). |
| `requirements.txt`, `environment.yml` | Dependencies (versions intentionally not pinned; see Notes). |
| `CITATION.cff` | Citation metadata. |
| `LICENSE` | MIT License. |
