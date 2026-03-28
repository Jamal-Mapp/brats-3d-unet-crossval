# =====================================================
# CAP5516 - Brain Tumor Segmentation
# =====================================================

# -----------------------------
# Install Dependencies
# -----------------------------
!pip install -q gdown nibabel medpy monai matplotlib scikit-learn pandas

# -----------------------------
# Imports
# -----------------------------
import os, torch, torch.nn as nn, torch.optim as optim
import matplotlib.pyplot as plt
import numpy as np
import nibabel as nib
import torch.nn.functional as F
import pandas as pd
from torch.utils.data import Dataset, DataLoader, Subset
from monai.networks.nets import UNet
from monai.losses import DiceLoss
from medpy.metric.binary import dc, hd
from sklearn.model_selection import KFold

# -----------------------------
#Dataset
# -----------------------------
os.makedirs("/content/data", exist_ok=True)
FILE_ID = "1A2IU8Sgea1h3fYLpYtFb2v7NYdMjvEhU"

print("Downloading dataset...")
!gdown --id $FILE_ID -O /content/data/Task01_BrainTumour.tar

print("Extracting dataset...")
!tar -xf /content/data/Task01_BrainTumour.tar -C /content/data/

DATA_PATH = "/content/data/Task01_BrainTumour"
images_dir = os.path.join(DATA_PATH, "imagesTr")
labels_dir = os.path.join(DATA_PATH, "labelsTr")

print("Dataset ready.")

# -----------------------------
# CONFIG
# -----------------------------
BATCH_SIZE = 1
EPOCHS = 5   # Reduced for time, 10 epochs = 10 hours
LR = 1e-4
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
N_SPLITS = 5

# -----------------------------
# Dataset
# -----------------------------
class BrainTumorDataset(Dataset):
    def __init__(self, images_dir, labels_dir):
        self.images_dir = images_dir
        self.labels_dir = labels_dir
        self.ids = sorted([f for f in os.listdir(images_dir) if not f.startswith("._")])

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, idx):
        img_path = os.path.join(self.images_dir, self.ids[idx])
        label_path = os.path.join(self.labels_dir, self.ids[idx])

        img = nib.load(img_path).get_fdata()
        label = nib.load(label_path).get_fdata()

        # Normalize image
        img = (img - img.min()) / (img.max() - img.min() + 1e-8)
        img = np.transpose(img, (3, 2, 0, 1))  # [C,D,H,W]

        img = torch.tensor(img, dtype=torch.float32)
        label = torch.tensor(label, dtype=torch.int64)

        # Padding
        C, D, H, W = img.shape
        LD, LH, LW = label.shape
        max_D, max_H, max_W = max(D, LD), max(H, LH), max(W, LW)
        img = F.pad(img, (0,max_W-W, 0,max_H-H, 0,max_D-D))
        label = F.pad(label, (0,max_W-LW, 0,max_H-LH, 0,max_D-LD))
        label = label.unsqueeze(0)

        return img, label

dataset = BrainTumorDataset(images_dir, labels_dir)

# -----------------------------
#Metric Functions
# -----------------------------
def safe_dice(pred, true):
    pred = pred.astype(int)
    true = true.astype(int)
    if np.count_nonzero(pred) == 0 and np.count_nonzero(true) == 0:
        return 1.0
    return dc(pred, true)

def safe_hd(pred, true):
    pred = pred.astype(int)
    true = true.astype(int)
    if np.count_nonzero(pred) == 0 and np.count_nonzero(true) == 0:
        return 0.0
    if np.count_nonzero(pred) == 0 or np.count_nonzero(true) == 0:
        return 0.0
    return hd(pred, true)

# -----------------------------
# Model Factory
# -----------------------------
def get_model():
    return UNet(
        spatial_dims=3,
        in_channels=4,
        out_channels=5,
        channels=(16,32,64,128,256),
        strides=(2,2,2,2)
    ).to(DEVICE)

# -----------------------------
# 5-Fold Cross Validation
# -----------------------------
kf = KFold(n_splits=N_SPLITS, shuffle=True, random_state=42)
fold_results = []

for fold, (train_idx, val_idx) in enumerate(kf.split(dataset)):
    print(f"\n=== Fold {fold+1}/{N_SPLITS} ===")

    train_loader = DataLoader(Subset(dataset, train_idx), batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(Subset(dataset, val_idx), batch_size=1, shuffle=False)

    model = get_model()
    criterion = DiceLoss(to_onehot_y=True, softmax=True)
    optimizer = optim.Adam(model.parameters(), lr=LR)

    # Training
    train_losses = []
    for epoch in range(EPOCHS):
        model.train()
        epoch_loss = 0

        for imgs, labels in train_loader:
            imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            outputs = model(imgs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()

        avg_loss = epoch_loss / len(train_loader)
        train_losses.append(avg_loss)
        print(f"Epoch {epoch+1}/{EPOCHS} | Loss: {avg_loss:.4f}")

    # Plot loss curve
    plt.figure(figsize=(6,4))
    plt.plot(train_losses)
    plt.title(f"Training Loss - Fold {fold+1}")
    plt.xlabel("Epoch")
    plt.ylabel("Dice Loss")
    plt.grid(True)
    plt.show()

    # Evaluation
    model.eval()
    dice_et, dice_tc, dice_wt = [], [], []
    hd_et, hd_tc, hd_wt = [], [], []

    with torch.no_grad():
        for imgs, labels in val_loader:
            imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
            pred = model(imgs)

            pred_labels = pred.argmax(dim=1).cpu().numpy()
            true_labels = labels.squeeze(1).cpu().numpy()

            # ET
            et_true = (true_labels == 4)
            et_pred = (pred_labels == 4)
            dice_et.append(safe_dice(et_pred, et_true))
            hd_et.append(safe_hd(et_pred, et_true))

            # TC
            tc_true = (true_labels == 1) | (true_labels == 4)
            tc_pred = (pred_labels == 1) | (pred_labels == 4)
            dice_tc.append(safe_dice(tc_pred, tc_true))
            hd_tc.append(safe_hd(tc_pred, tc_true))

            # WT
            wt_true = (true_labels == 1) | (true_labels == 2) | (true_labels == 4)
            wt_pred = (pred_labels == 1) | (pred_labels == 2) | (pred_labels == 4)
            dice_wt.append(safe_dice(wt_pred, wt_true))
            hd_wt.append(safe_hd(wt_pred, wt_true))

    fold_results.append({
        "Fold": fold+1,
        "Dice_ET": np.mean(dice_et),
        "Dice_TC": np.mean(dice_tc),
        "Dice_WT": np.mean(dice_wt),
        "HD_ET": np.mean(hd_et),
        "HD_TC": np.mean(hd_tc),
        "HD_WT": np.mean(hd_wt),
    })

# -----------------------------
# Results Table
# -----------------------------
df = pd.DataFrame(fold_results)
df.loc["Average"] = df.mean()
print("\n=== 5-Fold Cross Validation Results ===")
print(df)

# -----------------------------
# Qualitative Visualization
# -----------------------------
imgs, labels = dataset[0]
model.eval()
with torch.no_grad():
    pred = model(imgs.unsqueeze(0).to(DEVICE))

pred_label = pred.argmax(dim=1).squeeze().cpu().numpy()
slice_idx = imgs.shape[1] // 2

plt.figure(figsize=(12,6))

plt.subplot(1,3,1)
plt.imshow(imgs[0, slice_idx], cmap='gray')
plt.title("MRI Slice")

plt.subplot(1,3,2)
plt.imshow(labels.squeeze(0)[slice_idx], cmap='jet')
plt.title("Ground Truth")

plt.subplot(1,3,3)
plt.imshow(pred_label[slice_idx], cmap='jet')
plt.title("Prediction")

plt.show()

