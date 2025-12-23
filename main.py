# ============================================================
# Siamese Neural Network for Brain Tumor Detection (FULL)
# - Training
# - Evaluation Metrics
# - Single Image Prediction
#
# Dataset structure:
# dataset/
# ├── yes/   (tumor)
# └── no/    (normal)
# ============================================================

import os
import random
import argparse
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from torchvision import models, transforms
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score
)
import numpy as np

# -------------------------------
# CONFIG
# -------------------------------
DATASET_DIR = "Data"
MODEL_PATH = "siamese_brain_tumor.pth"

BATCH_SIZE = 16
EPOCHS = 10
LR = 1e-4
EMBEDDING_DIM = 128
IMAGE_SIZE = 224
MARGIN = 1.0
THRESHOLD = 0.7  # distance threshold

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# -------------------------------
# TRANSFORMS
# -------------------------------
transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# -------------------------------
# DATASET
# -------------------------------
class SiameseBrainTumorDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.transform = transform
        self.yes_images = [os.path.join(root_dir, "Healthy", f)
                           for f in os.listdir(os.path.join(root_dir, "Healthy"))]
        self.no_images = [os.path.join(root_dir, "Tumor", f)
                          for f in os.listdir(os.path.join(root_dir, "Tumor"))]

    def __len__(self):
        return max(len(self.yes_images), len(self.no_images))

    def __getitem__(self, idx):
        same = random.choice([0, 1])

        if same:
            label = 1.0
            imgs = random.choice([self.yes_images, self.no_images])
            img1, img2 = random.sample(imgs, 2)
        else:
            label = 0.0
            img1 = random.choice(self.yes_images)
            img2 = random.choice(self.no_images)

        img1 = Image.open(img1).convert("RGB")
        img2 = Image.open(img2).convert("RGB")

        if self.transform:
            img1 = self.transform(img1)
            img2 = self.transform(img2)

        return img1, img2, torch.tensor(label, dtype=torch.float32)

# -------------------------------
# MODEL
# -------------------------------
class CNNEmbeddingNet(nn.Module):
    def __init__(self):
        super().__init__()
        base = models.resnet18(weights="IMAGENET1K_V1")
        self.features = nn.Sequential(*list(base.children())[:-1])
        self.fc = nn.Linear(512, EMBEDDING_DIM)

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return F.normalize(x, p=2, dim=1)

class SiameseNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = CNNEmbeddingNet()

    def forward(self, x1, x2):
        return self.encoder(x1), self.encoder(x2)

# -------------------------------
# LOSS
# -------------------------------
def contrastive_loss(e1, e2, label):
    dist = F.pairwise_distance(e1, e2)
    return (label * dist**2 + (1 - label) * F.relu(MARGIN - dist)**2).mean()

# -------------------------------
# TRAIN
# -------------------------------
def train():
    dataset = SiameseBrainTumorDataset(DATASET_DIR, transform)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

    model = SiameseNetwork().to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    for epoch in range(EPOCHS):
        model.train()
        loss_sum = 0

        for img1, img2, label in loader:
            img1, img2, label = img1.to(DEVICE), img2.to(DEVICE), label.to(DEVICE)

            e1, e2 = model(img1, img2)
            loss = contrastive_loss(e1, e2, label)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            loss_sum += loss.item()

        print(f"Epoch {epoch+1}/{EPOCHS} | Loss: {loss_sum/len(loader):.4f}")

    torch.save(model.state_dict(), MODEL_PATH)
    print("Model saved")

# -------------------------------
# EVALUATION METRICS
# -------------------------------
def evaluate():
    model = SiameseNetwork().to(DEVICE)
    model.load_state_dict(torch.load(MODEL_PATH))
    model.eval()

    y_true, y_pred, scores = [], [], []

    dataset = SiameseBrainTumorDataset(DATASET_DIR, transform)
    loader = DataLoader(dataset, batch_size=1, shuffle=True)

    with torch.no_grad():
        for img1, img2, label in loader:
            img1, img2 = img1.to(DEVICE), img2.to(DEVICE)

            e1, e2 = model(img1, img2)
            dist = F.pairwise_distance(e1, e2).item()

            pred = 1 if dist < THRESHOLD else 0

            y_true.append(int(label.item()))
            y_pred.append(pred)
            scores.append(-dist)  # negative distance for ROC

    print("\n--- Evaluation Metrics ---")
    print("Accuracy :", accuracy_score(y_true, y_pred))
    print("Precision:", precision_score(y_true, y_pred))
    print("Recall   :", recall_score(y_true, y_pred))
    print("F1-score :", f1_score(y_true, y_pred))
    print("ROC-AUC  :", roc_auc_score(y_true, scores))

# -------------------------------
# SINGLE IMAGE PREDICTION
# -------------------------------
def predict(image_path):
    model = SiameseNetwork().to(DEVICE)
    model.load_state_dict(torch.load(MODEL_PATH))
    model.eval()

    # Load "Tumor" images as reference so that low distance = Tumor
    ref_dir = os.path.join(DATASET_DIR, "Tumor")
    ref_images = [os.path.join(ref_dir, f) for f in os.listdir(ref_dir)[:20]]

    refs = []
    with torch.no_grad():
        for p in ref_images:
            img = transform(Image.open(p).convert("RGB")).unsqueeze(0).to(DEVICE)
            refs.append(model.encoder(img))
        ref_emb = torch.cat(refs)

        img = transform(Image.open(image_path).convert("RGB")).unsqueeze(0).to(DEVICE)
        emb = model.encoder(img)

        dist = torch.cdist(emb, ref_emb).mean().item()

    print("\nPrediction Result")
    print("-----------------")
    print("Distance:", round(dist, 4))
    print("Class   :", "TUMOR" if dist < THRESHOLD else "NO TUMOR")

# -------------------------------
# MAIN
# -------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--eval", action="store_true")
    parser.add_argument("--predict", type=str)

    args = parser.parse_args()

    if args.train:
        train()
    elif args.eval:
        evaluate()
    elif args.predict:
        predict(args.predict)
    else:
        print("Use --train | --eval | --predict image_path")
