# ============================================================
# Brain Tumor Detection using Siamese Neural Network
# Auto Train → Auto Evaluate → Upload & Predict
# ============================================================

import os
import random
from PIL import Image
import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from torchvision import models, transforms
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

import streamlit as st

# -------------------------------
# CONFIG
# -------------------------------
DATASET_DIR = "Data"
MODEL_PATH = "siamese_brain_tumor.pth"

IMAGE_SIZE = 224
EMBEDDING_DIM = 128
BATCH_SIZE = 16
EPOCHS = 10
LR = 1e-4
MARGIN = 1.0
THRESHOLD = 0.7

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
class SiameseDataset(Dataset):
    def __init__(self, root_dir):
        self.yes = [os.path.join(root_dir, "Healthy", f)
                    for f in os.listdir(os.path.join(root_dir, "Healthy"))]
        self.no = [os.path.join(root_dir, "Tumor", f)
                   for f in os.listdir(os.path.join(root_dir, "Tumor"))]

    def __len__(self):
        return max(len(self.yes), len(self.no))

    def __getitem__(self, idx):
        same = random.choice([0, 1])

        if same:
            label = 1.0
            imgs = random.choice([self.yes, self.no])
            p1, p2 = random.sample(imgs, 2)
        else:
            label = 0.0
            p1, p2 = random.choice(self.yes), random.choice(self.no)

        img1 = transform(Image.open(p1).convert("RGB"))
        img2 = transform(Image.open(p2).convert("RGB"))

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

# -------------------------------
# LOSS
# -------------------------------
def contrastive_loss(e1, e2, label):
    d = F.pairwise_distance(e1, e2)
    return (label * d**2 + (1 - label) * F.relu(MARGIN - d)**2).mean()

# -------------------------------
# TRAIN MODEL
# -------------------------------
def train_model():
    st.info("🚀 Training model (no existing model found)...")

    dataset = SiameseDataset(DATASET_DIR)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

    model = SiameseNetwork().to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0

        for img1, img2, label in loader:
            img1, img2, label = img1.to(DEVICE), img2.to(DEVICE), label.to(DEVICE)
            e1, e2 = model.encoder(img1), model.encoder(img2)
            loss = contrastive_loss(e1, e2, label)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        st.write(f"Epoch {epoch+1}/{EPOCHS} | Loss: {total_loss/len(loader):.4f}")

    torch.save(model.state_dict(), MODEL_PATH)
    st.success("✅ Model training completed & saved")

    return model

# -------------------------------
# LOAD MODEL
# -------------------------------
@st.cache_resource
def load_model():
    model = SiameseNetwork().to(DEVICE)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.eval()
    return model

# -------------------------------
# EVALUATION
# -------------------------------
def evaluate_model(model):
    y_true, y_pred, scores = [], [], []

    yes = [os.path.join(DATASET_DIR, "Healthy", f) for f in os.listdir(os.path.join(DATASET_DIR, "Healthy"))]
    no = [os.path.join(DATASET_DIR, "Tumor", f) for f in os.listdir(os.path.join(DATASET_DIR, "Tumor"))]

    with torch.no_grad():
        for _ in range(200):
            same = random.choice([0, 1])
            if same:
                label = 1
                imgs = random.choice([yes, no])
                p1, p2 = random.sample(imgs, 2)
            else:
                label = 0
                p1, p2 = random.choice(yes), random.choice(no)

            i1 = transform(Image.open(p1).convert("RGB")).unsqueeze(0).to(DEVICE)
            i2 = transform(Image.open(p2).convert("RGB")).unsqueeze(0).to(DEVICE)

            d = F.pairwise_distance(model.encoder(i1), model.encoder(i2)).item()
            pred = 1 if d < THRESHOLD else 0

            y_true.append(label)
            y_pred.append(pred)
            scores.append(-d)

    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred),
        "Recall": recall_score(y_true, y_pred),
        "F1-score": f1_score(y_true, y_pred),
        "ROC-AUC": roc_auc_score(y_true, scores)
    }

# -------------------------------
# REFERENCE EMBEDDINGS
# -------------------------------
@st.cache_resource
def load_reference_embeddings(_model):
    refs = []
    # Use "Tumor" folder as reference for positive detection
    target_folder = os.path.join(DATASET_DIR, "Tumor")
    if not os.path.exists(target_folder):
        st.error(f"Folder not found: {target_folder}")
        return torch.empty(0)
        
    # Load up to 20 reference images
    for f in os.listdir(target_folder)[:20]:
        img_path = os.path.join(target_folder, f)
        try:
            img = transform(Image.open(img_path).convert("RGB"))
            img = img.unsqueeze(0).to(DEVICE)
            with torch.no_grad():
                refs.append(_model.encoder(img))
        except Exception as e:
            continue
            
    if not refs:
        return torch.empty(0)
        
    return torch.cat(refs)

# ============================================================
# STREAMLIT UI
# ============================================================

st.set_page_config("Brain Tumor Detection", layout="centered")
st.title("🧠 Brain Tumor Detection System")
st.caption("CNN + Siamese Neural Network (Automatic Pipeline)")

# -------------------------------
# MODEL CHECK
# -------------------------------
if not os.path.exists(MODEL_PATH):
    model = train_model()
else:
    st.success("✅ Existing model found — loading model")
    model = load_model()

# -------------------------------
# EVALUATION
# -------------------------------
st.subheader("📊 Model Evaluation Metrics")
metrics = evaluate_model(model)

cols = st.columns(5)
for col, (k, v) in zip(cols, metrics.items()):
    col.metric(k, round(v, 4))

# -------------------------------
# PREDICTION
# -------------------------------
st.subheader("📤 Upload MRI Image for Prediction")

ref_embeddings = load_reference_embeddings(model)
uploaded = st.file_uploader("Upload MRI Image", type=["jpg", "png", "jpeg"])

if uploaded:
    image = Image.open(uploaded).convert("RGB")
    st.image(image, caption="Uploaded MRI", use_container_width=True)

    img = transform(image).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        emb = model.encoder(img)
        dist = torch.cdist(emb, ref_embeddings).mean().item()

    st.metric("Embedding Distance", round(dist, 4))

    if dist < THRESHOLD:
        st.error("🟥 Tumor Detected")
    else:
        st.success("🟩 No Tumor Detected")
