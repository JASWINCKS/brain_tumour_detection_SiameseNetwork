# 🧠 Brain Tumor Detection System

A high-performance medical imaging solution utilizing **Siamese Neural Networks** and **Convolutional Neural Networks (CNN)** to detect brain tumors from MRI scans. This project features a full end-to-end pipeline from automated training to a user-friendly Streamlit dashboard.

---

## 🚀 Key Features

*   **Siamese Architecture**: Beyond simple classification, this system uses a Siamese Network with a **ResNet-18** backbone to learn high-dimensional embeddings for MRI scans.
*   **Automatic Pipeline**: Checks for existing weights—auto-trains and evaluates if none are found.
*   **Deep Learning Framework**: Built with **PyTorch** and **Torchvision** for professional-grade performance.
*   **Full Metrics Dashboard**: Displays real-time Accuracy, Precision, Recall, F1-score, and ROC-AUC.
*   **Interactive Web UI**: Easily upload MRI images and get instant predictions via a modern **Streamlit** interface.
*   **Robust Preprocessing**: Integrated image normalization, resizing (224x224), and tensor conversion optimized for MRI data.

---

## 🛠️ Technology Stack

*   **Language**: Python 3.12+
*   **Model Backbone**: ResNet-18 (Pre-trained on ImageNet)
*   **Deep Learning**: PyTorch
*   **Web Framework**: Streamlit
*   **Data Science**: NumPy, Scikit-Learn (Metrics), PIL (Image Processing)
*   **Notebooks**: Jupyter / Kaggle (Initial CNN Prototyping)

---

## 📐 Network Architecture

The project implements a **Siamese Neural Network** optimized for medical image similarity:

1.  **Encoder**: A ResNet-18 feature extractor that maps MRI images into a **128-dimensional** embedding space.
2.  **Loss Function**: Uses **Contrastive Loss** to minimize the distance between images of the same class (intra-class) and maximize the distance between different classes (inter-class).
3.  **Classification Strategy**: Prediction is based on the **Euclidean Distance** between the input image and a set of reference "Tumor" embeddings. If the distance is below a calibrated threshold (`0.7`), a tumor is detected.

---

## 📁 Project Structure

```text
brain_tumor_detection/
├── Data/
│   ├── Healthy/      # MRI scans without tumors
│   └── Tumor/        # MRI scans with tumors
├── app.py            # Main Streamlit Application (Web Interface)
├── main.py           # CLI version for Train/Eval/Predict
├── brain-tumor-classification-with-simple-cnn.ipynb # Initial Research Notebook
└── siamese_brain_tumor.pth  # Trained Model Weights
```

---

## 🏃 Getting Started

### 1. Installation

Clone the repository and install the required dependencies:

```bash
pip install torch torchvision torchaudio
pip install streamlit pillow scikit-learn numpy
```

### 2. Running the Web Application

The simplest way to use the system is through the Streamlit UI:

```bash
streamlit run app.py
```

### 3. CLI Usage

You can also use the command line for specific tasks:

*   **Train/Evaluate Only**:
    ```bash
    python main.py --train
    python main.py --eval
    ```

*   **Single Image Prediction**:
    ```bash
    python main.py --predict "path/to/mri_image.jpg"
    ```

---

## 📊 Evaluation & Performance

The model evaluation is performed on a validation split, providing the following metrics:
- **Accuracy**: General correctness of the model.
- **Recall**: Crucial for medical tasks (minimizing False Negatives).
- **ROC-AUC**: Measures the model's ability to distinguish between classes across thresholds.

---

## 🛡️ Disclaimer
*This tool is designed for educational and research purposes only. It is not intended for clinical diagnosis or a substitute for professional medical advice.*
