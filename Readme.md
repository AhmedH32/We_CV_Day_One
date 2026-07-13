# WE_CV_Day_1: Intel Image Classification

A professional-grade computer vision pipeline built for the **Intel Image Classification** dataset using transfer learning and modern convolutional neural networks.

This project explores the complete deep learning workflow—from data preprocessing and architecture benchmarking to training optimization and deployment of the best-performing model as a production-ready local web application.

**Dataset:** https://www.kaggle.com/datasets/puneet6060/intel-image-classification

---

# 🏆 Final Model Performance

After benchmarking multiple transfer learning architectures, **ConvNeXt-Base** achieved the best overall performance and was selected for deployment.

| Metric | Result |
|--------|-------:|
| **Best Validation Loss** | **0.5304** |
| **Peak Validation Accuracy** | **95.4%** |
| **Training Epochs** | **11 (Early Stopping)** |
| **Classes** | 6 Scene Categories |

The classifier predicts:

- Buildings
- Forest
- Glacier
- Mountain
- Sea
- Street

---

# 📖 Project Overview

This repository covers the complete computer vision engineering lifecycle:

- Data preprocessing
- Advanced data augmentation
- Transfer learning
- CNN architecture benchmarking
- Hyperparameter optimization
- Mixed Precision (AMP)
- OneCycle Learning Rate Scheduling
- Early Stopping
- Automatic checkpointing
- Flask inference API
- Interactive web interface
- Production-ready deployment

---

# 🛠 Engineering Journey

## 1. Data Preprocessing & Augmentation

To improve generalization and minimize overfitting, a stronger augmentation pipeline was implemented.

### Preprocessing

- Image resizing
- ImageNet normalization
- Tensor conversion

### Data Augmentation

- `RandomResizedCrop`
- `RandomHorizontalFlip`
- `TrivialAugmentWide`

These augmentations significantly improved robustness compared to simple resizing alone.

---

## 2. Model Benchmark

Several pretrained CNN architectures were evaluated using identical training pipelines.

| Model | Validation Accuracy | Status |
|--------|--------------------:|--------|
| ResNet18 | **94.23%** | Baseline |
| EfficientNet-B0 | **93.76%** | Lightweight Alternative |
| ConvNeXt-Tiny | **94.90%** | Excellent Performance |
| **ConvNeXt-Base** | **95.40%** | **Final Production Model** |

ConvNeXt-Base consistently achieved the highest validation accuracy while maintaining strong generalization.

---

## 3. Training Improvements

The training pipeline incorporates several production-oriented optimizations.

### Training Features

- Transfer Learning
- Mixed Precision Training (AMP)
- OneCycle Learning Rate Scheduler
- Early Stopping
- Automatic Checkpoint Saving
- GPU Acceleration (CUDA)
- Best-model restoration after training

The scheduler dynamically adjusts the learning rate throughout training, while Early Stopping prevents overfitting by restoring the optimal checkpoint.

---

# 🏗 Technical Architecture

## Backend (`app.py`)

The backend is implemented using **Flask** and provides a lightweight inference server.

### Features

- Dynamic `state_dict` loading
- Architecture compatibility across environments
- Automatic checkpoint loading
- Robust image preprocessing
- JSON API responses
- Multiple upload key support (`file`, `image`)

### Image Processing Pipeline

Uploaded images automatically undergo:

- RGBA → RGB conversion
- Resize (short side = 256 pixels)
- Center Crop (224×224)
- ImageNet normalization
- Tensor conversion

Supported image formats:

- JPG
- JPEG
- PNG
- WEBP

---

## Frontend (`index.html`)

The frontend is built with:

- HTML5
- Tailwind CSS
- JavaScript

### Features

- Drag-and-drop upload
- Responsive interface
- Real-time predictions
- Confidence percentages
- Animated probability bars
- Mobile-friendly layout

---

# 📂 Project Structure

```text
WE_CV_Day_1/
│
├── app.py
├── index.html
├── notebook.ipynb
├── convnext_base_intel.pth
├── static/
├── uploads/
├── README.md
└── requirements.txt
```

---

# 🚀 Running the Project

## Requirements

- Python 3.12+

Install dependencies:

```bash
pip install torch torchvision flask flask-cors pillow
```

---

## Clone the Repository

```bash
git clone https://github.com/AhmedH32/WE_CV_Day_1.git
cd WE_CV_Day_1
```

---

## Model Weights

Place the trained checkpoint in the project root:

```text
convnext_base_intel.pth
```

> **Note:** The model weights are excluded from Git due to GitHub file size limitations. Download or copy the checkpoint manually before running the application.

During training, checkpoints are automatically saved and the best-performing model is restored after training completes.

---

## Launch the Flask API

```bash
python app.py
```

The server will start locally.

---

## Open the Frontend

Open:

```text
index.html
```

inside your browser.

Upload or drag-and-drop an image to receive:

- Predicted class
- Confidence score
- Probability distribution across all classes

---

# 📈 Benchmark Results

| Architecture | Validation Accuracy |
|--------------|--------------------:|
| ResNet18 | **94.23%** |
| EfficientNet-B0 | **93.76%** |
| ConvNeXt-Tiny | **94.90%** |
| **ConvNeXt-Base** | **95.40%** |

ConvNeXt-Base demonstrated the best balance of feature extraction capability and classification accuracy, making it the final deployment model.

---

# 💻 Technologies Used

### Deep Learning

- PyTorch
- TorchVision

### Backend

- Flask
- Flask-CORS
- Pillow

### Frontend

- HTML5
- Tailwind CSS
- JavaScript

### Training Techniques

- Transfer Learning
- Mixed Precision (AMP)
- OneCycleLR
- Early Stopping
- TrivialAugmentWide

---

# 🔮 Future Improvements

- Vision Transformers (ViT)
- ConvNeXt V2
- ONNX Export
- TensorRT Optimization
- Docker Deployment
- Cloud Deployment (Azure/AWS)
- Batch Inference API
- Grad-CAM Explainability
- Model Quantization

---

# 👨‍💻 Author

**Ahmed Hassan**

Computer Engineering Student

GitHub: https://github.com/AhmedH32

---

# 📜 License

This project is intended for educational and research purposes.