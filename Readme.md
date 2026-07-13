# WE_CV_Day_1: Intel Image Classification

A professional-grade computer vision pipeline built for the **Intel Image Classification** dataset using transfer learning with modern CNN architectures.

The project explores the iterative optimization of multiple deep learning models, benchmarks their performance, and deploys the best-performing network as a production-ready local web application.

**Dataset:** https://www.kaggle.com/datasets/puneet6060/intel-image-classification

---

# 📖 Project Overview

This project covers the complete computer vision workflow:

- Data preprocessing and augmentation
- Transfer learning using pretrained CNNs
- Model benchmarking
- Hyperparameter optimization
- Production checkpointing
- Flask inference API
- Responsive web frontend
- End-to-end deployment

The classifier predicts one of six scene categories:

- Buildings
- Forest
- Glacier
- Mountain
- Sea
- Street

---

# 🛠 Engineering Journey

## 1. Data Preprocessing & Augmentation

To improve generalization and reduce overfitting, a stronger augmentation pipeline was implemented.

### Preprocessing

- Resize images to training resolution
- ImageNet normalization
- Tensor conversion

### Augmentations

- `RandomResizedCrop`
- `RandomHorizontalFlip`
- `TrivialAugmentWide`

This produced significantly better robustness than simple resizing alone.

---

## 2. Model Benchmark

Several transfer learning architectures were evaluated.

| Model | Validation Accuracy | Notes |
|--------|--------------------:|------|
| ResNet18 | **94.23%** | Strong baseline with fast convergence |
| EfficientNet-B0 | **93.76%** | Lightweight and parameter-efficient |
| ConvNeXt-Tiny | **94.90%** | Best overall performance |

### ConvNeXt-Base

Training of ConvNeXt-Base was interrupted due to connectivity limitations during experimentation.

To ensure reliable checkpointing and reproducible training, the project transitioned to **ConvNeXt-Tiny**, which achieved the best validation accuracy while maintaining reasonable training time.

---

## 3. Training Improvements

Several production-oriented improvements were added:

- Transfer learning
- Mixed Precision (AMP)
- OneCycle Learning Rate Scheduler
- Early Stopping
- Automatic checkpoint saving
- GPU acceleration when available

The training pipeline automatically restores the best checkpoint after completion.

---

## 4. Production Deployment

The trained model is deployed through a lightweight inference stack.

### Backend

- Flask
- Torch
- Pillow

Features:

- Automatic checkpoint loading
- Dynamic architecture loading
- Image preprocessing
- Probability prediction
- JSON API responses

### Frontend

Built using:

- HTML
- Tailwind CSS
- JavaScript

Features:

- Drag-and-drop image upload
- Responsive UI
- Top prediction
- Confidence scores
- Supports:

  - JPG
  - JPEG
  - PNG
  - WEBP

---

# 📂 Project Structure

```text
WE_CV_Day_1/
│
├── app.py
├── index.html
├── convnext_tiny_intel.pth
├── notebook.ipynb
├── static/
├── uploads/
└── README.md
```

---

# 🚀 Running the Project

## Requirements

- Python 3.12+
- PyTorch
- TorchVision
- Flask
- Flask-CORS
- Pillow

Install dependencies:

```bash
pip install torch torchvision flask flask-cors pillow
```

---

## Clone Repository

```bash
git clone https://github.com/AhmedH32/WE_CV_Day_1.git
cd WE_CV_Day_1
```

---

## Model Checkpoint

Place the trained checkpoint in the project root:

```text
convnext_tiny_intel.pth
```

During training, checkpoints are automatically saved to avoid losing progress.

---

## Launch the Flask API

```bash
python app.py
```

The server will start locally.

---

## Open the Frontend

Simply open

```text
index.html
```

inside your browser.

Upload or drag-and-drop an image to receive:

- Predicted class
- Confidence score
- Ranked probabilities

---

# 📈 Results

| Model | Validation Accuracy |
|--------|--------------------:|
| ResNet18 | **94.23%** |
| EfficientNet-B0 | **93.76%** |
| ConvNeXt-Tiny | **94.90%** |

ConvNeXt-Tiny provided the best trade-off between accuracy, convergence speed, and deployment efficiency.

---

# 💻 Technologies Used

- Python
- PyTorch
- TorchVision
- Flask
- HTML
- Tailwind CSS
- JavaScript
- Pillow

---

# 🔮 Future Improvements

- MobileNetV3 benchmarking
- Vision Transformer (ViT)
- ONNX export
- TensorRT optimization
- Docker deployment
- Cloud deployment
- Batch inference
- Grad-CAM visualization
- Model quantization

---

# 👨‍💻 Author

**Ahmed Hassan**

GitHub:

https://github.com/AhmedH32

---

# 📜 License

This project is intended for educational and research purposes.