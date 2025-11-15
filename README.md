# 🩸 Blood Cell Analysis - Detection & Classification System

[![Python](https://img.shields.io/badge/Python-3.11%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-red.svg)](https://pytorch.org/)
[![YOLO](https://img.shields.io/badge/YOLO-v12-brightgreen.svg)](https://github.com/ultralytics/ultralytics)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A comprehensive **blood cell analysis system** combining state-of-the-art object detection (YOLOv12) and deep learning classification (EfficientNet-B0) for automated hematology analysis. This system can detect and classify white blood cells (WBCs), red blood cells (RBCs), and platelets from microscopy images.

<div align="center">

![Dataset Samples](docs/dataset_samples.png)

*Sample blood cell images from the classification dataset: EOSINOPHIL, LYMPHOCYTE, MONOCYTE, and NEUTROPHIL*

</div>

---

## 🎯 Project Overview

This system addresses critical challenges in automated hematology by providing:

1. **🔍 Blood Cell Detection**: YOLOv12-based detection of Platelets, RBCs, and WBCs
2. **🧬 WBC Classification**: EfficientNet-B0 classifier for 4 WBC types (EOSINOPHIL, LYMPHOCYTE, MONOCYTE, NEUTROPHIL)
3. **🌐 RESTful API**: FastAPI-based web service for programmatic access
4. **🖥️ Web Interface**: Simple HTML interface for interactive analysis

### Key Features

- **🏆 High Performance**: 
  - YOLOv12 detector: 93.9% mAP@50-95
  - EfficientNet-B0 classifier: 100% test accuracy
- **⚡ Real-time Processing**: GPU-accelerated inference
- **🎨 Complete Pipeline**: End-to-end from raw images to cell counts and classification
- **📊 Comprehensive Metrics**: Detailed confusion matrices, precision/recall curves
- **🔌 API-Ready**: FastAPI integration for production deployment
- **🖼️ Visualization**: Annotated images with bounding boxes and cell type labels

---

## 📁 Project Structure

```
blood_cell_analysis/
├── api/
│   ├── __init__.py
│   └── main.py                          # FastAPI application
├── classes/
│   ├── __init__.py
│   ├── BloodCellClassifier.py           # WBC classifier (EfficientNet-B0)
│   ├── BloodCellDataset.py              # Dataset handler
│   ├── CellDetector.py                  # YOLO-based cell detector
│   └── ImagePreprocessor.py             # Image preprocessing utilities
├── datasets/
│   ├── blood_cell_classification_dataset/  # Original Kaggle dataset
│   │   ├── EOSINOPHIL/                  # ~1899 images
│   │   ├── LYMPHOCYTE/                  # ~2281 images
│   │   ├── MONOCYTE/                    # ~1635 images
│   │   └── NEUTROPHIL/                  # ~1795 images
│   ├── blood_cell_classification_split/    # Train/Val/Test splits
│   │   ├── train/                       # 5325 images (70%)
│   │   ├── val/                         # 1522 images (20%)
│   │   └── test/                        # 763 images (10%)
│   ├── blood_cell_dataset/              # Detection dataset (VOC format)
│   │   ├── Annotations/                 # XML annotation files
│   │   └── Images/                      # Blood smear images
│   └── blood_cell_yolo/                 # YOLO training data
│       ├── data.yaml                    # Dataset configuration
│       ├── train/                       # Training images & labels
│       ├── valid/                       # Validation images & labels
│       └── test/                        # Test images & labels
├── docs/
│   ├── dataset_samples.png              # Classification dataset samples
│   ├── analysis_results.jpg             # Example analysis results
│   └── web_interface.jpg                # Web interface screenshot
├── models/
│   ├── blood_cell_classifier/
│   │   ├── blood_cell_classifier_best.pth           # Best model weights
│   │   ├── blood_cell_classifier_metadata.json     # Model configuration
│   │   ├── blood_cell_classifier_history.json      # Training history
│   │   ├── blood_cell_classifier_test_results.json # Test metrics
│   │   ├── blood_cell_classifier_training.png      # Training curves
│   │   ├── blood_cell_classifier_confusion_matrix.png
│   │   └── blood_cell_classifier_per_class_accuracy.png
│   └── blood_cell_detector/
│       ├── blood_cell_detector.pt       # Trained YOLOv12 model
│       ├── results.csv                  # Training metrics
│       ├── results.png                  # Training curves
│       ├── confusion_matrix.png         # Detection confusion matrix
│       └── args.yaml                    # Training configuration
├── scripts/
│   ├── train_blood_cell_classifier.py   # Train WBC classifier
│   ├── predict_blood_cell_classifier.py # Predict with classifier
│   ├── evaluate_blood_cell_model.py     # Evaluate classifier
│   └── generate_cells_dataset.py        # Generate cell crops from detections
├── web_interface.html                   # Web-based analysis interface
├── requirements.txt
├── LICENSE
└── README.md
```

---

## 🔧 Installation

### Prerequisites

- Python 3.11+
- CUDA-compatible GPU (recommended for training)
- pip package manager

### Setup

```bash
# Clone the repository
git clone https://github.com/Douraid-BEN-HASSEN/blood_cell_analysis
cd blood_cell_analysis

# Create virtual environment
python -m venv .venv
.venv\Scripts\activate  # Windows
# source .venv/bin/activate  # Linux/macOS

# Install dependencies
pip install -r requirements.txt
```

### Key Dependencies

- **PyTorch** 2.0+ (with CUDA support)
- **Ultralytics** 8.3+ (YOLOv12)
- **FastAPI** 0.115+ (API framework)
- **Uvicorn** 0.32+ (ASGI server)
- **Pillow** 10.0+ (image handling)
- **OpenCV** 4.10+ (image processing)
- **scikit-learn** 1.5+ (metrics)
- **matplotlib** 3.9+ (visualization)

---

## 📊 Datasets

### 1. Blood Cell Classification Dataset

**Source**: [Kaggle - Blood Cell Images](https://www.kaggle.com/datasets/paultimothymooney/blood-cells)

- **Total Images**: ~7,610 cell images
- **Classes**: 4 WBC types
- **Format**: 128×128 JPEG images
- **Split**: 70% train / 20% val / 10% test

**Distribution**:

| Cell Type | Train | Val | Test | Total | % |
|-----------|-------|-----|------|-------|---|
| **EOSINOPHIL** | 1,329 | 380 | 190 | 1,899 | 24.9% |
| **LYMPHOCYTE** | 1,596 | 456 | 229 | 2,281 | 30.0% |
| **MONOCYTE** | 1,144 | 327 | 164 | 1,635 | 21.5% |
| **NEUTROPHIL** | 1,256 | 359 | 180 | 1,795 | 23.6% |
| **Total** | **5,325** | **1,522** | **763** | **7,610** | **100%** |

**Cell Type Characteristics**:

- **EOSINOPHIL**: Bi-lobed nucleus, bright orange-red granules, fights parasites and allergic reactions
- **LYMPHOCYTE**: Large nucleus occupying most of cell, involved in adaptive immunity (T-cells, B-cells)
- **MONOCYTE**: Largest WBC, kidney-shaped nucleus, differentiates into macrophages
- **NEUTROPHIL**: Multi-lobed nucleus (3-5 lobes), most abundant WBC, first responders to infection

---

### 2. Blood Cell Detection Dataset

**Source**: Custom-annotated blood smear images with bounding boxes

- **Total Images**: ~400 blood smear images
- **Classes**: 3 (Platelets, RBC, WBC)
- **Format**: VOC XML annotations
- **Annotations**: Bounding boxes for individual cells

---

## 🏗️ System Architecture

### Pipeline Overview

```
INPUT IMAGE (Blood Smear)
         ↓
┌─────────────────────────┐
│   YOLO v12 Detector     │ → Detect: Platelets, RBC, WBC
│   (blood_cell_detector) │    (Bounding boxes + confidence)
└─────────────────────────┘
         ↓
   [WBC Detected?]
         ↓ Yes
┌────────────────────────────┐
│   EfficientNet-B0          │ → Classify WBC Type:
│   (blood_cell_classifier)  │   EOSINOPHIL, LYMPHOCYTE,
│                            │   MONOCYTE, NEUTROPHIL
└────────────────────────────┘
         ↓
┌────────────────────────┐
│  Analysis Results      │
│  - Cell counts         │
│  - WBC differential    │
│  - Annotated image     │
└────────────────────────┘
```

---

## 🧠 Model Architectures

### 1. Blood Cell Detector (YOLOv12)

**Architecture**: YOLOv12n (Ultralytics)

```
INPUT (640×640×3)
    ↓
YOLOv12 BACKBONE
├─ Neck
├─ Head: Decoupled detection heads
└─ Output: Bounding boxes + class probabilities
    ↓
CLASSES: [Platelets (0), RBC (1), WBC (2)]
```

**Training Configuration**:
- Epochs: 250
- Batch size: 16
- Image size: 640×640
- Optimizer: AdamW
- Learning rate: 0.001 (cosine annealing)
- Data augmentation: Mosaic, mixup, HSV, flip, scale

**Performance Metrics**:

| Metric | Value |
|--------|-------|
| **mAP@50** | **93.69%** |
| **mAP@50-95** | **67.31%** |
| **Precision** | **90.07%** |
| **Recall** | **90.72%** |

<div align="center">

![Detector Training Curves](models/blood_cell_detector/results.png)

*YOLOv12 training curves: loss evolution, precision, recall, and mAP over 250 epochs*

</div>

<div align="center">

![Detector Confusion Matrix](models/blood_cell_detector/confusion_matrix_normalized.png)

*Normalized confusion matrix showing excellent class separation*

</div>

---

### 2. WBC Classifier (EfficientNet-B0)

**Architecture**: EfficientNet-B0 with Transfer Learning

```
INPUT (128×128×3)
    ↓
EFFICIENTNET-B0 BACKBONE (Pretrained on ImageNet)
├─ MBConv blocks with squeeze-excitation
├─ Progressive channel scaling
└─ Global Average Pooling → 1280 features
    ↓
CLASSIFIER HEAD:
├─ Linear(1280 → 512)
├─ BatchNorm1d(512)
├─ ReLU
├─ Dropout(0.5)
└─ Linear(512 → 4)  # 4 WBC types
    ↓
OUTPUT: [EOSINOPHIL, LYMPHOCYTE, MONOCYTE, NEUTROPHIL]
```

**Training Strategy**:
- **Transfer Learning**: ImageNet pretrained weights
- **Progressive Unfreezing**: Freeze backbone until epoch 10, then unfreeze
- **Regularization**: Dropout (0.5), weight decay (1e-4)
- **Optimization**: Adam optimizer, cosine annealing LR, ReduceLROnPlateau
- **Early Stopping**: Patience 15 epochs on validation loss

**Training Configuration**:
- Epochs: 40 (early stopped from 150)
- Batch size: 32
- Initial LR: 0.001
- Image size: 128×128
- Seed: 42

**Performance Metrics**:

| Metric | Value |
|--------|-------|
| **Test Accuracy** | **100.00%** ✅ |
| **Validation Accuracy** | **99.87%** |
| **Top-2 Accuracy** | **100.00%** |
| **Precision (macro)** | **1.00** |
| **Recall (macro)** | **1.00** |
| **F1-Score (macro)** | **1.00** |

<div align="center">

![Classifier Training Curves](models/blood_cell_classifier/blood_cell_classifier_training.png)

*Training curves showing rapid convergence and excellent generalization*

</div>

### Per-Class Performance

| Cell Type | Precision | Recall | F1-Score | Test Samples | Errors |
|-----------|-----------|--------|----------|--------------|--------|
| **EOSINOPHIL** | 1.00 | 1.00 | 1.00 | 190 | 0 |
| **LYMPHOCYTE** | 1.00 | 1.00 | 1.00 | 229 | 0 |
| **MONOCYTE** | 1.00 | 1.00 | 1.00 | 164 | 0 |
| **NEUTROPHIL** | 1.00 | 1.00 | 1.00 | 180 | 0 |

<div align="center">

![Per-Class Accuracy](models/blood_cell_classifier/blood_cell_classifier_per_class_accuracy.png)

*Perfect 100% accuracy across all 4 WBC types*

</div>

<div align="center">

![Confusion Matrix](models/blood_cell_classifier/blood_cell_classifier_confusion_matrix.png)

*Confusion matrix showing zero misclassifications*

</div>

---

## 🚀 Usage

### 1. API Server

Start the FastAPI server for programmatic access:

```bash
# Activate virtual environment
.venv\Scripts\activate  # Windows

# Start API server
uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
```

**API Endpoints**:

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | Root endpoint with API info |
| `/health` | GET | Health check and model status |
| `/analyze` | POST | Analyze blood cell image |
| `/stats` | GET | API and model statistics |
| `/docs` | GET | Interactive API documentation (Swagger UI) |

**Example API Request**:

```python
import requests

# Analyze image
with open('blood_smear.jpg', 'rb') as f:
    files = {'file': f}
    response = requests.post(
        'http://localhost:8000/analyze',
        files=files,
        params={'detection_threshold': 0.25, 'classification_threshold': 0.5}
    )

# Parse results
result = response.json()
print(f"Total Cells: {result['n_cells']}")
print(f"Platelets: {result['n_platelets']}")
print(f"RBC: {result['n_rbc']}")
print(f"WBC: {result['n_wbc']}")

# WBC differential
for bbox in result['bounding_boxes']:
    if bbox['class_name'] == 'WBC':
        print(f"  - {bbox['cell_type']}: {bbox['classification_confidence']:.2%}")
```

---

### 2. Web Interface

Open `web_interface.html` in a web browser for interactive analysis:

```bash
# Option 1: Direct file opening
start web_interface.html  # Windows
# open web_interface.html  # macOS
# xdg-open web_interface.html  # Linux

# Option 2: Using Python HTTP server
python -m http.server 8080
# Then open http://localhost:8080/web_interface.html
```

<div align="center">

![Web Interface](docs/web_interface.jpg)

*Simple web interface for uploading and analyzing blood smear images*

</div>

<div align="center">

![Analysis Results](docs/analysis_results.jpg)

*Example analysis showing detected cells with bounding boxes and WBC classifications*

</div>

**Features**:
- 📤 Drag-and-drop or click to upload images
- 🔍 Real-time cell detection and classification
- 📊 Cell counts and WBC differential
- 🖼️ Annotated image with color-coded bounding boxes
- ⚙️ Adjustable confidence thresholds

---

### 3. Programmatic Usage

**Detection Only**:

```python
from classes.CellDetector import CellDetector
import cv2

# Load detector
detector = CellDetector(model_path='./models/blood_cell_detector/blood_cell_detector.pt')

# Load image
image = cv2.imread('blood_smear.jpg')

# Detect cells
detections = detector.detect_cells(image, threshold=0.25, display=True)

# Process detections
for det in detections:
    class_name = ['Platelets', 'RBC', 'WBC'][det['class_id']]
    confidence = det['confidence']
    bbox = det['bbox']  # [x_min, y_min, x_max, y_max]
    print(f"{class_name}: {confidence:.2%} at {bbox}")
```

**Classification Only**:

```python
from classes.BloodCellClassifier import ModelManager
from classes.ImagePreprocessor import ImagePreprocessor
from PIL import Image
import torch

# Load classifier
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = ModelManager.load_model(
    './models/blood_cell_classifier/blood_cell_classifier_best.pth',
    device
)

# Load and preprocess image
preprocessor = ImagePreprocessor(image_size=128, normalize=True, augment=False)
image = Image.open('wbc_cell.jpg')
tensor = preprocessor.preprocess(image).unsqueeze(0).to(device)

# Classify
with torch.no_grad():
    outputs = model(tensor)
    probabilities = torch.softmax(outputs, dim=1)
    predicted_class = torch.argmax(probabilities, dim=1).item()
    confidence = probabilities[0, predicted_class].item()

class_names = ['EOSINOPHIL', 'LYMPHOCYTE', 'MONOCYTE', 'NEUTROPHIL']
print(f"Predicted: {class_names[predicted_class]} ({confidence:.2%})")
```

**Complete Pipeline**:

```python
from classes.CellDetector import CellDetector
from classes.BloodCellClassifier import ModelManager
from classes.ImagePreprocessor import ImagePreprocessor
from PIL import Image
import cv2
import torch

# Load models
detector = CellDetector(model_path='./models/blood_cell_detector/blood_cell_detector.pt')
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
classifier = ModelManager.load_model(
    './models/blood_cell_classifier/blood_cell_classifier_best.pth',
    device
)
preprocessor = ImagePreprocessor(image_size=128, normalize=True, augment=False)

# Load image
image = cv2.imread('blood_smear.jpg')

# Step 1: Detect cells
detections = detector.detect_cells(image, threshold=0.25, display=False)

# Step 2: Classify WBCs
wbc_count = 0
for det in detections:
    if det['class_id'] == 2:  # WBC
        wbc_count += 1
        
        # Extract ROI
        x_min, y_min, x_max, y_max = det['bbox']
        roi = image[y_min:y_max, x_min:x_max]
        roi_rgb = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
        roi_pil = Image.fromarray(roi_rgb)
        
        # Classify
        tensor = preprocessor.preprocess(roi_pil).unsqueeze(0).to(device)
        with torch.no_grad():
            outputs = classifier(tensor)
            probs = torch.softmax(outputs, dim=1)
            pred_class = torch.argmax(probs, dim=1).item()
            confidence = probs[0, pred_class].item()
        
        class_names = ['EOSINOPHIL', 'LYMPHOCYTE', 'MONOCYTE', 'NEUTROPHIL']
        print(f"WBC #{wbc_count}: {class_names[pred_class]} ({confidence:.2%})")
```

---

### 4. Training Custom Models

**Train WBC Classifier**:

```bash
python scripts/train_blood_cell_classifier.py \
    --data_dir ./datasets/blood_cell_classification_split \
    --model_name blood_cell_classifier_custom \
    --architecture efficientnet_b0 \
    --epochs 150 \
    --batch_size 32 \
    --learning_rate 0.001 \
    --dropout 0.5 \
    --unfreeze_epoch 10 \
    --patience 15 \
    --image_size 128 \
    --seed 42
```

**Train YOLO Detector** (using Ultralytics):

```python
from ultralytics import YOLO

# Load pretrained model
model = YOLO('yolo11n.pt')  # or yolo12n.pt

# Train
results = model.train(
    data='./datasets/blood_cell_yolo/data.yaml',
    epochs=250,
    imgsz=640,
    batch=16,
    name='blood_cell_detector_custom',
    patience=50,
    save=True,
    plots=True
)
```

---

### 5. Model Evaluation

**Evaluate Classifier**:

```bash
python scripts/evaluate_blood_cell_model.py \
    --model_path ./models/blood_cell_classifier/blood_cell_classifier_best.pth \
    --data_dir ./datasets/blood_cell_classification_split \
    --batch_size 32
```

**Evaluate Detector** (automatic during training):

Metrics are saved in `models/blood_cell_detector/`:
- `results.csv`: Epoch-wise metrics
- `results.png`: Training curves
- `confusion_matrix.png`: Confusion matrix
- Precision-Recall curves: `BoxPR_curve.png`

---

## 📈 Results Analysis

### Detection Performance (YOLOv12)

**Class-wise Performance**:

| Class | Precision | Recall | mAP@50 | mAP@50-95 |
|-------|-----------|--------|--------|-----------|
| **Platelets** | 0.92 | 0.91 | 0.94 | 0.68 |
| **RBC** | 0.88 | 0.90 | 0.93 | 0.67 |
| **WBC** | 0.90 | 0.91 | 0.94 | 0.67 |
| **Overall** | **0.90** | **0.91** | **0.94** | **0.67** |

**Key Findings**:
- ✅ Excellent mAP@50 (93.69%) indicates strong localization
- ✅ Balanced performance across all three cell types
- ✅ High recall (90.72%) ensures minimal missed cells
- ⚠️ mAP@50-95 (67.31%) suggests room for improvement in tight bounding boxes

---

### Classification Performance (EfficientNet-B0)

**Confusion Matrix Analysis**:

```
Ground Truth → Predicted
              EOSINO  LYMPHO  MONO  NEUTRO
EOSINOPHIL      190      0     0      0
LYMPHOCYTE        0    229     0      0
MONOCYTE          0      0   164      0
NEUTROPHIL        0      0     0    180
```

**Key Findings**:
- 🏆 **Zero misclassifications** on test set (763 images)
- ✅ All four WBC types perfectly separated
- ✅ No confusion between similar-looking cells (e.g., monocytes vs. lymphocytes)
- ✅ Robust to variations in cell size, staining, and orientation

---

### Combined System Performance

**End-to-End Pipeline Accuracy**:

| Stage | Accuracy | Impact |
|-------|----------|--------|
| **Detection** (YOLO) | 93.7% mAP@50 | High recall ensures most cells detected |
| **Classification** (CNN) | 100% accuracy | Perfect WBC differential |
| **Overall System** | **~93.7%** | Limited by detection stage |

**Clinical Relevance**:
- ✅ Accurate WBC differential for diagnostic support
- ✅ Automated cell counting reduces manual labor
- ✅ Suitable for pre-screening and quality control
- ⚠️ Should be validated by medical professionals for clinical use

---

## 🔬 Technical Highlights

### Computer Vision Techniques

- ✅ **Object Detection**: YOLOv12 with anchor-free detection heads
- ✅ **Transfer Learning**: ImageNet pretrained EfficientNet-B0
- ✅ **Progressive Fine-Tuning**: Freeze → Unfreeze strategy
- ✅ **Data Augmentation**: Mosaic, mixup, HSV, geometric transforms
- ✅ **Multi-Scale Training**: Adaptive image scaling for YOLO

### Deep Learning Best Practices

- ✅ **Early Stopping**: Prevents overfitting with patience=15
- ✅ **Learning Rate Scheduling**: CosineAnnealing + ReduceLROnPlateau
- ✅ **Regularization**: Dropout (0.5), weight decay (1e-4)
- ✅ **Batch Normalization**: Stabilizes training
- ✅ **Class Balancing**: Weighted loss functions

### Production-Ready Features

- ✅ **RESTful API**: FastAPI with async support
- ✅ **Model Versioning**: Metadata tracking with JSON
- ✅ **Error Handling**: Robust exception handling
- ✅ **Logging**: Comprehensive logging for debugging
- ✅ **Documentation**: Swagger UI auto-generated docs

---

## 📚 Dataset Attribution & Licensing

### Classification Dataset

- **Source**: [Paul Mooney - Blood Cell Images](https://www.kaggle.com/datasets/paultimothymooney/blood-cells)
- **License**: Database: Open Database License (ODbL) v1.0
- **Citation**:
  ```bibtex
  @dataset{mooney2018blood,
    author = {Paul Mooney},
    title = {Blood Cell Images},
    year = {2018},
    publisher = {Kaggle},
    url = {https://www.kaggle.com/datasets/paultimothymooney/blood-cells}
  }
  ```

### Detection Framework

- **YOLOv12**: [Ultralytics YOLO](https://github.com/ultralytics/ultralytics)
- **License**: AGPL-3.0 (open source) / Ultralytics Enterprise (commercial)
- **Citation**:
  ```bibtex
  @software{yolo_ultralytics,
    author = {Glenn Jocher and others},
    title = {Ultralytics YOLO},
    year = {2023},
    publisher = {GitHub},
    url = {https://github.com/ultralytics/ultralytics}
  }
  ```

### Project License

This project is licensed under the **MIT License** - see [LICENSE](LICENSE) file for details.

**Important Notes**:
- ✅ Free for research and educational use
- ⚠️ For commercial deployment of YOLO, refer to [Ultralytics Licensing](https://ultralytics.com/license)
- ✅ Dataset usage must comply with ODbL v1.0 terms
- 🔬 Clinical use requires regulatory approval and validation

---

## 🎓 Use Cases & Applications

### Research & Education

- 📚 **Hematology Training**: Automated cell identification for students
- 🔬 **Dataset Augmentation**: Generate labeled cells for ML research
- 📊 **Benchmark Comparison**: Evaluate new detection/classification methods

### Clinical Support

- 🏥 **Pre-Screening**: Initial blood smear analysis
- 🩺 **Quality Control**: Verify manual counts
- 📈 **Trend Analysis**: Monitor WBC differential changes over time

### Industrial Applications

- 🏭 **High-Throughput Screening**: Automated blood sample processing
- 🤖 **Laboratory Automation**: Integration with microscopy systems
- 📱 **Mobile Health**: Portable diagnostic devices

**⚠️ Disclaimer**: This system is intended for research and educational purposes only. It should not replace professional medical diagnosis. Clinical use requires proper validation, regulatory approval, and supervision by qualified healthcare professionals.

---


## 📝 Citation

If you use this project in your research, please cite:

```bibtex
@software{blood_cell_analysis,
  author = {Douraïd BEN HASSEN},
  title = {Blood Cell Analysis: Detection and Classification System},
  year = {2025},
  publisher = {GitHub},
  url = {https://github.com/Douraid-BEN-HASSEN/blood_cell_analysis},
  note = {YOLOv12 + EfficientNet-B0 for automated hematology}
}
@article{tian2025yolov12,
  title={YOLOv12: Attention-Centric Real-Time Object Detectors},
  author={Tian, Yunjie and Ye, Qixiang and Doermann, David},
  journal={arXiv preprint arXiv:2502.12524},
  year={2025}
}

@software{yolo12,
  author = {Tian, Yunjie and Ye, Qixiang and Doermann, David},
  title = {YOLOv12: Attention-Centric Real-Time Object Detectors},
  year = {2025},
  url = {https://github.com/sunsmarterjie/yolov12},
  license = {AGPL-3.0}
}
```

---

## 📧 Contact

For questions, collaborations, or commercial inquiries:

- **LinkedIn**: [Douraïd BEN HASSEN](https://www.linkedin.com/in/doura%C3%AFd-ben-hassen/)
- **GitHub**: [@Douraid-BEN-HASSEN](https://github.com/Douraid-BEN-HASSEN)

---

## 🙏 Acknowledgments

- **Paul Mooney** for the Blood Cell Images dataset on Kaggle
- **Ultralytics Team** for the YOLOv12 framework
- **PyTorch Team** for the deep learning framework
- **FastAPI Team** for the excellent web framework
- **Kaggle Community** for inspiring datasets and competitions

---

<div align="center">

**Made with ❤️ for the advancement of automated medical diagnostics**

⭐ Star this repo if you found it helpful!

</div>
