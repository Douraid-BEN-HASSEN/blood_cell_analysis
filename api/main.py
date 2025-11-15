"""
FastAPI API for Blood Cell Analysis
Combines detection (YOLO) and classification (CNN) for complete blood cell analysis.
"""

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Dict, Optional
import os
import sys
from pathlib import Path
import numpy as np
from PIL import Image
import io
import cv2
import torch
import base64

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

from classes.CellDetector import CellDetector
from classes.BloodCellClassifier import ModelManager as ClassifierManager
from classes.ImagePreprocessor import ImagePreprocessor

# Configuration
DETECTOR_MODEL_PATH = os.getenv('DETECTOR_MODEL_PATH', './models/blood_cell_detector/blood_cell_detector.pt')
CLASSIFIER_MODEL_PATH = os.getenv('CLASSIFIER_MODEL_PATH', './models/blood_cell_classifier/blood_cell_classifier_best.pth')
CLASSIFIER_METADATA_PATH = os.getenv('CLASSIFIER_METADATA_PATH', './models/blood_cell_classifier/blood_cell_classifier_metadata.json')

# Initialize FastAPI
app = FastAPI(
    title="Blood Cell Analysis API",
    description="Complete blood cell analysis: detection, classification, and counting",
    version="1.0.0"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global models
detector = None
classifier = None
preprocessor = None
class_names = None


@app.on_event("startup")
async def startup_event():
    """Load models on startup."""
    global detector, classifier, preprocessor, class_names
    
    print("🚀 Loading models...")
    
    try:
        # Load detector (YOLO)
        print(f"   Loading detector from: {DETECTOR_MODEL_PATH}")
        detector = CellDetector(model_path=DETECTOR_MODEL_PATH)
        print("   ✅ Detector loaded")
        
        # Load classifier (CNN)
        print(f"   Loading classifier from: {CLASSIFIER_MODEL_PATH}")
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        classifier = ClassifierManager.load_model(CLASSIFIER_MODEL_PATH, device)
        print("   ✅ Classifier loaded")
        
        # Load classifier metadata
        import json
        with open(CLASSIFIER_METADATA_PATH, 'r') as f:
            metadata = json.load(f)
        
        class_names = metadata['class_names']
        image_size = metadata.get('image_size', 128)
        
        # Create preprocessor
        preprocessor = ImagePreprocessor(image_size=image_size, normalize=True, augment=False)
        
        print(f"   ✅ Preprocessor created (image_size={image_size})")
        print(f"   ✅ WBC Classes: {class_names}")
        print("✅ All models loaded successfully!")
        
    except Exception as e:
        print(f"❌ Error loading models: {e}")
        detector = None
        classifier = None
        preprocessor = None


# Pydantic models
class BoundingBox(BaseModel):
    """Bounding box information."""
    x_min: int
    y_min: int
    x_max: int
    y_max: int
    class_name: str
    confidence: float
    cell_type: Optional[str] = None  # For WBC: specific type (EOSINOPHIL, etc.)
    classification_confidence: Optional[float] = None  # For WBC: classifier confidence


class AnalysisResult(BaseModel):
    """Complete analysis result."""
    n_cells: int
    n_platelets: int
    n_rbc: int
    n_wbc: int
    bounding_boxes: List[Dict]
    image: str  # Base64 encoded image


class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    models_loaded: bool
    detector: bool
    classifier: bool


# Routes
@app.get("/", tags=["Root"])
async def root():
    """Root endpoint."""
    return {
        "message": "Blood Cell Analysis API",
        "version": "1.0.0",
        "endpoints": {
            "health": "/health",
            "analyze": "/analyze (POST)",
            "docs": "/docs"
        }
    }


@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check():
    """Check API and models status."""
    return {
        "status": "healthy" if (detector is not None and classifier is not None) else "unhealthy",
        "models_loaded": (detector is not None and classifier is not None),
        "detector": detector is not None,
        "classifier": classifier is not None
    }


@app.post("/analyze", response_model=AnalysisResult, tags=["Analysis"])
async def analyze_blood_cells(
    file: UploadFile = File(...),
    detection_threshold: float = 0.25,
    classification_threshold: float = 0.5
):
    """
    Complete blood cell analysis.
    
    Args:
        file: Image file (JPEG, PNG)
        detection_threshold: Detection confidence threshold (default: 0.25)
        classification_threshold: Minimum confidence for classification (default: 0.5)
        
    Returns:
        AnalysisResult: Complete analysis with counts, bounding boxes, and annotated image
    """
    if detector is None or classifier is None:
        raise HTTPException(
            status_code=503,
            detail="Models not loaded. Check /health endpoint."
        )
    
    # Verify file type
    if not file.content_type.startswith('image/'):
        raise HTTPException(
            status_code=400,
            detail="File must be an image (JPEG, PNG)"
        )
    
    try:
        # Read image
        contents = await file.read()
        image_pil = Image.open(io.BytesIO(contents)).convert('RGB')
        image_np = np.array(image_pil)
        image_bgr = cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR)
        
        # Step 1: Detect all cells with YOLO
        detections = detector.detect_cells(image_bgr, threshold=detection_threshold, display=False)
        
        # Initialize counts
        n_platelets = 0
        n_rbc = 0
        n_wbc = 0
        bounding_boxes = []
        
        # Step 2: Process each detection
        for detection in detections:
            class_id = detection['class_id']
            confidence = detection['confidence']
            x_min, y_min, x_max, y_max = detection['bbox']
            
            # Determine class name
            if class_id == 0:
                class_name = "Platelets"
                n_platelets += 1
                cell_type = None
                classification_confidence = None
                
            elif class_id == 1:
                class_name = "RBC"
                n_rbc += 1
                cell_type = None
                classification_confidence = None
                
            elif class_id == 2:
                class_name = "WBC"
                n_wbc += 1
                
                # Step 3: Classify WBC type
                # Extract ROI
                cell_roi = image_bgr[y_min:y_max, x_min:x_max]
                
                # Check if ROI is valid
                if cell_roi.size == 0 or cell_roi.shape[0] < 10 or cell_roi.shape[1] < 10:
                    cell_type = "WBC (unknown)"
                    classification_confidence = 0.0
                else:
                    device = 'cuda' if torch.cuda.is_available() else 'cpu'
                    # Convert to PIL and preprocess
                    cell_roi_rgb = cv2.cvtColor(cell_roi, cv2.COLOR_BGR2RGB)
                    cell_pil = Image.fromarray(cell_roi_rgb)
                    cell_tensor = preprocessor.preprocess(cell_pil, use_augmentation=False)
                    cell_tensor = cell_tensor.unsqueeze(0).to(device)
                    
                    # Classify
                    cell_tensor = cell_tensor.to(device)
                    
                    with torch.no_grad():
                        outputs = classifier(cell_tensor)
                        probabilities = torch.softmax(outputs, dim=1)
                        max_prob, predicted_idx = torch.max(probabilities, 1)
                        
                        classification_confidence = max_prob.item()
                        
                        # Only use classification if confidence is high enough
                        if classification_confidence >= classification_threshold:
                            cell_type = class_names[predicted_idx.item()]
                        else:
                            cell_type = "WBC (low confidence)"
            
            else:
                # Unknown class
                class_name = f"Unknown (class {class_id})"
                cell_type = None
                classification_confidence = None
            
            # Add to bounding boxes list
            bbox_dict = {
                "x_min": int(x_min),
                "y_min": int(y_min),
                "x_max": int(x_max),
                "y_max": int(y_max),
                "class_name": class_name,
                "confidence": float(confidence)
            }
            
            if cell_type is not None:
                bbox_dict["cell_type"] = cell_type
            if classification_confidence is not None:
                bbox_dict["classification_confidence"] = float(classification_confidence)
            
            bounding_boxes.append(bbox_dict)
        
        # Step 4: Draw annotations on image
        annotated_image = image_bgr.copy()
        
        # Define colors
        colors = {
            "Platelets": (255, 0, 0),    # Blue
            "RBC": (0, 0, 255),          # Red
            "WBC": (0, 255, 0)           # Green
        }
        
        # Sort bounding boxes by priority: Platelets first, RBC second, WBC last (foreground)
        platelets_boxes = [bbox for bbox in bounding_boxes if bbox['class_name'] == 'Platelets']
        rbc_boxes = [bbox for bbox in bounding_boxes if bbox['class_name'] == 'RBC']
        wbc_boxes = [bbox for bbox in bounding_boxes if bbox['class_name'] == 'WBC']
        other_boxes = [bbox for bbox in bounding_boxes if bbox['class_name'] not in ['Platelets', 'RBC', 'WBC']]
        
        # Draw in priority order: Platelets -> RBC -> Other -> WBC (WBC on top)
        for bbox in platelets_boxes + rbc_boxes + other_boxes + wbc_boxes:
            x_min = bbox['x_min']
            y_min = bbox['y_min']
            x_max = bbox['x_max']
            y_max = bbox['y_max']
            class_name = bbox['class_name']
            confidence = bbox['confidence']
            
            # Get color
            color = colors.get(class_name, (255, 255, 255))
            
            # Draw bounding box
            cv2.rectangle(annotated_image, (x_min, y_min), (x_max, y_max), color, 2)
            
            # Prepare label
            if class_name == "WBC" and "cell_type" in bbox:
                label = f"{bbox['cell_type']} ({bbox['classification_confidence']:.2f})"
            else:
                label = f"{class_name} ({confidence:.2f})"
            
            # Draw label background
            (label_width, label_height), baseline = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1
            )
            
            cv2.rectangle(
                annotated_image,
                (x_min, y_min - label_height - baseline - 5),
                (x_min + label_width, y_min),
                color,
                -1
            )
            
            # Draw label text
            cv2.putText(
                annotated_image,
                label,
                (x_min, y_min - baseline - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1
            )
        
        # Step 5: Convert image to base64
        _, buffer = cv2.imencode('.png', annotated_image)
        image_base64 = base64.b64encode(buffer).decode('utf-8')
        
        # Step 6: Prepare result
        n_cells = n_platelets + n_rbc + n_wbc
        
        result = {
            "n_cells": n_cells,
            "n_platelets": n_platelets,
            "n_rbc": n_rbc,
            "n_wbc": n_wbc,
            "bounding_boxes": bounding_boxes,
            "image": image_base64
        }
        
        return result
    
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error processing image: {str(e)}"
        )


@app.get("/stats", tags=["Statistics"])
async def get_statistics():
    """Get API statistics."""
    return {
        "status": "operational",
        "models": {
            "detector": "blood_cell_detector (YOLO)",
            "classifier": "blood_cell_classifier (EfficientNet-B0)",
            "classes": {
                "detection": ["Platelets (0)", "RBC (1)", "WBC (2)"],
                "classification": class_names if class_names else []
            }
        }
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

