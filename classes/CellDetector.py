"""
Cellpose-SAM Processor module
"""

import numpy as np
from typing import Dict, List, Tuple, Optional, Union
from pathlib import Path
import json
from ultralytics import YOLO

import matplotlib.pyplot as plt

class CellDetector:
    """
    Segmentation class using Cellpose model.
    """
    
    def __init__(
        self,
        model_path: str
    ):
        self.model = YOLO(model_path)
    
    def detect_cells(
        self,
        image: np.ndarray,
        threshold: float = 0.25,
        display: bool = False
    ) -> List[Dict[str, Union[int, float, Tuple[int, int, int, int]]]]:
        results = self.model.predict(source=image, conf=threshold, save=False, save_txt=False)
        detections = []
        
        for result in results:
            boxes = result.boxes
            for box in boxes:
                cls_id = int(box.cls[0])
                conf = float(box.conf[0])
                xyxy = box.xyxy[0].cpu().numpy()
                x_min, y_min, x_max, y_max = map(int, xyxy)
                
                detection = {
                    "class_id": cls_id,
                    "confidence": conf,
                    "bbox": (x_min, y_min, x_max, y_max)
                }
                detections.append(detection)
        
        if display:
            result.show()
        
        return detections