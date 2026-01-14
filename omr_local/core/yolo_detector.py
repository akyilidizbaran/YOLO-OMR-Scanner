"""
YOLO-based OMR Bubble Detector Module.

This module provides bubble detection using YOLOv8 with automatic GPU/CPU selection.
It can detect both filled and empty bubbles on OMR sheets.
"""
import logging
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any
import numpy as np
import cv2

logger = logging.getLogger(__name__)

# Lazy imports to avoid loading torch on module import
_yolo_model = None
_device = None


def get_device() -> str:
    """
    Automatically detect the best available device (GPU or CPU).
    
    Returns:
        str: 'cuda' if GPU available, otherwise 'cpu'
    """
    global _device
    
    if _device is not None:
        return _device
    
    try:
        import torch
        if torch.cuda.is_available():
            _device = 'cuda'
            gpu_name = torch.cuda.get_device_name(0)
            logger.info(f"YOLO using GPU: {gpu_name}")
        else:
            _device = 'cpu'
            logger.info("YOLO using CPU (CUDA not available)")
    except ImportError:
        _device = 'cpu'
        logger.warning("PyTorch not found, defaulting to CPU")
    
    return _device


def load_model(model_path: Optional[str] = None, force_reload: bool = False):
    """
    Load YOLO model with automatic device selection.
    
    Args:
        model_path: Path to custom trained model. If None, uses default YOLOv8n.
        force_reload: Force reload even if model is already loaded.
        
    Returns:
        YOLO model instance
    """
    global _yolo_model
    
    if _yolo_model is not None and not force_reload:
        return _yolo_model
    
    try:
        from ultralytics import YOLO
    except ImportError:
        raise RuntimeError(
            "ultralytics not installed. Run: pip install ultralytics"
        )
    
    device = get_device()
    
    if model_path is None:
        # Default to YOLOv8 nano (smallest, fastest)
        # This will download from hub if not cached
        model_path = "yolov8n.pt"
        logger.info("Loading default YOLOv8n model (will download if needed)")
    else:
        logger.info(f"Loading custom model: {model_path}")
    
    _yolo_model = YOLO(model_path)
    _yolo_model.to(device)
    
    logger.info(f"YOLO model loaded on {device}")
    return _yolo_model


class BubbleDetector:
    """
    YOLO-based bubble detector for OMR sheets.
    
    Detects bubbles and classifies them as filled or empty.
    """
    
    # Class names for detection
    CLASS_FILLED = "filled"
    CLASS_EMPTY = "empty"
    CLASS_BUBBLE = "bubble"  # For models that don't distinguish
    
    def __init__(
        self,
        model_path: Optional[str] = None,
        confidence_threshold: float = 0.5,
        iou_threshold: float = 0.4
    ):
        """
        Initialize bubble detector.
        
        Args:
            model_path: Path to trained YOLO model
            confidence_threshold: Minimum confidence for detections
            iou_threshold: IoU threshold for NMS
        """
        self.model_path = model_path
        self.confidence_threshold = confidence_threshold
        self.iou_threshold = iou_threshold
        self.model = None
        self._device = None
    
    def load(self):
        """Load the YOLO model."""
        self.model = load_model(self.model_path)
        self._device = get_device()
        return self
    
    def detect(
        self,
        image: np.ndarray,
        return_annotated: bool = False
    ) -> Dict[str, Any]:
        """
        Detect bubbles in an image.
        
        Args:
            image: BGR image (OpenCV format)
            return_annotated: If True, include annotated image in result
            
        Returns:
            Dictionary with:
                - detections: List of detection dicts
                - filled_count: Number of filled bubbles
                - empty_count: Number of empty bubbles
                - annotated_image: (optional) Image with detection boxes
        """
        if self.model is None:
            self.load()
        
        # Run inference
        results = self.model.predict(
            source=image,
            conf=self.confidence_threshold,
            iou=self.iou_threshold,
            verbose=False
        )
        
        detections = []
        filled_count = 0
        empty_count = 0
        
        if len(results) > 0:
            result = results[0]
            boxes = result.boxes
            
            for i, box in enumerate(boxes):
                # Get box coordinates
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                confidence = float(box.conf[0].cpu().numpy())
                class_id = int(box.cls[0].cpu().numpy())
                class_name = result.names[class_id]
                
                # Calculate center point
                cx = int((x1 + x2) / 2)
                cy = int((y1 + y2) / 2)
                
                detection = {
                    "bbox": [int(x1), int(y1), int(x2), int(y2)],
                    "center": [cx, cy],
                    "confidence": round(confidence, 3),
                    "class_id": class_id,
                    "class_name": class_name,
                    "is_filled": class_name.lower() in ["filled", "marked", "selected"]
                }
                detections.append(detection)
                
                if detection["is_filled"]:
                    filled_count += 1
                else:
                    empty_count += 1
        
        output = {
            "detections": detections,
            "total_count": len(detections),
            "filled_count": filled_count,
            "empty_count": empty_count,
            "device": self._device
        }
        
        if return_annotated and len(results) > 0:
            output["annotated_image"] = results[0].plot()
        
        return output
    
    def detect_and_map_to_grid(
        self,
        image: np.ndarray,
        grid_config: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Detect bubbles and map them to question-answer grid.
        
        Args:
            image: BGR image
            grid_config: Grid configuration with columns, questions, choices
            
        Returns:
            Dictionary with answers mapped to questions
        """
        detection_result = self.detect(image)
        detections = detection_result["detections"]
        
        if not detections:
            logger.warning("No bubbles detected")
            return {
                "answers": {},
                "raw_detections": detection_result
            }
        
        # Extract grid parameters
        columns = grid_config.get("columns", 3)
        questions_per_column = grid_config.get("questions_per_column", 52)
        choices = grid_config.get("choices", 5)
        choice_labels = grid_config.get("choice_labels", ["A", "B", "C", "D", "E"][:choices])
        
        # Get image dimensions
        h, w = image.shape[:2]
        
        # Sort detections into grid cells
        answers = {}
        
        # Calculate column boundaries
        col_width = w // columns
        row_height = h // questions_per_column
        choice_width = col_width // choices
        
        for det in detections:
            if not det.get("is_filled", False):
                continue
            
            cx, cy = det["center"]
            
            # Determine column
            col_idx = min(cx // col_width, columns - 1)
            
            # Determine row (question within column)
            row_idx = min(cy // row_height, questions_per_column - 1)
            
            # Determine choice
            x_in_col = cx - (col_idx * col_width)
            choice_idx = min(x_in_col // choice_width, choices - 1)
            
            # Calculate question number
            q_num = col_idx * questions_per_column + row_idx + 1
            choice_label = choice_labels[choice_idx] if choice_idx < len(choice_labels) else "?"
            
            q_key = f"Q{q_num}"
            if q_key not in answers:
                answers[q_key] = {
                    "answer": choice_label,
                    "confidence": det["confidence"],
                    "position": det["center"]
                }
            else:
                # Multiple selections - keep highest confidence or mark as multi
                existing_conf = answers[q_key].get("confidence", 0)
                if det["confidence"] > existing_conf:
                    answers[q_key] = {
                        "answer": choice_label,
                        "confidence": det["confidence"],
                        "position": det["center"],
                        "multi": True
                    }
        
        return {
            "answers": answers,
            "total_questions": columns * questions_per_column,
            "answered_count": len(answers),
            "raw_detections": detection_result
        }


def create_training_data_structure(base_path: str = "yolo_data") -> Dict[str, Path]:
    """
    Create the directory structure for YOLO training data.
    
    Args:
        base_path: Base directory for training data
        
    Returns:
        Dictionary with created paths
    """
    base = Path(base_path)
    
    paths = {
        "images_train": base / "images" / "train",
        "images_val": base / "images" / "val",
        "labels_train": base / "labels" / "train",
        "labels_val": base / "labels" / "val",
    }
    
    for path in paths.values():
        path.mkdir(parents=True, exist_ok=True)
        logger.info(f"Created directory: {path}")
    
    # Create data.yaml
    data_yaml_content = f"""# OMR Bubble Detection Dataset
path: {base.absolute()}
train: images/train
val: images/val

# Classes
names:
  0: empty
  1: filled
"""
    
    data_yaml_path = base / "data.yaml"
    data_yaml_path.write_text(data_yaml_content)
    paths["data_yaml"] = data_yaml_path
    
    logger.info(f"Created data.yaml: {data_yaml_path}")
    
    return paths


def check_system_info() -> Dict[str, Any]:
    """
    Check system capabilities for YOLO.
    
    Returns:
        Dictionary with system info
    """
    info = {
        "device": get_device(),
        "cuda_available": False,
        "gpu_name": None,
        "ultralytics_version": None
    }
    
    try:
        import torch
        info["cuda_available"] = torch.cuda.is_available()
        if info["cuda_available"]:
            info["gpu_name"] = torch.cuda.get_device_name(0)
            info["cuda_version"] = torch.version.cuda
    except ImportError:
        pass
    
    try:
        import ultralytics
        info["ultralytics_version"] = ultralytics.__version__
    except ImportError:
        pass
    
    return info


# Convenience function
def detect_bubbles(
    image: np.ndarray,
    model_path: Optional[str] = None,
    confidence: float = 0.5
) -> Dict[str, Any]:
    """
    Quick bubble detection function.
    
    Args:
        image: BGR image
        model_path: Optional custom model path
        confidence: Confidence threshold
        
    Returns:
        Detection results
    """
    detector = BubbleDetector(
        model_path=model_path,
        confidence_threshold=confidence
    )
    return detector.detect(image, return_annotated=True)


if __name__ == "__main__":
    # Quick test
    print("YOLO OMR Bubble Detector")
    print("=" * 40)
    
    info = check_system_info()
    print(f"Device: {info['device']}")
    print(f"CUDA Available: {info['cuda_available']}")
    if info['gpu_name']:
        print(f"GPU: {info['gpu_name']}")
    print(f"Ultralytics Version: {info['ultralytics_version']}")
