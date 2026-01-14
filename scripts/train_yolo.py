"""
YOLO Training Script for OMR Bubble Detection.

This script handles:
1. Dataset download from Roboflow/Kaggle
2. Model training with YOLOv8
3. Model export and validation
"""
import os
import sys
import argparse
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Add parent to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))


def download_roboflow_dataset(
    api_key: str = None,
    workspace: str = "omr-lxgah",
    project: str = "omr-sheet-bubble-detection",
    version: int = 1,
    output_dir: str = "yolo_data"
) -> Path:
    """
    Download OMR dataset from Roboflow.
    
    Args:
        api_key: Roboflow API key (uses env var ROBOFLOW_API_KEY if not provided)
        workspace: Roboflow workspace name
        project: Project name
        version: Dataset version
        output_dir: Where to save dataset
        
    Returns:
        Path to downloaded dataset
    """
    try:
        from roboflow import Roboflow
    except ImportError:
        logger.info("Installing roboflow...")
        os.system("pip install roboflow")
        from roboflow import Roboflow
    
    if api_key is None:
        api_key = os.environ.get("ROBOFLOW_API_KEY")
        if not api_key:
            logger.error(
                "Roboflow API key required. Set ROBOFLOW_API_KEY env var or pass --api-key"
            )
            logger.info("Get your free API key at: https://roboflow.com/")
            return None
    
    rf = Roboflow(api_key=api_key)
    project = rf.workspace(workspace).project(project)
    dataset = project.version(version).download("yolov8", location=output_dir)
    
    logger.info(f"Dataset downloaded to: {output_dir}")
    return Path(output_dir)


def create_synthetic_dataset(
    source_images: list,
    output_dir: str = "yolo_data",
    samples_per_image: int = 100
) -> Path:
    """
    Create synthetic training data from existing OMR images.
    
    Extracts individual bubbles and labels them.
    
    Args:
        source_images: List of OMR image paths
        output_dir: Output directory
        samples_per_image: Number of bubble samples per image
        
    Returns:
        Path to created dataset
    """
    import cv2
    import numpy as np
    from omr_local.core.yolo_detector import create_training_data_structure
    
    paths = create_training_data_structure(output_dir)
    
    logger.info(f"Creating synthetic dataset in {output_dir}")
    
    # This is a placeholder - actual implementation would:
    # 1. Load each image
    # 2. Detect circle contours
    # 3. Classify each as filled/empty based on intensity
    # 4. Save cropped bubbles with YOLO format labels
    
    for img_path in source_images:
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # Detect circles (bubbles)
        circles = cv2.HoughCircles(
            gray,
            cv2.HOUGH_GRADIENT,
            dp=1,
            minDist=20,
            param1=50,
            param2=30,
            minRadius=8,
            maxRadius=25
        )
        
        if circles is not None:
            circles = np.uint16(np.around(circles))
            h, w = img.shape[:2]
            
            for i, (x, y, r) in enumerate(circles[0, :samples_per_image]):
                # Create bounding box
                x1, y1 = max(0, x - r), max(0, y - r)
                x2, y2 = min(w, x + r), min(h, y + r)
                
                # Calculate fill level
                roi = gray[y1:y2, x1:x2]
                if roi.size > 0:
                    mean_intensity = np.mean(roi)
                    is_filled = mean_intensity < 128  # Dark = filled
                    class_id = 1 if is_filled else 0
                    
                    # YOLO format: class x_center y_center width height (normalized)
                    x_center = (x1 + x2) / 2 / w
                    y_center = (y1 + y2) / 2 / h
                    box_w = (x2 - x1) / w
                    box_h = (y2 - y1) / h
                    
                    # Note: For proper training, we'd save full images with all annotations
                    # This is simplified for demonstration
    
    logger.info("Synthetic dataset creation complete")
    return Path(output_dir)


def train_model(
    data_yaml: str,
    model: str = "yolov8n.pt",
    epochs: int = 100,
    imgsz: int = 640,
    batch: int = 16,
    device: str = None,
    project: str = "runs/train",
    name: str = "omr_bubble_detector"
) -> Path:
    """
    Train YOLO model for bubble detection.
    
    Args:
        data_yaml: Path to data.yaml file
        model: Base model to fine-tune
        epochs: Training epochs
        imgsz: Image size
        batch: Batch size
        device: Device ('cuda' or 'cpu', auto-detected if None)
        project: Output project directory
        name: Experiment name
        
    Returns:
        Path to best model weights
    """
    from ultralytics import YOLO
    
    # Auto-detect device
    if device is None:
        import torch
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    logger.info(f"Training on device: {device}")
    logger.info(f"Base model: {model}")
    logger.info(f"Dataset: {data_yaml}")
    
    # Load model
    yolo_model = YOLO(model)
    
    # Train
    results = yolo_model.train(
        data=data_yaml,
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=device,
        project=project,
        name=name,
        verbose=True
    )
    
    # Find best weights
    best_weights = Path(project) / name / "weights" / "best.pt"
    
    if best_weights.exists():
        logger.info(f"Training complete! Best model: {best_weights}")
    else:
        logger.warning("Training completed but best.pt not found")
    
    return best_weights


def validate_model(
    model_path: str,
    data_yaml: str,
    device: str = None
) -> dict:
    """
    Validate trained model.
    
    Args:
        model_path: Path to trained model
        data_yaml: Path to data.yaml
        device: Device to use
        
    Returns:
        Validation metrics
    """
    from ultralytics import YOLO
    
    if device is None:
        import torch
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    model = YOLO(model_path)
    metrics = model.val(data=data_yaml, device=device)
    
    results = {
        "mAP50": float(metrics.box.map50),
        "mAP50-95": float(metrics.box.map),
        "precision": float(metrics.box.mp),
        "recall": float(metrics.box.mr)
    }
    
    logger.info(f"Validation Results:")
    logger.info(f"  mAP@50: {results['mAP50']:.4f}")
    logger.info(f"  mAP@50-95: {results['mAP50-95']:.4f}")
    logger.info(f"  Precision: {results['precision']:.4f}")
    logger.info(f"  Recall: {results['recall']:.4f}")
    
    return results


def export_model(
    model_path: str,
    format: str = "onnx"
) -> Path:
    """
    Export model to different format.
    
    Args:
        model_path: Path to trained model
        format: Export format (onnx, torchscript, etc.)
        
    Returns:
        Path to exported model
    """
    from ultralytics import YOLO
    
    model = YOLO(model_path)
    export_path = model.export(format=format)
    
    logger.info(f"Model exported to: {export_path}")
    return Path(export_path)


def main():
    parser = argparse.ArgumentParser(description="Train YOLO for OMR bubble detection")
    
    subparsers = parser.add_subparsers(dest="command")
    
    # Download command
    download_parser = subparsers.add_parser("download", help="Download dataset from Roboflow")
    download_parser.add_argument("--api-key", help="Roboflow API key")
    download_parser.add_argument("--workspace", default="omr-lxgah")
    download_parser.add_argument("--project", default="omr-sheet-bubble-detection")
    download_parser.add_argument("--version", type=int, default=1)
    download_parser.add_argument("--output", default="yolo_data")
    
    # Train command
    train_parser = subparsers.add_parser("train", help="Train model")
    train_parser.add_argument("--data", required=True, help="Path to data.yaml")
    train_parser.add_argument("--model", default="yolov8n.pt", help="Base model")
    train_parser.add_argument("--epochs", type=int, default=100)
    train_parser.add_argument("--batch", type=int, default=16)
    train_parser.add_argument("--imgsz", type=int, default=640)
    train_parser.add_argument("--device", default=None)
    train_parser.add_argument("--name", default="omr_bubble_detector")
    
    # Validate command
    val_parser = subparsers.add_parser("validate", help="Validate model")
    val_parser.add_argument("--model", required=True, help="Path to model")
    val_parser.add_argument("--data", required=True, help="Path to data.yaml")
    
    # System info command
    info_parser = subparsers.add_parser("info", help="Show system info")
    
    args = parser.parse_args()
    
    if args.command == "download":
        download_roboflow_dataset(
            api_key=args.api_key,
            workspace=args.workspace,
            project=args.project,
            version=args.version,
            output_dir=args.output
        )
    
    elif args.command == "train":
        train_model(
            data_yaml=args.data,
            model=args.model,
            epochs=args.epochs,
            batch=args.batch,
            imgsz=args.imgsz,
            device=args.device,
            name=args.name
        )
    
    elif args.command == "validate":
        validate_model(
            model_path=args.model,
            data_yaml=args.data
        )
    
    elif args.command == "info":
        from omr_local.core.yolo_detector import check_system_info
        info = check_system_info()
        print("\nSystem Information:")
        print("=" * 40)
        for k, v in info.items():
            print(f"  {k}: {v}")
    
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
