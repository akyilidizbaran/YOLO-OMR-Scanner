"""
Download OMR Dataset from Roboflow.

This script downloads a pre-labeled OMR bubble detection dataset
from Roboflow Universe for training YOLO.

Available datasets:
1. OMR Sheet Bubble Detection (72 images, filled/empty classes)
2. OMR-question-detection (questions and ID regions)
3. bubble_detection (general bubble detection)

Usage:
    python download_dataset.py --source roboflow --output yolo_data
    python download_dataset.py --source kaggle --output yolo_data
"""
import os
import sys
import argparse
import shutil
import urllib.request
import zipfile
from pathlib import Path

def download_roboflow_public(output_dir: str = "yolo_data") -> bool:
    """
    Download public OMR dataset from Roboflow (no API key needed for public datasets).
    
    Note: For best results, get a free Roboflow API key and use the full download.
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    print("=" * 60)
    print("OMR Bubble Detection Dataset Download")
    print("=" * 60)
    
    # Option 1: Direct download links for common datasets
    datasets = {
        "roboflow_omr": {
            "name": "OMR Sheet Bubble Detection",
            "url": None,  # Requires API key
            "api_key_required": True,
            "workspace": "omr-lxgah",
            "project": "omr-sheet-bubble-detection",
            "version": 1
        },
        "roboflow_bubble": {
            "name": "Bubble Detection Dataset", 
            "url": None,
            "api_key_required": True,
            "workspace": "omr-oedwa",
            "project": "bubble_detection",
            "version": 1
        }
    }
    
    print("\nAvailable datasets (require Roboflow API key):")
    for key, info in datasets.items():
        print(f"  - {info['name']}")
        print(f"    Workspace: {info['workspace']}/{info['project']}")
    
    print("\n" + "=" * 60)
    print("To download, you need a FREE Roboflow account:")
    print("1. Go to: https://app.roboflow.com/")
    print("2. Sign up (free)")
    print("3. Go to Settings > API Key")
    print("4. Copy your API key")
    print("=" * 60)
    
    api_key = os.environ.get("ROBOFLOW_API_KEY") or input("\nEnter Roboflow API Key (or press Enter to skip): ").strip()
    
    if not api_key:
        print("\nNo API key provided. Creating sample dataset structure instead...")
        create_sample_structure(output_path)
        return False
    
    try:
        from roboflow import Roboflow
    except ImportError:
        print("Installing roboflow package...")
        os.system(f"{sys.executable} -m pip install roboflow")
        from roboflow import Roboflow
    
    print(f"\nConnecting to Roboflow...")
    rf = Roboflow(api_key=api_key)
    
    # Download first available dataset
    for key, info in datasets.items():
        try:
            print(f"\nDownloading: {info['name']}...")
            project = rf.workspace(info['workspace']).project(info['project'])
            dataset = project.version(info['version']).download("yolov8", location=str(output_path))
            print(f"✓ Downloaded successfully to: {output_path}")
            return True
        except Exception as e:
            print(f"  Could not download {info['name']}: {e}")
            continue
    
    print("\nCould not download any datasets. Please check your API key.")
    create_sample_structure(output_path)
    return False


def create_sample_structure(output_path: Path):
    """Create sample dataset structure for manual data addition."""
    
    dirs = [
        "images/train",
        "images/val", 
        "labels/train",
        "labels/val"
    ]
    
    for d in dirs:
        (output_path / d).mkdir(parents=True, exist_ok=True)
    
    # Create data.yaml
    data_yaml = output_path / "data.yaml"
    data_yaml.write_text(f"""# OMR Bubble Detection Dataset
# Add your training images to images/train and images/val
# Add corresponding YOLO format labels to labels/train and labels/val

path: {output_path.absolute()}
train: images/train
val: images/val

# Classes
names:
  0: empty
  1: filled

# YOLO Label Format (per line in .txt file):
# class_id x_center y_center width height
# All values are normalized (0-1)
# Example: 1 0.5 0.5 0.1 0.1  (filled bubble at center, 10% of image size)
""")
    
    # Create README
    readme = output_path / "README.md"
    readme.write_text("""# OMR Training Data

## Structure
```
yolo_data/
├── images/
│   ├── train/    <- Put training images here
│   └── val/      <- Put validation images here (10-20% of total)
├── labels/
│   ├── train/    <- Put .txt label files here (same name as images)
│   └── val/      <- Put .txt label files here
└── data.yaml     <- Dataset configuration
```

## YOLO Label Format
Each image needs a corresponding .txt file with the same name.
Each line represents one object:
```
class_id x_center y_center width height
```
- class_id: 0 = empty, 1 = filled
- All coordinates normalized (0-1)

## Example
For image `form_001.jpg`, create `form_001.txt`:
```
1 0.234 0.156 0.025 0.015
0 0.267 0.156 0.025 0.015
1 0.300 0.156 0.025 0.015
```

## Annotation Tools
- LabelImg: https://github.com/tzutalin/labelImg
- CVAT: https://cvat.org/
- Roboflow: https://roboflow.com/ (easiest, with augmentation)
""")
    
    print(f"\n✓ Created dataset structure at: {output_path}")
    print(f"  - Add your images to: {output_path}/images/train/")
    print(f"  - Add label files to: {output_path}/labels/train/")
    print(f"  - See README.md for label format")


def download_from_kaggle(dataset: str, output_dir: str) -> bool:
    """
    Download dataset from Kaggle.
    
    Requires: kaggle.json in ~/.kaggle/
    """
    try:
        import kaggle
        kaggle.api.authenticate()
        kaggle.api.dataset_download_files(dataset, path=output_dir, unzip=True)
        print(f"✓ Downloaded from Kaggle to: {output_dir}")
        return True
    except Exception as e:
        print(f"Kaggle download failed: {e}")
        print("Make sure you have kaggle.json in ~/.kaggle/")
        return False


def main():
    parser = argparse.ArgumentParser(description="Download OMR Training Dataset")
    parser.add_argument("--source", choices=["roboflow", "kaggle", "sample"], 
                       default="roboflow", help="Data source")
    parser.add_argument("--output", default="omr_local/yolo_data", help="Output directory")
    parser.add_argument("--kaggle-dataset", default="devupadhyay/yolo-omr-dataset",
                       help="Kaggle dataset slug")
    
    args = parser.parse_args()
    
    if args.source == "roboflow":
        download_roboflow_public(args.output)
    elif args.source == "kaggle":
        download_from_kaggle(args.kaggle_dataset, args.output)
    elif args.source == "sample":
        create_sample_structure(Path(args.output))


if __name__ == "__main__":
    main()
