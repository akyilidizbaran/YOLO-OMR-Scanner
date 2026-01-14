"""
Convert COCO format annotations to YOLO format.
"""
import json
import os
from pathlib import Path
from collections import defaultdict

def coco_to_yolo(coco_json_path: str, output_dir: str, images_dir: str):
    """
    Convert COCO format annotations to YOLO format.
    
    Args:
        coco_json_path: Path to COCO JSON file
        output_dir: Directory to save YOLO .txt files
        images_dir: Directory containing images
    """
    print(f"Loading COCO annotations from: {coco_json_path}")
    
    with open(coco_json_path, 'r') as f:
        coco_data = json.load(f)
    
    # Create output directory
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Create category mapping (COCO category_id -> YOLO class_id)
    categories = {cat['id']: i for i, cat in enumerate(coco_data['categories'])}
    category_names = {cat['id']: cat['name'] for cat in coco_data['categories']}
    
    print(f"Found {len(categories)} categories:")
    for cat_id, cat_name in category_names.items():
        print(f"  {cat_id}: {cat_name} -> YOLO class {categories[cat_id]}")
    
    # Create image_id -> image_info mapping
    images = {img['id']: img for img in coco_data['images']}
    
    # Group annotations by image
    annotations_by_image = defaultdict(list)
    for ann in coco_data['annotations']:
        annotations_by_image[ann['image_id']].append(ann)
    
    print(f"Found {len(images)} images with {len(coco_data['annotations'])} annotations")
    
    # Convert each image's annotations
    converted = 0
    for image_id, image_info in images.items():
        img_width = image_info['width']
        img_height = image_info['height']
        file_name = image_info['file_name']
        
        # Create corresponding label file
        label_name = Path(file_name).stem + '.txt'
        label_path = output_path / label_name
        
        # Get annotations for this image
        anns = annotations_by_image.get(image_id, [])
        
        lines = []
        for ann in anns:
            cat_id = ann['category_id']
            if cat_id not in categories:
                continue
            
            yolo_class = categories[cat_id]
            
            # COCO bbox: [x, y, width, height] (top-left corner)
            bbox = ann['bbox']
            x, y, w, h = bbox
            
            # Convert to YOLO format: x_center, y_center, width, height (normalized)
            x_center = (x + w / 2) / img_width
            y_center = (y + h / 2) / img_height
            w_norm = w / img_width
            h_norm = h / img_height
            
            # Clamp values to [0, 1]
            x_center = max(0, min(1, x_center))
            y_center = max(0, min(1, y_center))
            w_norm = max(0, min(1, w_norm))
            h_norm = max(0, min(1, h_norm))
            
            lines.append(f"{yolo_class} {x_center:.6f} {y_center:.6f} {w_norm:.6f} {h_norm:.6f}")
        
        # Write label file
        with open(label_path, 'w') as f:
            f.write('\n'.join(lines))
        
        converted += 1
        if converted % 500 == 0:
            print(f"  Converted {converted}/{len(images)} images...")
    
    print(f"Conversion complete! {converted} label files created in {output_path}")
    
    return categories, category_names


def main():
    base_dir = Path("C:/OMR_Test/omr_local/yolo_data/archive/COCO_Dataset")
    
    # Convert train annotations
    print("\n=== Converting TRAIN annotations ===")
    train_cats, train_names = coco_to_yolo(
        coco_json_path=str(base_dir / "train.json"),
        output_dir=str(base_dir / "labels" / "train"),
        images_dir=str(base_dir / "train")
    )
    
    # Convert validation annotations
    print("\n=== Converting VALID annotations ===")
    coco_to_yolo(
        coco_json_path=str(base_dir / "valid.json"),
        output_dir=str(base_dir / "labels" / "valid"),
        images_dir=str(base_dir / "valid")
    )
    
    # Create data.yaml for YOLO
    data_yaml_path = base_dir / "data.yaml"
    
    yaml_content = f"""# OMR Bubble Detection Dataset (Converted from COCO)
path: {base_dir.as_posix()}
train: train
val: valid

# Classes
names:
"""
    for cat_id, cat_name in train_names.items():
        yaml_content += f"  {train_cats[cat_id]}: {cat_name}\n"
    
    with open(data_yaml_path, 'w') as f:
        f.write(yaml_content)
    
    print(f"\n=== Created data.yaml at {data_yaml_path} ===")
    print(yaml_content)


if __name__ == "__main__":
    main()
