"""
OMR Local - Annotation Module
Creates annotated overlay images with detected answers.
"""

import cv2
import numpy as np
from pathlib import Path
from typing import Dict, Any, Tuple
import json
import logging

logger = logging.getLogger(__name__)

# Color definitions (BGR format)
COLORS = {
    "confident": (0, 200, 0),      # Green
    "ambiguous": (0, 0, 255),      # Red
    "tie": (0, 100, 255),          # Orange-Red
    "blank": (0, 200, 255),        # Yellow
    "grid": (200, 200, 200),       # Light gray
}


def load_template(template_path: str) -> Dict[str, Any]:
    """Load template configuration from JSON file."""
    with open(template_path, 'r', encoding='utf-8') as f:
        return json.load(f)


def draw_bubble_overlay(
    image: np.ndarray,
    cx: int,
    cy: int,
    radius: int,
    color: Tuple[int, int, int],
    thickness: int = 2,
    filled: bool = False
) -> np.ndarray:
    """
    Draw a bubble overlay (circle or filled circle).
    
    Args:
        image: Image to draw on
        cx, cy: Center coordinates
        radius: Circle radius
        color: BGR color tuple
        thickness: Line thickness
        filled: If True, fill the circle
        
    Returns:
        Image with overlay
    """
    if filled:
        # Draw semi-transparent filled circle
        overlay = image.copy()
        cv2.circle(overlay, (cx, cy), radius, color, -1)
        cv2.addWeighted(overlay, 0.4, image, 0.6, 0, image)
        cv2.circle(image, (cx, cy), radius, color, thickness)
    else:
        cv2.circle(image, (cx, cy), radius, color, thickness)
    
    return image


def create_annotated_image(
    warped_image_path: str,
    result: Dict[str, Any],
    template_path: str,
    output_path: str
) -> str:
    """
    Create an annotated image showing detected answers.
    
    Args:
        warped_image_path: Path to warped image
        result: Scan result dictionary with answers
        template_path: Path to template JSON
        output_path: Path to save annotated image
        
    Returns:
        Path to the annotated image
    """
    # Load warped image
    image = cv2.imread(warped_image_path)
    if image is None:
        raise ValueError(f"Could not load image: {warped_image_path}")
    
    # Load template
    template = load_template(template_path)
    grid = template["grid"]
    
    top_left = grid["top_left"]
    radius = grid["bubble_radius"]
    spacing_x = grid["spacing_x"]
    spacing_y = grid["spacing_y"]
    questions_per_col = grid.get("questions_per_column", 25)
    col_spacing = grid.get("column_spacing", 400)
    
    num_questions = template["questions"]
    num_choices = template["choices"]
    choice_labels = template.get("choice_labels", ["A", "B", "C", "D", "E"][:num_choices])
    
    answers = result.get("answers", {})
    
    # Draw grid and annotations
    for q in range(num_questions):
        q_num = q + 1  # 1-indexed
        
        # Determine column and row
        col = q // questions_per_col
        row = q % questions_per_col
        
        base_x = top_left[0] + col * col_spacing
        base_y = top_left[1] + row * spacing_y
        
        # Get answer for this question
        q_result = answers.get(str(q_num), answers.get(q_num, {}))
        answer = q_result.get("answer", "BLANK")
        status = q_result.get("status", "blank")
        
        # YOLO-only visualization - no geometric circles
        pass
        
        # Add question number label
        label_x = base_x - 40
        label_y = base_y + 5
        cv2.putText(
            image, str(q_num),
            (label_x, label_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (100, 100, 100),
            1
        )
    
    # Draw YOLO detections if available (User Request: Show raw YOLO results)
    yolo_dets = result.get("yolo_detections", [])
    if yolo_dets:
        for det in yolo_dets:
            # box format: [x, y, w, h]
            box = det.get("box", [])
            if len(box) == 4:
                x, y, w, h = box
                conf = det.get("confidence", 0.0)
                cls_name = det.get("class", "marked")
                
                # Draw Blue Box (BGR: 255, 0, 0)
                cv2.rectangle(image, (x, y), (x+w, y+h), (255, 0, 0), 2)
                
                # Draw Label background
                label = f"{conf:.2f}"
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)
                cv2.rectangle(image, (x, y - 15), (x + tw, y), (255, 0, 0), -1)
                
                # Draw Label text (White)
                cv2.putText(image, label, (x, y - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
    # Add legend
    legend_y = 50
    for status, color in [("Confident", COLORS["confident"]), 
                          ("Ambiguous", COLORS["ambiguous"]),
                          ("Blank", COLORS["blank"])]:
        cv2.circle(image, (50, legend_y), 10, color, -1)
        cv2.putText(image, status, (70, legend_y + 5), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        legend_y += 30
    
    # Save annotated image
    cv2.imwrite(output_path, image)
    logger.info(f"Saved annotated image to: {output_path}")
    
    return output_path


def annotate_result(result: Dict[str, Any], template_path: str = None) -> str:
    """
    Convenience function to annotate a scan result.
    
    Args:
        result: Scan result dictionary
        template_path: Path to template (uses default if None)
        
    Returns:
        Path to annotated image
    """
    output_dir = Path(result.get("output_dir", "."))
    warped_path = output_dir / "warped.png"
    output_path = output_dir / "annotated.png"
    
    print(f"DEBUG: Annotating {warped_path} -> {output_path}")
    try:
        logging.getLogger(__name__).info(f"Annotating {warped_path} -> {output_path}")
    except:
        pass
    
    if template_path is None:
        module_dir = Path(__file__).parent.parent
        template_path = str(module_dir / "config" / "template_default.json")
    
    return create_annotated_image(
        str(warped_path),
        result,
        template_path,
        str(output_path)
    )
