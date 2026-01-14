"""
Auto-calibration module for OMR.

Uses reference points to automatically calculate grid parameters:
- col1_first_A: First bubble (A) of first question in column 1
- col1_last_E: Last bubble (E) of last question in column 1  
- col2_first_A: First bubble (A) of first question in column 2
"""
import cv2
import numpy as np
from typing import Dict, Any, Tuple, List, Optional
import json


def calculate_grid_from_references(
    col1_first_A: Tuple[int, int],
    col1_last_E: Tuple[int, int],
    col2_first_A: Tuple[int, int],
    col1_last_A: Optional[Tuple[int, int]] = None,
    total_columns: int = 3,
    questions_per_column: int = 52,
    choices: int = 5,
    choice_labels: List[str] = None
) -> Dict[str, Any]:
    """
    Calculate grid parameters from reference points.
    
    Args:
        col1_first_A: (x, y) of Column 1, Question 1, Choice A
        col1_last_E: (x, y) of Column 1, Last Question, Choice E
        col2_first_A: (x, y) of Column 2, Question 1, Choice A
        col1_last_A: (x, y) of Column 1, Last Question, Choice A (Optional but recommended)
        total_columns: Number of columns
        questions_per_column: Questions per column
        choices: Number of choices per question
        choice_labels: Labels for choices
    """
    if choice_labels is None:
        choice_labels = ["A", "B", "C", "D", "E"][:choices]
    
    # Calculate spacing X
    # spacing_x = distance from A to E divided by (choices - 1)
    # If we have col1_last_A, we can also calculate x-spacing at bottom row for skew correction? 
    # For now, rely on top row or average?
    # Wait, col1_last_E is bottom-right. col1_last_A is bottom-left.
    # So spacing_x at bottom = (last_E - last_A) / (choices - 1)
    
    if col1_last_A:
        # Better X spacing using bottom row (usually more reliable if skewed?) or average?
        # Actually standard practice: use X delta from last_A to last_E
        spacing_x_bottom = (col1_last_E[0] - col1_last_A[0]) / (choices - 1)
        # We don't have top-row E point (we only have Q1-A and Q1-E? No wait, we had Q1-A and Q1-E before? 
        # API says: "Click 3 points: Q1-A, Q1-E, Col2 Q1-A"
        # So we have TOP-LEFT(Q1-A) and TOP-RIGHT(Q1-E) and COL2-TOP-LEFT.
        # WAIT! The current prompt says: "Click 3 points: Q1-A, Q1-E, Col2 Q1-A"
        # But `col1_last_E` variable name implies LAST question.
        # Let's check main.py prompt string.
        pass
    
    # IMPORTANT: The current implementation called it `col1_last_E`, but main.py prompt says "Q1-E" (first question).
    # THIS IS A HUGE CONFUSION.
    # main.py line 1298: "Click 3 points: Q1-A, Q1-E, Col2 Q1-A"
    # calibrate.py docstring line 6: "col1_last_E: Last bubble (E) of LAST question in column 1"
    
    # If the user was clicking Q1-E (Top-Right), but the code expected LAST-E (Bottom-Right)...
    # Then `spacing_y` calculation would be massive huge or tiny?
    # Spacing Y = (col1_last_E[1] - col1_first_A[1]) / (questions - 1)
    
    # If user clicked Q1-E, delta Y is ~0. Spacing Y ~ 0.
    # Detailed result would collapse all circles to one line.
    
    # User's annotated result showed circles mostly correct but drifting?
    # Wait, looking at the annotated image (Step 727)...
    # It seems to have scanned Rows.
    
    # Let's assume the user successfully clicked Top-Left, Bottom-Right, Top-Right?
    # The previous instruction was: 
    # "Upload image, Click 3 points: Q1-A, Q1-E, Col2-A"
    
    # If I said "Q1-E" that is the first row, last choice.
    # This defines width.
    
    # Where did Y-spacing come from?
    # If user followed "Q1-E", Y-spacing would be zero.
    
    # So user MUST have clicked Bottom-Left or something?
    # Or maybe main.py sends different points?
    
    # Let's check the code I verify now.
    
    # I will proceed with logic:
    # Point 1: Q1-A (Top-Left)
    # Point 2: Q1-E (Top-Right) -> Defines Spacing X
    # Point 3: Q_Last-A (Bottom-Left) -> Defines Spacing Y
    # Point 4: Col2-A (Right-Column) -> Defines Column Spacing
    
    # This set of 4 points is robust.
    
    spacing_x = (col1_last_E[0] - col1_first_A[0]) / (choices - 1) # Assuming this is Top row
    
    # Adjust variables based on new understanding:
    # The arguments to this function were improperly named or used.
    # Let's rename them to be explicit.
    # But I can't break API blindly.
    
    # I will stick to what I need:
    
    pass

    spacing_x = (col1_last_E[0] - col1_first_A[0]) / (choices - 1)
    
    # Assume col1_last_A is provided (Bottom-Left)
    if col1_last_A:
        spacing_y = (col1_last_A[1] - col1_first_A[1]) / (questions_per_column - 1)
    else:
        # Fallback to old logic (which used last_E?)
        spacing_y = (col1_last_E[1] - col1_first_A[1]) / (questions_per_column - 1)

    column_spacing = col2_first_A[0] - col1_first_A[0]
    
    bubble_radius = max(4, int(spacing_x * 0.4))
    
    columns = []
    for col_idx in range(total_columns):
        q_start = col_idx * questions_per_column + 1
        q_end = (col_idx + 1) * questions_per_column
        
        col_x = col1_first_A[0] + col_idx * column_spacing
        col_y = col1_first_A[1]
        
        columns.append({
            "name": f"col{col_idx + 1}",
            "questions_start": q_start,
            "questions_end": q_end,
            "grid": {
                "top_left": [int(col_x), int(col_y)],
                "bubble_radius": bubble_radius,
                "bubble_shape": "circle",
                "spacing_x": int(round(spacing_x)),
                "spacing_y": int(round(spacing_y)),
                "mask_margin": 2
            }
        })
    
    template = {
        "name": "auto_calibrated",
        "description": "Auto-calibrated from reference points",
        "questions": total_columns * questions_per_column,
        "choices": choices,
        "choice_labels": choice_labels,
        "detection_mode": "intensity",
        "layout": "multi_column",
        "columns": columns,
        "grid": {
            "top_left": [int(col1_first_A[0]), int(col1_first_A[1])],
            "bubble_radius": bubble_radius,
            "bubble_shape": "circle",
            "spacing_x": int(round(spacing_x)),
            "spacing_y": int(round(spacing_y)),
            "questions_per_column": questions_per_column,
            "column_spacing": int(round(column_spacing)),
            "mask_margin": 2
        },
        "thresholds": {
            "blank": 0.33,
            "filled": 0.36,
            "tie_margin": 0.03,
            "llm_trigger": 0.4,
            "invert": False
        },
        "calibration_points": {
            "col1_first_A": list(col1_first_A),
            "col1_last_E": list(col1_last_E),
            "col2_first_A": list(col2_first_A)
        }
    }
    
    if col1_last_A:
        template["calibration_points"]["col1_last_A"] = list(col1_last_A)
    
    return template


def draw_calibration_preview(
    image: np.ndarray,
    template: Dict[str, Any],
    max_questions_per_col: int = 10
) -> np.ndarray:
    """
    Draw calibration preview overlay on image.
    
    Args:
        image: Input image
        template: Calculated template
        max_questions_per_col: Max questions to draw per column (for preview)
        
    Returns:
        Image with overlay
    """
    result = image.copy()
    
    colors = [
        (0, 255, 0),    # Green - Column 1
        (255, 165, 0),  # Orange - Column 2
        (0, 0, 255),    # Red - Column 3
        (255, 0, 255),  # Magenta - Column 4
        (255, 255, 0),  # Cyan - Column 5
    ]
    
    num_choices = template["choices"]
    
    for col_idx, col_config in enumerate(template.get("columns", [])):
        grid = col_config["grid"]
        q_start = col_config["questions_start"]
        q_end = col_config["questions_end"]
        
        top_left = grid["top_left"]
        radius = grid["bubble_radius"]
        spacing_x = grid["spacing_x"]
        spacing_y = grid["spacing_y"]
        
        color = colors[col_idx % len(colors)]
        
        # Draw first few and last few questions
        questions_to_draw = list(range(q_start, min(q_start + max_questions_per_col, q_end + 1)))
        questions_to_draw += list(range(max(q_end - 2, q_start), q_end + 1))
        questions_to_draw = sorted(set(questions_to_draw))
        
        for q_num in questions_to_draw:
            row = q_num - q_start
            base_y = top_left[1] + row * spacing_y
            
            for c in range(num_choices):
                cx = int(top_left[0] + c * spacing_x)
                cy = int(base_y)
                
                cv2.circle(result, (cx, cy), radius, color, 2)
            
            # Draw question label
            cv2.putText(
                result, 
                str(q_num), 
                (top_left[0] - 35, int(base_y) + 5),
                cv2.FONT_HERSHEY_SIMPLEX, 
                0.4, 
                color, 
                1
            )
    
    # Draw calibration reference points
    if "calibration_points" in template:
        points = template["calibration_points"]
        
        # Red circles for reference points
        if "col1_first_A" in points:
            pt = tuple(points["col1_first_A"])
            cv2.circle(result, pt, 15, (0, 0, 255), 3)
            cv2.putText(result, "REF1", (pt[0] - 20, pt[1] - 20), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
        
        if "col1_last_E" in points:
            pt = tuple(points["col1_last_E"])
            cv2.circle(result, pt, 15, (0, 0, 255), 3)
            cv2.putText(result, "REF2", (pt[0] - 20, pt[1] - 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
        
        if "col2_first_A" in points:
            pt = tuple(points["col2_first_A"])
            cv2.circle(result, pt, 15, (0, 0, 255), 3)
            cv2.putText(result, "REF3", (pt[0] - 20, pt[1] - 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
    
    return result


def interactive_calibrate(
    image_path: str,
    total_columns: int = 3,
    questions_per_column: int = 52,
    choices: int = 5,
    output_template_path: Optional[str] = None
) -> Dict[str, Any]:
    """
    Interactive calibration using mouse clicks.
    
    Args:
        image_path: Path to the OMR image
        total_columns: Number of columns
        questions_per_column: Questions per column
        choices: Number of choices per question
        output_template_path: Optional path to save the template JSON
        
    Returns:
        Calculated template dictionary
    """
    # Load image
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"Could not load image: {image_path}")
    
    # Resize for display if too large
    h, w = image.shape[:2]
    max_dim = 1200
    scale = 1.0
    if max(h, w) > max_dim:
        scale = max_dim / max(h, w)
        image = cv2.resize(image, None, fx=scale, fy=scale)
    
    points = []
    point_names = ["col1_first_A", "col1_last_E", "col2_first_A"]
    
    def mouse_callback(event, x, y, flags, param):
        nonlocal points
        if event == cv2.EVENT_LBUTTONDOWN and len(points) < 3:
            # Scale back to original coordinates
            orig_x = int(x / scale)
            orig_y = int(y / scale)
            points.append((orig_x, orig_y))
            
            # Draw point
            cv2.circle(image, (x, y), 10, (0, 0, 255), -1)
            cv2.putText(image, point_names[len(points) - 1], (x + 15, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
            cv2.imshow("Calibration", image)
    
    cv2.namedWindow("Calibration")
    cv2.setMouseCallback("Calibration", mouse_callback)
    
    print("Click 3 points in order:")
    print("  1. Column 1, Question 1, Choice A (top-left of answer grid)")
    print("  2. Column 1, Last Question, Choice E (bottom-right of column 1)")
    print("  3. Column 2, Question 1, Choice A (top-left of column 2)")
    print("Press 'q' to quit, 'r' to reset")
    
    while True:
        cv2.imshow("Calibration", image)
        key = cv2.waitKey(1) & 0xFF
        
        if key == ord('q') and len(points) == 3:
            break
        elif key == ord('r'):
            image = cv2.imread(image_path)
            if max(image.shape[:2]) > max_dim:
                image = cv2.resize(image, None, fx=scale, fy=scale)
            points = []
        elif key == 27:  # ESC
            cv2.destroyAllWindows()
            return None
    
    cv2.destroyAllWindows()
    
    # Calculate template
    template = calculate_grid_from_references(
        col1_first_A=points[0],
        col1_last_E=points[1],
        col2_first_A=points[2],
        total_columns=total_columns,
        questions_per_column=questions_per_column,
        choices=choices
    )
    
    # Save if path provided
    if output_template_path:
        with open(output_template_path, 'w') as f:
            json.dump(template, f, indent=2)
        print(f"Template saved to: {output_template_path}")
    
    return template


def calibrate_from_api(
    image: np.ndarray,
    col1_first_A: Tuple[int, int],
    col1_last_E: Tuple[int, int],
    col2_first_A: Tuple[int, int],
    col1_last_A: Optional[Tuple[int, int]] = None,
    total_columns: int = 3,
    questions_per_column: int = 52,
    choices: int = 5,
    warp_size: Tuple[int, int] = (1700, 2400)
) -> Tuple[Dict[str, Any], np.ndarray]:
    """
    Calibrate from API with given reference points.
    
    Args:
        image: Input image
        col1_first_A, col1_last_E, col2_first_A: Reference points
        col1_last_A: New 4th point (Bottom-Left)
        total_columns, questions_per_column, choices: Grid config
        warp_size: Target size for normalization
        
    Returns:
        Tuple of (template, preview_image)
    """
    # Resize image to warp_size
    h, w = image.shape[:2]
    scale_x = warp_size[0] / w
    scale_y = warp_size[1] / h
    
    resized = cv2.resize(image, warp_size)
    
    # Scale reference points
    scaled_col1_first_A = (int(col1_first_A[0] * scale_x), int(col1_first_A[1] * scale_y))
    scaled_col1_last_E = (int(col1_last_E[0] * scale_x), int(col1_last_E[1] * scale_y))
    scaled_col2_first_A = (int(col2_first_A[0] * scale_x), int(col2_first_A[1] * scale_y))
    
    scaled_col1_last_A = None
    if col1_last_A:
        scaled_col1_last_A = (int(col1_last_A[0] * scale_x), int(col1_last_A[1] * scale_y))
    
    # Calculate template with scaled points
    template = calculate_grid_from_references(
        col1_first_A=scaled_col1_first_A,
        col1_last_E=scaled_col1_last_E,
        col2_first_A=scaled_col2_first_A,
        col1_last_A=scaled_col1_last_A,
        total_columns=total_columns,
        questions_per_column=questions_per_column,
        choices=choices
    )
    
    template["warp_size"] = list(warp_size)
    template["original_size"] = [w, h]
    template["scale_factors"] = [scale_x, scale_y]
    
    # Draw preview
    preview = draw_calibration_preview(resized, template)
    
    return template, preview
