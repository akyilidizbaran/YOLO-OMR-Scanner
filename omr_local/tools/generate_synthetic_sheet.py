"""
OMR Local - Synthetic Sheet Generator
Creates test bubble sheets with known marks for testing.
"""

import cv2
import numpy as np
from pathlib import Path
from typing import List, Dict, Optional, Tuple
import json
import random
import logging

logger = logging.getLogger(__name__)


def load_template(template_path: str) -> Dict:
    """Load template configuration from JSON file."""
    with open(template_path, 'r', encoding='utf-8') as f:
        return json.load(f)


def draw_corner_markers(
    image: np.ndarray,
    marker_size: int = 30,
    margin: int = 20
) -> np.ndarray:
    """
    Draw corner alignment markers on the image.
    
    Args:
        image: Image to draw on
        marker_size: Size of corner squares
        margin: Margin from edge
        
    Returns:
        Image with markers
    """
    h, w = image.shape[:2]
    
    # Corner positions
    corners = [
        (margin, margin),  # Top-left
        (w - margin - marker_size, margin),  # Top-right
        (w - margin - marker_size, h - margin - marker_size),  # Bottom-right
        (margin, h - margin - marker_size),  # Bottom-left
    ]
    
    for x, y in corners:
        cv2.rectangle(
            image,
            (x, y),
            (x + marker_size, y + marker_size),
            (0, 0, 0),
            -1  # Filled
        )
    
    return image


def draw_bubble_grid(
    image: np.ndarray,
    template: Dict,
    answers: Optional[Dict[int, str]] = None,
    fill_intensity: float = 0.85
) -> np.ndarray:
    """
    Draw the bubble grid on the image.
    
    Args:
        image: Image to draw on
        template: Template configuration
        answers: Dictionary mapping question number to answer letter
        fill_intensity: How "filled" marked bubbles should appear (0-1)
        
    Returns:
        Image with bubble grid
    """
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
    
    if answers is None:
        answers = {}
    
    for q in range(num_questions):
        q_num = q + 1  # 1-indexed
        
        # Determine column and row
        col = q // questions_per_col
        row = q % questions_per_col
        
        base_x = top_left[0] + col * col_spacing
        base_y = top_left[1] + row * spacing_y
        
        # Draw question number
        cv2.putText(
            image, str(q_num),
            (base_x - 35, base_y + 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4, (0, 0, 0), 1
        )
        
        # Draw each bubble
        for c, label in enumerate(choice_labels):
            cx = base_x + c * spacing_x
            cy = base_y
            
            # Draw bubble outline
            cv2.circle(image, (cx, cy), radius, (0, 0, 0), 1)
            
            # Draw choice label
            label_offset = (-4, 4)
            cv2.putText(
                image, label,
                (cx + label_offset[0], cy + label_offset[1]),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.3, (150, 150, 150), 1
            )
            
            # Fill if this is the answer
            if answers.get(q_num) == label:
                # Fill with dark gray (simulating pencil mark)
                fill_color = int(255 * (1 - fill_intensity))
                cv2.circle(image, (cx, cy), radius - 2, (fill_color, fill_color, fill_color), -1)
    
    return image


def generate_synthetic_sheet(
    template_path: str,
    output_path: str,
    answers: Optional[Dict[int, str]] = None,
    random_answers: bool = False,
    blank_ratio: float = 0.0,
    ambiguous_ratio: float = 0.0,
    seed: Optional[int] = None
) -> Tuple[str, Dict[int, str]]:
    """
    Generate a synthetic OMR bubble sheet.
    
    Args:
        template_path: Path to template JSON
        output_path: Path to save generated image
        answers: Predefined answers (overrides random)
        random_answers: If True, generate random answers
        blank_ratio: Ratio of questions to leave blank (0-1)
        ambiguous_ratio: Ratio of questions to mark ambiguously (0-1)
        seed: Random seed for reproducibility
        
    Returns:
        Tuple of (output_path, answers_dict)
    """
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)
    
    # Load template
    template = load_template(template_path)
    warp_size = template.get("warp_size", [1700, 2200])
    
    # Create white canvas
    image = np.ones((warp_size[1], warp_size[0], 3), dtype=np.uint8) * 255
    
    # Draw corner markers
    image = draw_corner_markers(image)
    
    # Generate answers if not provided
    if answers is None:
        answers = {}
        if random_answers:
            choice_labels = template.get("choice_labels", ["A", "B", "C", "D", "E"])
            for q in range(1, template["questions"] + 1):
                r = random.random()
                if r < blank_ratio:
                    # Leave blank
                    pass
                elif r < blank_ratio + ambiguous_ratio:
                    # Mark ambiguous (we'll handle this specially)
                    answers[q] = "AMBIGUOUS"
                else:
                    answers[q] = random.choice(choice_labels)
    
    # Handle ambiguous marks separately
    ambiguous_questions = {q for q, a in answers.items() if a == "AMBIGUOUS"}
    clean_answers = {q: a for q, a in answers.items() if a != "AMBIGUOUS"}
    
    # Draw bubble grid with answers
    image = draw_bubble_grid(image, template, clean_answers)
    
    # Add ambiguous marks (fill two bubbles partially)
    if ambiguous_questions:
        grid = template["grid"]
        top_left = grid["top_left"]
        radius = grid["bubble_radius"]
        spacing_x = grid["spacing_x"]
        spacing_y = grid["spacing_y"]
        questions_per_col = grid.get("questions_per_column", 25)
        col_spacing = grid.get("column_spacing", 400)
        choice_labels = template.get("choice_labels", ["A", "B", "C", "D", "E"])
        
        for q in ambiguous_questions:
            q_idx = q - 1
            col = q_idx // questions_per_col
            row = q_idx % questions_per_col
            
            base_x = top_left[0] + col * col_spacing
            base_y = top_left[1] + row * spacing_y
            
            # Pick two random bubbles to partially fill
            choices = random.sample(range(len(choice_labels)), 2)
            for c in choices:
                cx = base_x + c * spacing_x
                cy = base_y
                # Light fill (ambiguous)
                cv2.circle(image, (cx, cy), radius - 2, (180, 180, 180), -1)
    
    # Add some header text
    cv2.putText(
        image, "OMR LOCAL - TEST SHEET",
        (warp_size[0] // 2 - 150, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8, (0, 0, 0), 2
    )
    
    # Save image
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(output_path, image)
    
    logger.info(f"Generated synthetic sheet: {output_path}")
    logger.info(f"Answers: {len(clean_answers)} filled, {len(ambiguous_questions)} ambiguous")
    
    return output_path, answers


def generate_test_set(
    template_path: str,
    output_dir: str,
    count: int = 5,
    seed: int = 42
) -> List[Tuple[str, Dict[int, str]]]:
    """
    Generate a set of test sheets with varying characteristics.
    
    Args:
        template_path: Path to template JSON
        output_dir: Directory to save sheets
        count: Number of sheets to generate
        seed: Random seed
        
    Returns:
        List of (path, answers) tuples
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    results = []
    
    for i in range(count):
        output_path = output_dir / f"test_sheet_{i+1:02d}.png"
        
        # Vary characteristics
        blank_ratio = 0.1 * i  # Increase blank ratio
        ambiguous_ratio = 0.05 * (i % 2)  # Some with ambiguous
        
        path, answers = generate_synthetic_sheet(
            template_path,
            str(output_path),
            random_answers=True,
            blank_ratio=min(blank_ratio, 0.3),
            ambiguous_ratio=ambiguous_ratio,
            seed=seed + i
        )
        
        results.append((path, answers))
    
    return results


if __name__ == "__main__":
    # Quick test
    import sys
    
    logging.basicConfig(level=logging.INFO)
    
    module_dir = Path(__file__).parent.parent
    template_path = module_dir / "config" / "template_default.json"
    output_path = module_dir / "runs" / "synthetic_test" / "test_sheet.png"
    
    # Generate a test sheet
    path, answers = generate_synthetic_sheet(
        str(template_path),
        str(output_path),
        random_answers=True,
        seed=42
    )
    
    print(f"Generated: {path}")
    print(f"Sample answers: {dict(list(answers.items())[:5])}")
