"""
OMR Local - Main OMR Processing Module
Handles bubble detection and answer extraction.
"""

import cv2
import numpy as np
import json
import os
import uuid
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple
import logging

from .alignment import align_sheet

logger = logging.getLogger(__name__)


def load_template(template_path: str) -> Dict[str, Any]:
    """Load template configuration from JSON file."""
    with open(template_path, 'r', encoding='utf-8') as f:
        return json.load(f)


def preprocess_image(image: np.ndarray, invert: bool = False) -> np.ndarray:
    """
    Preprocess image for bubble detection.
    
    Args:
        image: Input image (BGR)
        invert: If True, invert the threshold result
        
    Returns:
        Preprocessed binary image
    """
    # Convert to grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # Apply Gaussian blur to reduce noise
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    
    # Apply adaptive threshold
    thresh = cv2.adaptiveThreshold(
        blurred, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        11, 2
    )
    
    if invert:
        thresh = cv2.bitwise_not(thresh)
    
    return thresh


def get_bubble_roi(
    image: np.ndarray,
    center_x: int,
    center_y: int,
    radius: int,
    shape: str = "circle",
    margin: int = 2
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Extract bubble region of interest with mask.
    
    Args:
        image: Preprocessed binary image
        center_x, center_y: Bubble center coordinates
        radius: Bubble radius
        shape: "circle" or "rect"
        margin: Extra margin around bubble
        
    Returns:
        Tuple of (roi, mask)
    """
    r = radius + margin
    
    # Extract ROI bounds
    y1 = max(0, center_y - r)
    y2 = min(image.shape[0], center_y + r)
    x1 = max(0, center_x - r)
    x2 = min(image.shape[1], center_x + r)
    
    roi = image[y1:y2, x1:x2]
    
    # Create mask
    mask = np.zeros(roi.shape, dtype=np.uint8)
    roi_center = (roi.shape[1] // 2, roi.shape[0] // 2)
    
    if shape == "circle":
        cv2.circle(mask, roi_center, radius, 255, -1)
    else:  # rect
        cv2.rectangle(
            mask,
            (roi_center[0] - radius, roi_center[1] - radius),
            (roi_center[0] + radius, roi_center[1] + radius),
            255, -1
        )
    
    return roi, mask


def compute_fill_ratio(roi: np.ndarray, mask: np.ndarray) -> float:
    """
    Compute the fill ratio of a bubble.
    
    Args:
        roi: Region of interest (binary)
        mask: Mask for the bubble area
        
    Returns:
        Fill ratio (0.0 to 1.0)
    """
    if roi.shape != mask.shape:
        return 0.0
    
    # Apply mask
    masked = cv2.bitwise_and(roi, mask)
    
    # Count filled pixels
    filled_pixels = cv2.countNonZero(masked)
    total_pixels = cv2.countNonZero(mask)
    
    if total_pixels == 0:
        return 0.0
    
    return filled_pixels / total_pixels


def compute_intensity_score(
    gray_image: np.ndarray,
    center_x: int,
    center_y: int,
    radius: int = 5
) -> float:
    """
    Compute intensity-based fill score by measuring center darkness.
    
    This method works better for forms where adaptive thresholding
    causes issues (e.g., forms with bubble outlines).
    
    Args:
        gray_image: Grayscale image
        center_x, center_y: Bubble center coordinates  
        radius: Radius of center sampling area
        
    Returns:
        Fill score (0.0 to 1.0), higher = more filled
    """
    h, w = gray_image.shape[:2]
    
    # Clamp coordinates
    x1 = max(0, center_x - radius)
    y1 = max(0, center_y - radius)
    x2 = min(w, center_x + radius + 1)
    y2 = min(h, center_y + radius + 1)
    
    center = gray_image[y1:y2, x1:x2]
    
    if center.size == 0:
        return 0.0
    
    # Average intensity (0-255, where 0=black, 255=white)
    avg_intensity = np.mean(center)
    
    # Invert and normalize: darker center = higher fill score
    fill_score = (255 - avg_intensity) / 255.0
    
    return fill_score


def read_bubbles(
    image: np.ndarray,
    template: Dict[str, Any],
    yolo_detector: Optional[Any] = None
) -> Dict[int, Dict[str, float]]:
    """
    Read all bubbles and compute fill ratios.
    
    Args:
        image: Warped and preprocessed image
        template: Template configuration
        
    Returns:
        Dictionary mapping question number to {choice: fill_ratio}
    """
    thresholds = template["thresholds"]
    num_choices = template["choices"]
    choice_labels = template.get("choice_labels", ["A", "B", "C", "D", "E"][:num_choices])
    
    # Detection mode: "adaptive" (default) or "intensity"
    detection_mode = template.get("detection_mode", "adaptive")
    
    # Prepare images based on detection mode
    if detection_mode == "intensity":
        # For intensity-based detection, convert to grayscale
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        binary = None  # Not needed for intensity mode
    else:
        # Adaptive threshold-based detection
        binary = preprocess_image(image, thresholds.get("invert", False))
        # Also prepare gray for YOLO hybrid fallback
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        
    # YOLO Pre-detection
    yolo_detections = []
    if yolo_detector:
        try:
            y_result = yolo_detector.detect(image)
            yolo_detections = y_result.get("detections", [])
            logger.info(f"YOLO detected {len(yolo_detections)} bubbles on warped image")
        except Exception as e:
            logger.error(f"YOLO detection failed inside read_bubbles: {e}")
    
    results = {}
    
    # Check for multi-column layout
    if "columns" in template:
        # Multi-column layout (like Turkish 156-question form)
        for col_config in template["columns"]:
            grid = col_config["grid"]
            q_start = col_config["questions_start"]
            q_end = col_config["questions_end"]
            
            top_left = grid["top_left"]
            radius = grid["bubble_radius"]
            shape = grid.get("bubble_shape", "circle")
            margin = grid.get("mask_margin", 2)
            spacing_x = grid["spacing_x"]
            spacing_y = grid["spacing_y"]
            
            for q_num in range(q_start, q_end + 1):
                row = q_num - q_start  # 0-indexed row within column
                
                base_x = top_left[0]
                base_y = top_left[1] + row * spacing_y
                
                question_fills = {}
                
                for c in range(num_choices):
                    cx = base_x + c * spacing_x
                    cy = base_y
                    
                    if detection_mode == "intensity":
                        # Use center intensity
                        fill = compute_intensity_score(gray, cx, cy, radius // 2)
                    elif yolo_detector:
                        # Pure YOLO mode - no fallback
                        fill = 0.05  # Default low
                        for det in yolo_detections:
                            bx1, by1, bx2, by2 = det["bbox"]
                            if bx1 <= cx <= bx2 and by1 <= cy <= by2:
                                if det["is_filled"]:
                                    fill = float(det["confidence"])
                                    break
                    else:
                        # Use adaptive threshold
                        roi, mask = get_bubble_roi(binary, cx, cy, radius, shape, margin)
                        fill = compute_fill_ratio(roi, mask)
                    
                    question_fills[choice_labels[c]] = fill
                
                results[q_num] = question_fills
    else:
        # Standard single-grid layout
        grid = template["grid"]
        
        top_left = grid["top_left"]
        radius = grid["bubble_radius"]
        shape = grid.get("bubble_shape", "circle")
        margin = grid.get("mask_margin", 2)
        spacing_x = grid["spacing_x"]
        spacing_y = grid["spacing_y"]
        questions_per_col = grid.get("questions_per_column", 25)
        col_spacing = grid.get("column_spacing", 400)
        
        num_questions = template["questions"]
        
        for q in range(num_questions):
            col = q // questions_per_col
            row = q % questions_per_col
            
            base_x = top_left[0] + col * col_spacing
            base_y = top_left[1] + row * spacing_y
            
            question_fills = {}
            
            for c in range(num_choices):
                cx = base_x + c * spacing_x
                cy = base_y
                
                if detection_mode == "intensity":
                    fill = compute_intensity_score(gray, cx, cy, radius // 2)
                elif yolo_detector:
                    # Pure YOLO mode - no fallback
                    fill = 0.05
                    for det in yolo_detections:
                        bx1, by1, bx2, by2 = det["bbox"]
                        if bx1 <= cx <= bx2 and by1 <= cy <= by2:
                            if det["is_filled"]:
                                fill = float(det["confidence"])
                                break
                else:
                    roi, mask = get_bubble_roi(binary, cx, cy, radius, shape, margin)
                    fill = compute_fill_ratio(roi, mask)
                
                question_fills[choice_labels[c]] = fill
            
            results[q + 1] = question_fills  # 1-indexed questions
    
    return results


def determine_answers(
    fill_ratios: Dict[int, Dict[str, float]],
    thresholds: Dict[str, float]
) -> Dict[int, Dict[str, Any]]:
    """
    Determine answers from fill ratios.
    
    Args:
        fill_ratios: Dictionary of {question: {choice: ratio}}
        thresholds: Threshold configuration
        
    Returns:
        Dictionary of {question: {answer, confidence, status, fills}}
    """
    blank_thresh = thresholds.get("blank", 0.15)
    filled_thresh = thresholds.get("filled", 0.45)
    tie_margin = thresholds.get("tie_margin", 0.1)
    
    results = {}
    
    for q_num, fills in fill_ratios.items():
        # Sort by fill ratio
        sorted_fills = sorted(fills.items(), key=lambda x: x[1], reverse=True)
        
        max_choice, max_fill = sorted_fills[0]
        second_fill = sorted_fills[1][1] if len(sorted_fills) > 1 else 0.0
        
        # Determine answer
        if max_fill < blank_thresh:
            answer = "BLANK"
            status = "blank"
            confidence = 1.0 - max_fill  # Higher confidence if very empty
        elif max_fill < filled_thresh:
            # Uncertain range - could be partially filled
            answer = "AMBIGUOUS"
            status = "ambiguous"
            confidence = 0.5
        elif (max_fill - second_fill) < tie_margin:
            # Too close between choices
            answer = "AMBIGUOUS"
            status = "tie"
            confidence = 0.3
        else:
            answer = max_choice
            status = "confident"
            # Confidence based on how much higher max is than second
            margin = max_fill - second_fill
            confidence = min(1.0, 0.5 + margin)
        
        results[q_num] = {
            "answer": answer,
            "confidence": round(confidence, 3),
            "status": status,
            "fills": {k: round(v, 4) for k, v in fills.items()},
            "source": "cv"
        }
    
    return results


def scan_sheet(
    image_path: str,
    template_path: Optional[str] = None,
    output_dir: Optional[str] = None,
    use_llm: bool = True,
    run_id: Optional[str] = None,
    use_yolo: bool = False,
    yolo_model_path: Optional[str] = None
) -> Dict[str, Any]:
    """
    Main entry point: scan an OMR sheet and extract answers.
    
    Args:
        image_path: Path to the image file
        template_path: Path to template JSON (uses default if None)
        output_dir: Directory for output files (creates timestamped dir if None)
        use_llm: If True, attempt to use Ollama for ambiguous answers
        run_id: Optional run ID (generated if None)
        use_yolo: If True, use YOLO for bubble detection (hybrid mode)
        yolo_model_path: Path to trained YOLO model (uses default if None)
        
    Returns:
        Dictionary with scan results
    """
    # Generate run ID if not provided
    if run_id is None:
        run_id = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}"
    
    # Determine paths
    if template_path is None:
        module_dir = Path(__file__).parent.parent
        template_path = module_dir / "config" / "template_default.json"
    
    if output_dir is None:
        module_dir = Path(__file__).parent.parent
        output_dir = module_dir / "runs" / run_id
    else:
        output_dir = Path(output_dir)
    
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load template
    template = load_template(str(template_path))
    warp_size = tuple(template.get("warp_size", [1700, 2200]))
    
    # Load image
    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError(f"Could not load image: {image_path}")
    
    logger.info(f"Loaded image: {image.shape}")
    
    # Align the sheet
    corner_config = template.get("corner_markers", {})
    warped, corners, align_status = align_sheet(
        image,
        target_size=warp_size,
        min_area=corner_config.get("min_area", 500),
        max_area=corner_config.get("max_area", 5000)
    )
    
    logger.info(f"Alignment status: {align_status}")
    
    yolo_init_error = None
    # Initialize YOLO if requested
    yolo_detector = None
    print(f"DEBUG: scan_sheet called with use_yolo={use_yolo}, model_path={yolo_model_path}")
    if use_yolo:
        try:
            from .yolo_detector import BubbleDetector
            # Attempt to find best model if not provided
            if not yolo_model_path:
                possible_paths = [
                    Path("C:/OMR_Test/omr_yolo_model/best.pt"),
                    Path("C:/OMR_Test/omr_local/yolo_models/best.pt"),
                    Path("C:/OMR_Test/omr_local/yolo_models/omr_bubble_detector/weights/best.pt")
                ]
                for p in possible_paths:
                    if p.exists():
                        yolo_model_path = str(p)
                        break
            
            if yolo_model_path and Path(yolo_model_path).exists():
                yolo_detector = BubbleDetector(model_path=yolo_model_path, confidence_threshold=0.35)
                yolo_detector.load()
                logger.info(f"Initialized YOLO detector with model: {yolo_model_path}")
                print(f"DEBUG: YOLO LOADED OK from {yolo_model_path}")
            else:
                logger.warning("YOLO requested but model file not found. Falling back to CV.")
                print(f"DEBUG: YOLO MODEL FILE NOT FOUND at {yolo_model_path}")
                yolo_init_error = f"Model file not found at {yolo_model_path}"
        except Exception as e:
            logger.error(f"Failed to initialize YOLO detector: {e}")
            print(f"DEBUG: YOLO INIT FAILED: {e}")
            yolo_init_error = str(e)
            import traceback
            traceback.print_exc()

    # Read bubbles
    fill_ratios = read_bubbles(warped, template, yolo_detector=yolo_detector)
    
    # Determine answers
    answers = determine_answers(fill_ratios, template["thresholds"])
    
    # Try LLM for ambiguous answers
    llm_status = "disabled"
    if use_llm:
        try:
            from ..llm.ollama_client import resolve_ambiguous_with_llm, OllamaClient
            
            client = OllamaClient()
            if client.is_available() and client.get_vision_model():
                answers = resolve_ambiguous_with_llm(warped, answers, template, client)
                llm_status = "used"
                logger.info("LLM fallback was used for ambiguous answers")
            else:
                llm_status = "unavailable"
                logger.info("LLM unavailable, using CV-only results")
        except ImportError as e:
            llm_status = "import_error"
            logger.warning(f"Could not import LLM module: {e}")
        except Exception as e:
            llm_status = "error"
            logger.error(f"LLM resolution failed: {e}")
    
    # Collect statistics
    total = len(answers)
    confident = sum(1 for a in answers.values() if a["status"] == "confident")
    ambiguous = sum(1 for a in answers.values() if a["status"] in ["ambiguous", "tie"])
    llm_resolved = sum(1 for a in answers.values() if a.get("source") == "llm")
    blank = sum(1 for a in answers.values() if a["status"] == "blank")
    
    # Get raw YOLO detections for annotation
    yolo_detections_for_annotation = []
    if yolo_detector:
        try:
            yolo_result = yolo_detector.detect(warped)
            # Convert detections to annotation format
            for det in yolo_result.get("detections", []):
                bbox = det.get("bbox", [0, 0, 0, 0])
                x1, y1, x2, y2 = [int(v) for v in bbox]
                yolo_detections_for_annotation.append({
                    "box": [x1, y1, x2 - x1, y2 - y1],  # [x, y, w, h] format for annotation
                    "confidence": det.get("confidence", 0),
                    "class": "marked" if det.get("is_filled") else "empty"
                })
        except Exception as e:
            logger.error(f"Failed to get YOLO detections for annotation: {e}")
    
    result = {
        "run_id": run_id,
        "timestamp": datetime.now().isoformat(),
        "image_path": str(image_path),
        "template": template.get("name", "unknown"),
        "alignment_status": align_status,
        "llm_status": llm_status,
        "yolo_active": bool(yolo_detector),
        "yolo_detections": yolo_detections_for_annotation,
        "debug_info": {
            "use_yolo_param": use_yolo,
            "yolo_model_path": yolo_model_path,
            "yolo_init_error": yolo_init_error
        },
        "statistics": {
            "total_questions": total,
            "confident": confident,
            "ambiguous": ambiguous,
            "llm_resolved": llm_resolved,
            "blank": blank,
            "confidence_rate": round(confident / total, 3) if total > 0 else 0
        },
        "answers": answers,
        "output_dir": str(output_dir)
    }
    
    # Save result JSON
    result_path = output_dir / "result.json"
    with open(result_path, 'w', encoding='utf-8') as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    
    # Store warped image for annotation
    warped_path = output_dir / "warped.png"
    cv2.imwrite(str(warped_path), warped)
    
    # Store original image copy
    original_path = output_dir / "original.png"
    cv2.imwrite(str(original_path), image)
    
    logger.info(f"Scan complete: {confident}/{total} confident, {ambiguous} ambiguous, {llm_resolved} LLM-resolved, {blank} blank")
    
    return result


def scan_from_bytes(
    image_bytes: bytes,
    template_path: Optional[str] = None,
    output_dir: Optional[str] = None,
    use_llm: bool = False,
    use_yolo: bool = False,
    yolo_model_path: Optional[str] = None
) -> Dict[str, Any]:
    """
    Scan OMR sheet from bytes (for API uploads).
    
    Args:
        image_bytes: Raw image bytes
        template_path: Path to template JSON
        output_dir: Directory for output files
        use_llm: Whether to use LLM for ambiguous answers
        
    Returns:
        Scan results dictionary
    """
    # Decode image from bytes
    nparr = np.frombuffer(image_bytes, np.uint8)
    image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    
    if image is None:
        raise ValueError("Could not decode image from bytes")
    
    # Generate run ID and paths
    run_id = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}"
    
    if template_path is None:
        module_dir = Path(__file__).parent.parent
        template_path = module_dir / "config" / "template_default.json"
    
    if output_dir is None:
        module_dir = Path(__file__).parent.parent
        output_dir = module_dir / "runs" / run_id
    else:
        output_dir = Path(output_dir)
    
    # LOG OUTPUT DIR
    print(f"DEBUG: scan_from_bytes saving to: {output_dir.absolute()}")
    try:
        logger.info(f"scan_from_bytes saving to: {output_dir.absolute()}")
    except:
        pass

    output_dir.mkdir(parents=True, exist_ok=True)

    
    # Save the uploaded image temporarily
    temp_path = output_dir / "uploaded.png"
    cv2.imwrite(str(temp_path), image)
    
    # Scan using the file path
    return scan_sheet(
        str(temp_path), 
        str(template_path), 
        str(output_dir), 
        use_llm=use_llm,
        run_id=run_id,
        use_yolo=use_yolo,
        yolo_model_path=yolo_model_path
    )

