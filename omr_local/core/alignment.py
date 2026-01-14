"""
OMR Local - Alignment Module
Handles perspective transform and corner marker detection for OMR sheets.
"""

import cv2
import numpy as np
from typing import Optional, Tuple, List
import logging

logger = logging.getLogger(__name__)


def order_points(pts: np.ndarray) -> np.ndarray:
    """
    Order points in: top-left, top-right, bottom-right, bottom-left order.
    
    Args:
        pts: Array of 4 points (x, y)
        
    Returns:
        Ordered array of 4 points
    """
    rect = np.zeros((4, 2), dtype=np.float32)
    
    # Sum of coordinates: top-left has smallest, bottom-right has largest
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]  # top-left
    rect[2] = pts[np.argmax(s)]  # bottom-right
    
    # Difference: top-right has smallest, bottom-left has largest
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]  # top-right
    rect[3] = pts[np.argmax(diff)]  # bottom-left
    
    return rect


def detect_corner_markers(
    image: np.ndarray,
    min_area: int = 500,
    max_area: int = 5000,
    expected_ratio: float = 0.02
) -> Optional[np.ndarray]:
    """
    Detect 4 black corner squares in the image.
    
    Args:
        image: Input image (BGR or grayscale)
        min_area: Minimum contour area for corner markers
        max_area: Maximum contour area for corner markers
        expected_ratio: Expected size ratio of markers relative to image
        
    Returns:
        Array of 4 corner points ordered as [TL, TR, BR, BL], or None if not found
    """
    # Convert to grayscale if needed
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()
    
    # Apply adaptive threshold to handle varying lighting
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    thresh = cv2.adaptiveThreshold(
        blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV, 11, 2
    )
    
    # Find contours
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # Filter contours by area and shape (looking for square-ish markers)
    candidates = []
    img_area = image.shape[0] * image.shape[1]
    
    for contour in contours:
        area = cv2.contourArea(contour)
        
        # Check area bounds
        if area < min_area or area > max_area:
            continue
        
        # Check if roughly square (aspect ratio close to 1)
        x, y, w, h = cv2.boundingRect(contour)
        aspect_ratio = float(w) / h if h > 0 else 0
        
        if 0.7 < aspect_ratio < 1.3:
            # Compute solidity (filled ratio)
            hull = cv2.convexHull(contour)
            hull_area = cv2.contourArea(hull)
            solidity = area / hull_area if hull_area > 0 else 0
            
            if solidity > 0.8:  # Should be mostly filled
                # Get center of the marker
                M = cv2.moments(contour)
                if M["m00"] > 0:
                    cx = int(M["m10"] / M["m00"])
                    cy = int(M["m01"] / M["m00"])
                    candidates.append((cx, cy, area))
    
    logger.debug(f"Found {len(candidates)} corner marker candidates")
    
    if len(candidates) < 4:
        logger.warning(f"Only found {len(candidates)} corner markers, need 4")
        return None
    
    # If more than 4 candidates, pick the 4 closest to corners
    if len(candidates) > 4:
        h, w = image.shape[:2]
        corners = [(0, 0), (w, 0), (w, h), (0, h)]
        
        selected = []
        for corner in corners:
            # Find closest candidate to each corner
            min_dist = float('inf')
            best = None
            for cand in candidates:
                dist = np.sqrt((cand[0] - corner[0])**2 + (cand[1] - corner[1])**2)
                if dist < min_dist:
                    min_dist = dist
                    best = cand
            if best:
                selected.append(best)
                candidates.remove(best)
        
        candidates = selected
    
    if len(candidates) != 4:
        return None
    
    # Convert to numpy array and order
    pts = np.array([[c[0], c[1]] for c in candidates], dtype=np.float32)
    ordered = order_points(pts)
    
    return ordered


def warp_perspective(
    image: np.ndarray,
    corners: np.ndarray,
    target_size: Tuple[int, int] = (1700, 2200)
) -> np.ndarray:
    """
    Apply perspective transform to warp image to canonical size.
    
    Args:
        image: Input image
        corners: 4 corner points ordered as [TL, TR, BR, BL]
        target_size: Target (width, height) after warping
        
    Returns:
        Warped image of target_size
    """
    w, h = target_size
    
    # Destination points for the transform
    dst = np.array([
        [0, 0],
        [w - 1, 0],
        [w - 1, h - 1],
        [0, h - 1]
    ], dtype=np.float32)
    
    # Compute perspective transform matrix
    M = cv2.getPerspectiveTransform(corners, dst)
    
    # Apply the transform
    warped = cv2.warpPerspective(image, M, (w, h))
    
    return warped


def align_sheet(
    image: np.ndarray,
    target_size: Tuple[int, int] = (1700, 2200),
    min_area: int = 500,
    max_area: int = 5000
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], str]:
    """
    Main alignment function: detect corners and warp to canonical size.
    
    Args:
        image: Input image (BGR)
        target_size: Target (width, height) after warping
        min_area: Min area for corner markers
        max_area: Max area for corner markers
        
    Returns:
        Tuple of (warped_image, corner_points, status_message)
        If alignment fails, returns (None, None, error_message)
    """
    # Detect corner markers
    corners = detect_corner_markers(image, min_area, max_area)
    
    if corners is None:
        logger.warning("Could not detect corner markers, attempting fallback")
        # Fallback: use image corners directly (assume already aligned)
        h, w = image.shape[:2]
        corners = np.array([
            [0, 0],
            [w - 1, 0],
            [w - 1, h - 1],
            [0, h - 1]
        ], dtype=np.float32)
        
        warped = cv2.resize(image, target_size)
        return warped, corners, "fallback_resize"
    
    # Warp to canonical size
    warped = warp_perspective(image, corners, target_size)
    
    return warped, corners, "aligned"


def detect_aruco_markers(image: np.ndarray) -> Optional[np.ndarray]:
    """
    Try to detect ArUco markers for alignment (if opencv-contrib is available).
    
    Args:
        image: Input image
        
    Returns:
        Array of 4 corner points or None
    """
    try:
        # Try to use ArUco detection
        aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        parameters = cv2.aruco.DetectorParameters()
        detector = cv2.aruco.ArucoDetector(aruco_dict, parameters)
        
        corners, ids, rejected = detector.detectMarkers(image)
        
        if ids is not None and len(ids) >= 4:
            # Extract corner points from markers
            marker_centers = []
            for corner in corners:
                center = corner[0].mean(axis=0)
                marker_centers.append(center)
            
            pts = np.array(marker_centers, dtype=np.float32)
            return order_points(pts)
            
    except AttributeError:
        logger.debug("ArUco detection not available (opencv-contrib not installed)")
    except Exception as e:
        logger.debug(f"ArUco detection failed: {e}")
    
    return None
