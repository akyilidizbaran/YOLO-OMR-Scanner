"""
OMR Local - Ollama LLM Client
Provides integration with Ollama for vision-based ambiguity resolution.
"""

import subprocess
import json
import base64
import logging
import requests
from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple
import cv2
import numpy as np

logger = logging.getLogger(__name__)

# Ollama API defaults
OLLAMA_HOST = "http://localhost:11434"
DEFAULT_TIMEOUT = 60  # seconds


class OllamaClient:
    """Client for interacting with Ollama vision models."""
    
    def __init__(self, host: str = OLLAMA_HOST):
        """
        Initialize Ollama client.
        
        Args:
            host: Ollama API host URL
        """
        self.host = host.rstrip('/')
        self._available = None
        self._vision_model = None
    
    def is_available(self) -> bool:
        """
        Check if Ollama is running and accessible.
        
        Returns:
            True if Ollama is available
        """
        if self._available is not None:
            return self._available
        
        try:
            response = requests.get(
                f"{self.host}/api/tags",
                timeout=5
            )
            self._available = response.status_code == 200
        except requests.RequestException:
            self._available = False
            logger.warning("Ollama not available at %s", self.host)
        
        return self._available
    
    def get_available_models(self) -> List[str]:
        """
        Get list of available models from Ollama.
        
        Returns:
            List of model names
        """
        if not self.is_available():
            return []
        
        try:
            response = requests.get(
                f"{self.host}/api/tags",
                timeout=10
            )
            data = response.json()
            return [m["name"] for m in data.get("models", [])]
        except Exception as e:
            logger.error("Failed to get models: %s", e)
            return []
    
    def get_vision_model(self) -> Optional[str]:
        """
        Find the best available vision model.
        
        Priority:
        1. llava variants
        2. Models with "vision" in name
        3. llama3.2-vision variants
        
        Returns:
            Model name or None if no vision model found
        """
        if self._vision_model is not None:
            return self._vision_model if self._vision_model != "" else None
        
        models = self.get_available_models()
        
        if not models:
            self._vision_model = ""
            return None
        
        # Priority search
        priorities = [
            lambda m: "llava" in m.lower(),
            lambda m: "vision" in m.lower(),
            lambda m: "llama3.2" in m.lower() and "vision" in m.lower(),
        ]
        
        for check in priorities:
            for model in models:
                if check(model):
                    self._vision_model = model
                    logger.info("Found vision model: %s", model)
                    return model
        
        self._vision_model = ""
        logger.warning(
            "No vision model found. Available models: %s. "
            "Install with: ollama pull llava:7b",
            models
        )
        return None
    
    def encode_image(self, image: np.ndarray) -> str:
        """
        Encode OpenCV image to base64 for Ollama API.
        
        Args:
            image: OpenCV image (BGR)
            
        Returns:
            Base64 encoded PNG string
        """
        _, buffer = cv2.imencode('.png', image)
        return base64.b64encode(buffer).decode('utf-8')
    
    def query_vision(
        self,
        image: np.ndarray,
        prompt: str,
        model: Optional[str] = None,
        timeout: int = DEFAULT_TIMEOUT
    ) -> Tuple[str, float]:
        """
        Query vision model with an image.
        
        Args:
            image: OpenCV image (BGR)
            prompt: Text prompt
            model: Model to use (auto-detect if None)
            timeout: Request timeout in seconds
            
        Returns:
            Tuple of (response_text, confidence_estimate)
        """
        if model is None:
            model = self.get_vision_model()
        
        if model is None:
            return ("LLM_UNAVAILABLE", 0.0)
        
        # Encode image
        image_b64 = self.encode_image(image)
        
        # Build request
        payload = {
            "model": model,
            "prompt": prompt,
            "stream": False,
            "images": [image_b64]
        }
        
        try:
            response = requests.post(
                f"{self.host}/api/generate",
                json=payload,
                timeout=timeout
            )
            response.raise_for_status()
            
            data = response.json()
            answer = data.get("response", "").strip()
            
            # Estimate confidence based on response
            confidence = self._estimate_confidence(answer)
            
            return (answer, confidence)
            
        except requests.RequestException as e:
            logger.error("Ollama query failed: %s", e)
            return ("LLM_ERROR", 0.0)
    
    def _estimate_confidence(self, response: str) -> float:
        """
        Estimate confidence based on response characteristics.
        
        Args:
            response: LLM response text
            
        Returns:
            Confidence score (0-1)
        """
        response = response.upper().strip()
        
        # Single letter answer is high confidence
        if response in ("A", "B", "C", "D", "E", "BLANK"):
            return 0.9
        
        # Answer at start of response
        if response.startswith(("A", "B", "C", "D", "E")):
            return 0.7
        
        # Contains uncertainty words
        uncertainty_words = ["maybe", "possibly", "unclear", "unsure", "cannot"]
        if any(word in response.lower() for word in uncertainty_words):
            return 0.3
        
        return 0.5


def resolve_ambiguous_with_llm(
    warped_image: np.ndarray,
    answers: Dict[int, Dict[str, Any]],
    template: Dict[str, Any],
    client: Optional[OllamaClient] = None
) -> Dict[int, Dict[str, Any]]:
    """
    Resolve ambiguous answers using LLM vision.
    
    Args:
        warped_image: Warped/aligned image
        answers: Answer dictionary from CV pipeline
        template: Template configuration
        client: OllamaClient instance (creates new if None)
        
    Returns:
        Updated answers dictionary
    """
    if client is None:
        client = OllamaClient()
    
    if not client.is_available():
        logger.info("LLM unavailable, keeping CV-only results")
        return answers
    
    vision_model = client.get_vision_model()
    if vision_model is None:
        logger.info("No vision model available, keeping CV-only results")
        return answers
    
    # Get template parameters
    grid = template["grid"]
    thresholds = template["thresholds"]
    llm_trigger = thresholds.get("llm_trigger", 0.6)
    
    top_left = grid["top_left"]
    radius = grid["bubble_radius"]
    spacing_x = grid["spacing_x"]
    spacing_y = grid["spacing_y"]
    questions_per_col = grid.get("questions_per_column", 25)
    col_spacing = grid.get("column_spacing", 400)
    num_choices = template["choices"]
    
    # Find ambiguous questions
    ambiguous_questions = [
        (q_num, data) for q_num, data in answers.items()
        if data.get("status") in ("ambiguous", "tie") 
        or data.get("confidence", 1.0) < llm_trigger
    ]
    
    if not ambiguous_questions:
        logger.info("No ambiguous questions to resolve")
        return answers
    
    logger.info("Resolving %d ambiguous questions with LLM", len(ambiguous_questions))
    
    # Process each ambiguous question
    for q_num, data in ambiguous_questions:
        q_idx = int(q_num) - 1
        
        # Calculate ROI for this question's bubbles
        col = q_idx // questions_per_col
        row = q_idx % questions_per_col
        
        base_x = top_left[0] + col * col_spacing
        base_y = top_left[1] + row * spacing_y
        
        # Extract ROI with padding
        padding = radius * 2
        roi_x1 = max(0, base_x - padding)
        roi_x2 = min(warped_image.shape[1], base_x + num_choices * spacing_x + padding)
        roi_y1 = max(0, base_y - padding)
        roi_y2 = min(warped_image.shape[0], base_y + padding)
        
        roi = warped_image[int(roi_y1):int(roi_y2), int(roi_x1):int(roi_x2)]
        
        if roi.size == 0:
            logger.warning("Empty ROI for question %s", q_num)
            continue
        
        # Query LLM
        prompt = (
            "You are an OMR (Optical Mark Recognition) classifier. "
            "This image shows a row of bubbles for a multiple choice question. "
            "The options are A, B, C, D, E from left to right. "
            "Determine which bubble, if any, is filled in (marked with pencil). "
            "Return ONLY one of: A, B, C, D, E, or BLANK. "
            "Do not explain, just return the single answer."
        )
        
        response, confidence = client.query_vision(roi, prompt, vision_model)
        
        # Parse response
        response_clean = response.upper().strip()
        
        valid_answers = {"A", "B", "C", "D", "E", "BLANK"}
        
        if response_clean in valid_answers:
            # Update answer
            answers[q_num] = {
                **data,
                "answer": response_clean,
                "confidence": round(confidence, 3),
                "status": "llm_resolved",
                "source": "llm",
                "llm_raw": response
            }
            logger.info(
                "Q%s: LLM resolved %s -> %s (conf: %.2f)",
                q_num, data.get("answer"), response_clean, confidence
            )
        else:
            # LLM gave unclear answer, keep original
            answers[q_num] = {
                **data,
                "llm_raw": response,
                "llm_failed": True
            }
            logger.warning(
                "Q%s: LLM unclear response: %s", 
                q_num, response[:50]
            )
    
    return answers


def check_ollama_status() -> Dict[str, Any]:
    """
    Check Ollama installation and model status.
    
    Returns:
        Status dictionary with availability info
    """
    client = OllamaClient()
    
    status = {
        "available": client.is_available(),
        "host": client.host,
        "models": [],
        "vision_model": None,
        "instructions": None
    }
    
    if status["available"]:
        status["models"] = client.get_available_models()
        status["vision_model"] = client.get_vision_model()
        
        if not status["vision_model"]:
            status["instructions"] = (
                "No vision model installed. Run one of:\n"
                "  ollama pull llava:7b\n"
                "  ollama pull llava:13b\n"
                "  ollama pull llava:34b"
            )
    else:
        # Try to get version via command line
        try:
            result = subprocess.run(
                ["ollama", "--version"],
                capture_output=True,
                text=True,
                timeout=5
            )
            if result.returncode == 0:
                status["ollama_installed"] = True
                status["ollama_version"] = result.stdout.strip()
                status["instructions"] = (
                    "Ollama is installed but not running. Start with:\n"
                    "  ollama serve"
                )
            else:
                status["ollama_installed"] = False
        except (subprocess.SubprocessError, FileNotFoundError):
            status["ollama_installed"] = False
            status["instructions"] = (
                "Ollama not found. Install from:\n"
                "  https://ollama.ai/download\n\n"
                "Then install a vision model:\n"
                "  ollama pull llava:7b"
            )
    
    return status


if __name__ == "__main__":
    # Quick status check
    logging.basicConfig(level=logging.INFO)
    
    status = check_ollama_status()
    print("\n=== Ollama Status ===")
    print(f"Available: {status['available']}")
    print(f"Host: {status['host']}")
    print(f"Models: {status['models']}")
    print(f"Vision Model: {status['vision_model']}")
    
    if status.get("instructions"):
        print(f"\n{status['instructions']}")
