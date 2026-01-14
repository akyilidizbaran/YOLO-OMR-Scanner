"""
OMR Local - FastAPI Application
Provides REST API and minimal UI for OMR scanning.
"""

import os
import sys
import json
import logging
import tempfile
import io
from pathlib import Path
from typing import Optional
from urllib.parse import urlparse
from datetime import datetime

import requests
from fastapi import FastAPI, File, UploadFile, HTTPException, Request, Form
from fastapi.responses import HTMLResponse, JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, HttpUrl, field_validator
import fitz  # PyMuPDF
import numpy as np
import cv2

# Add parent to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from omr_local.core.omr import scan_sheet, scan_from_bytes
from omr_local.core.annotate import annotate_result

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="OMR Local",
    description="Local-first Optical Mark Recognition API",
    version="1.0.0"
)

# Paths
MODULE_DIR = Path(__file__).parent.parent
RUNS_DIR = MODULE_DIR / "runs"
CONFIG_DIR = MODULE_DIR / "config"
DEFAULT_TEMPLATE = CONFIG_DIR / "template_default.json"


# Create runs directory if needed
RUNS_DIR.mkdir(parents=True, exist_ok=True)

# Mount runs directory for static access
app.mount("/runs", StaticFiles(directory=str(RUNS_DIR)), name="runs")

# Configuration
MAX_FILE_SIZE = 15 * 1024 * 1024  # 15MB

ALLOWED_TYPES = {
    "image/png", "image/jpeg", "image/jpg", "image/webp",
    "application/pdf"
}


class ScanUrlRequest(BaseModel):
    """Request model for URL-based scanning."""
    image_url: str
    template: Optional[str] = None
    
    @field_validator('image_url')
    @classmethod
    def validate_localhost(cls, v: str) -> str:
        """Validate that URL is localhost only."""
        parsed = urlparse(v)
        host = parsed.hostname or ""
        
        if host.lower() not in ("localhost", "127.0.0.1"):
            raise ValueError(
                f"Only localhost URLs allowed. Got: {host}. "
                "Security: External URLs are blocked."
            )
        
        return v


def convert_pdf_to_image(pdf_bytes: bytes, page_num: int = 0) -> bytes:
    """
    Convert PDF page to PNG image bytes.
    
    Args:
        pdf_bytes: Raw PDF file bytes
        page_num: Page number to convert (0-indexed)
        
    Returns:
        PNG image bytes
    """
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    
    if page_num >= len(doc):
        raise ValueError(f"PDF has only {len(doc)} pages, requested page {page_num}")
    
    page = doc[page_num]
    
    # Render at 2x for better quality
    mat = fitz.Matrix(2, 2)
    pix = page.get_pixmap(matrix=mat)
    
    # Convert to PNG bytes
    png_bytes = pix.tobytes("png")
    
    doc.close()
    
    return png_bytes


def download_localhost_image(url: str) -> bytes:
    """
    Download image from localhost URL only.
    
    Args:
        url: URL to download (must be localhost)
        
    Returns:
        Image bytes
        
    Raises:
        HTTPException: If URL is not localhost or download fails
    """
    parsed = urlparse(url)
    host = parsed.hostname or ""
    
    # Double-check localhost restriction
    if host.lower() not in ("localhost", "127.0.0.1"):
        raise HTTPException(
            status_code=400,
            detail=f"Security: Only localhost URLs allowed. Got: {host}"
        )
    
    try:
        response = requests.get(url, timeout=10, stream=True)
        response.raise_for_status()
        
        # Check content length
        content_length = response.headers.get('content-length')
        if content_length and int(content_length) > MAX_FILE_SIZE:
            raise HTTPException(
                status_code=400,
                detail=f"File too large. Max: {MAX_FILE_SIZE // (1024*1024)}MB"
            )
        
        return response.content
        
    except requests.RequestException as e:
        raise HTTPException(
            status_code=400,
            detail=f"Failed to download from localhost: {str(e)}"
        )


# ============= HTML UI =============

HTML_UI = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>OMR Local</title>
    <style>
        :root {
            --bg-primary: #0f0f1a;
            --bg-secondary: #1a1a2e;
            --accent: #6366f1;
            --accent-hover: #818cf8;
            --text-primary: #f1f5f9;
            --text-secondary: #94a3b8;
            --success: #22c55e;
            --warning: #f59e0b;
            --error: #ef4444;
            --border: #334155;
        }
        
        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }
        
        body {
            font-family: 'Segoe UI', system-ui, sans-serif;
            background: var(--bg-primary);
            color: var(--text-primary);
            min-height: 100vh;
            padding: 2rem;
        }
        
        .container {
            max-width: 1200px;
            margin: 0 auto;
        }
        
        header {
            text-align: center;
            margin-bottom: 3rem;
        }
        
        h1 {
            font-size: 2.5rem;
            background: linear-gradient(135deg, var(--accent), #a855f7);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            background-clip: text;
            margin-bottom: 0.5rem;
        }
        
        .subtitle {
            color: var(--text-secondary);
            font-size: 1.1rem;
        }
        
        .cards {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(400px, 1fr));
            gap: 2rem;
            margin-bottom: 2rem;
        }
        
        .card {
            background: var(--bg-secondary);
            border: 1px solid var(--border);
            border-radius: 1rem;
            padding: 1.5rem;
        }
        
        .card h2 {
            font-size: 1.25rem;
            margin-bottom: 1rem;
            color: var(--text-primary);
        }
        
        .form-group {
            margin-bottom: 1rem;
        }
        
        label {
            display: block;
            margin-bottom: 0.5rem;
            color: var(--text-secondary);
            font-size: 0.9rem;
        }
        
        input[type="file"],
        input[type="text"],
        input[type="url"] {
            width: 100%;
            padding: 0.75rem 1rem;
            background: var(--bg-primary);
            border: 1px solid var(--border);
            border-radius: 0.5rem;
            color: var(--text-primary);
            font-size: 1rem;
        }
        
        input:focus {
            outline: none;
            border-color: var(--accent);
        }
        
        .btn {
            display: inline-block;
            padding: 0.75rem 1.5rem;
            background: var(--accent);
            color: white;
            border: none;
            border-radius: 0.5rem;
            font-size: 1rem;
            cursor: pointer;
            transition: background 0.2s;
            width: 100%;
            margin-top: 0.5rem;
        }
        
        .btn:hover {
            background: var(--accent-hover);
        }
        
        .btn:disabled {
            opacity: 0.5;
            cursor: not-allowed;
        }
        
        .result-area {
            margin-top: 2rem;
        }
        
        .result-card {
            background: var(--bg-secondary);
            border: 1px solid var(--border);
            border-radius: 1rem;
            padding: 1.5rem;
        }
        
        .result-header {
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 1rem;
        }
        
        .stats {
            display: grid;
            grid-template-columns: repeat(4, 1fr);
            gap: 1rem;
            margin-bottom: 1.5rem;
        }
        
        .stat {
            text-align: center;
            padding: 1rem;
            background: var(--bg-primary);
            border-radius: 0.5rem;
        }
        
        .stat-value {
            font-size: 2rem;
            font-weight: bold;
        }
        
        .stat-label {
            font-size: 0.8rem;
            color: var(--text-secondary);
        }
        
        .stat.confident .stat-value { color: var(--success); }
        .stat.ambiguous .stat-value { color: var(--warning); }
        .stat.blank .stat-value { color: var(--text-secondary); }
        
        .links {
            display: flex;
            gap: 1rem;
            margin-top: 1rem;
        }
        
        .link-btn {
            padding: 0.5rem 1rem;
            background: transparent;
            border: 1px solid var(--border);
            border-radius: 0.5rem;
            color: var(--accent);
            text-decoration: none;
            transition: all 0.2s;
        }
        
        .link-btn:hover {
            background: var(--accent);
            color: white;
            border-color: var(--accent);
        }
        
        #annotated-preview {
            max-width: 100%;
            margin-top: 1rem;
            border-radius: 0.5rem;
            border: 1px solid var(--border);
        }
        
        .loading {
            text-align: center;
            padding: 2rem;
            color: var(--text-secondary);
        }
        
        .error {
            background: rgba(239, 68, 68, 0.1);
            border: 1px solid var(--error);
            color: var(--error);
            padding: 1rem;
            border-radius: 0.5rem;
            margin-top: 1rem;
        }
        
        .warning-text {
            font-size: 0.85rem;
            color: var(--warning);
            margin-top: 0.5rem;
        }
        
        pre {
            background: var(--bg-primary);
            padding: 1rem;
            border-radius: 0.5rem;
            overflow-x: auto;
            font-size: 0.85rem;
            max-height: 300px;
            overflow-y: auto;
        }
    </style>
</head>
<body>
    <div class="container">
        <header>
            <h1>🔍 OMR Local</h1>
            <p class="subtitle">Local-first Optical Mark Recognition</p>
        </header>
        
        <div class="cards">
            <div class="card">
                <h2>📤 Upload Image</h2>
                <form id="upload-form">
                    <div class="form-group">
                        <label for="file">Select image or PDF file</label>
                        <input type="file" id="file" name="file" 
                               accept="image/png,image/jpeg,application/pdf">
                    </div>
                    </div>
                    <div style="margin-top: 0.5rem; padding: 0.5rem; background: rgba(34, 197, 94, 0.1); border-radius: 0.5rem; border: 1px solid var(--success);">
                        <span style="color: var(--success); font-weight: bold;">🚀 YOLO Detection Active</span>
                    </div>
                    <button type="submit" class="btn" id="upload-btn">
                        Scan Sheet
                    </button>
                </form>
            </div>
            
            <div class="card">
                <h2>🔗 Scan from URL</h2>
                <form id="url-form">
                    <div class="form-group">
                        <label for="image_url">Image URL (localhost only)</label>
                        <input type="url" id="image_url" name="image_url" 
                               placeholder="http://localhost:8080/image.png">
                        <p class="warning-text">
                            ⚠️ Security: Only localhost/127.0.0.1 URLs are allowed
                        </p>
                    </div>
                    <button type="submit" class="btn" id="url-btn">
                        Download & Scan
                    </button>
                </form>
            </div>
        </div>
        
        <!-- CALIBRATION SECTION REMOVED - Using automatic YOLO scan only -->
        
        <div id="result-area" class="result-area" style="display: none;">
            <div class="result-card">
                <div class="result-header">
                    <h2>📊 Scan Results</h2>
                    <span id="run-id"></span>
                </div>
                
                <div class="stats">
                    <div class="stat">
                        <div class="stat-value" id="stat-total">-</div>
                        <div class="stat-label">Total</div>
                    </div>
                    <div class="stat confident">
                        <div class="stat-value" id="stat-confident">-</div>
                        <div class="stat-label">Confident</div>
                    </div>
                    <div class="stat ambiguous">
                        <div class="stat-value" id="stat-ambiguous">-</div>
                        <div class="stat-label">Ambiguous</div>
                    </div>
                    <div class="stat blank">
                        <div class="stat-value" id="stat-blank">-</div>
                        <div class="stat-label">Blank</div>
                    </div>
                </div>
                
                <div class="links">
                    <a href="#" id="link-json" class="link-btn" target="_blank">
                        📄 View JSON
                    </a>
                    <a href="#" id="link-annotated" class="link-btn" target="_blank">
                        🖼️ View Annotated
                    </a>
                </div>
                
                <img id="annotated-preview" style="display: none;" alt="Annotated sheet preview">
                
                <details style="margin-top: 1rem;">
                    <summary style="cursor: pointer; color: var(--text-secondary);">
                        View Raw Answers
                    </summary>
                    <pre id="answers-json"></pre>
                </details>
            </div>
        </div>
        
        <div id="error-area" class="error" style="display: none;"></div>
    </div>
    
    <script>
        const resultArea = document.getElementById('result-area');
        const errorArea = document.getElementById('error-area');
        
        function showError(message) {
            errorArea.textContent = message;
            errorArea.style.display = 'block';
            resultArea.style.display = 'none';
        }
        
        function hideError() {
            errorArea.style.display = 'none';
        }
        
        function showResult(data) {
            hideError();
            resultArea.style.display = 'block';
            
            document.getElementById('run-id').textContent = data.run_id;
            document.getElementById('stat-total').textContent = data.statistics.total_questions;
            document.getElementById('stat-confident').textContent = data.statistics.confident;
            document.getElementById('stat-ambiguous').textContent = data.statistics.ambiguous;
            document.getElementById('stat-blank').textContent = data.statistics.blank;
            
            const jsonLink = '/runs/' + data.run_id + '/result.json';
            const annotatedLink = '/runs/' + data.run_id + '/annotated.png';
            
            document.getElementById('link-json').href = jsonLink;
            document.getElementById('link-annotated').href = annotatedLink;
            
            const preview = document.getElementById('annotated-preview');
            preview.src = annotatedLink;
            preview.style.display = 'block';
            
            const answersJson = document.getElementById('answers-json');
            answersJson.textContent = JSON.stringify(data.answers, null, 2);
        }
        
        document.getElementById('upload-form').addEventListener('submit', async (e) => {
            e.preventDefault();
            
            const fileInput = document.getElementById('file');
            const btn = document.getElementById('upload-btn');
            
            if (!fileInput.files[0]) {
                showError('Please select a file');
                return;
            }
            
            const formData = new FormData();
            formData.append('file', fileInput.files[0]);
            
            // YOLO always enabled
            formData.append('use_yolo', 'true');
            
            btn.disabled = true;
            btn.textContent = 'Scanning...';
            
            try {
                const response = await fetch('/scan', {
                    method: 'POST',
                    body: formData
                });
                
                const data = await response.json();
                
                if (!response.ok) {
                    throw new Error(data.detail || 'Scan failed');
                }
                
                showResult(data);
            } catch (error) {
                showError(error.message);
            } finally {
                btn.disabled = false;
                btn.textContent = 'Scan Sheet';
            }
        });
        
        document.getElementById('url-form').addEventListener('submit', async (e) => {
            e.preventDefault();
            
            const urlInput = document.getElementById('image_url');
            const btn = document.getElementById('url-btn');
            
            if (!urlInput.value) {
                showError('Please enter a URL');
                return;
            }
            
            btn.disabled = true;
            btn.textContent = 'Downloading...';
            
            try {
                const response = await fetch('/scan-url', {
                    method: 'POST',
                    headers: {
                        'Content-Type': 'application/json'
                    },
                    body: JSON.stringify({ image_url: urlInput.value })
                });
                
                const data = await response.json();
                
                if (!response.ok) {
                    throw new Error(data.detail || 'Scan failed');
                }
                
                showResult(data);
            } catch (error) {
                showError(error.message);
            } finally {
                btn.disabled = false;
                btn.textContent = 'Download & Scan';
            }
        });
        
        // CALIBRATION FUNCTIONS REMOVED - Using automatic YOLO scan only
    </script>
</body>
</html>
"""


# ============= API Endpoints =============

@app.get("/", response_class=HTMLResponse)
async def home():
    """Serve the minimal HTML UI."""
    return HTML_UI


@app.post("/scan")
async def scan_upload(
    file: UploadFile = File(...),
    template: Optional[str] = Form(None)
):
    """
    Scan an uploaded image or PDF file with YOLO detection.
    
    Args:
        file: Uploaded file (image or PDF)
        template: Optional template name to use
        
    Returns:
        JSON with scan results
    """
    # Validate file type
    content_type = file.content_type or ""
    if content_type not in ALLOWED_TYPES:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid file type: {content_type}. Allowed: {ALLOWED_TYPES}"
        )
    
    # Read file content
    content = await file.read()
    
    # Check file size
    if len(content) > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=400,
            detail=f"File too large. Max: {MAX_FILE_SIZE // (1024*1024)}MB"
        )
    
    # Convert PDF to image if needed
    if content_type == "application/pdf":
        try:
            content = convert_pdf_to_image(content)
        except Exception as e:
            raise HTTPException(
                status_code=400,
                detail=f"Failed to convert PDF: {str(e)}"
            )
    
    # Determine template
    template_path = DEFAULT_TEMPLATE
    if template:
        custom_template = CONFIG_DIR / "templates" / f"{template}.json"
        if custom_template.exists():
            template_path = custom_template
    
    # Scan the image with YOLO (always enabled)
    try:
        yolo_model_path = "C:/OMR_Test/omr_yolo_model/best.pt"
        
        result = scan_from_bytes(
            content, 
            str(template_path),
            use_llm=False,  # LLM disabled
            use_yolo=True,  # YOLO always enabled
            yolo_model_path=yolo_model_path
        )
        
        # Generate annotation
        annotate_result(result, str(template_path))
        
        return JSONResponse(content=result)
        
    except Exception as e:
        logger.exception("Scan failed")
        raise HTTPException(
            status_code=500,
            detail=f"Scan failed: {str(e)}"
        )


@app.post("/scan-url")
async def scan_from_url(request: ScanUrlRequest):
    """
    Download image from localhost URL and scan it.
    
    Args:
        request: Request with image_url (localhost only)
        
    Returns:
        JSON with scan results
    """
    # Download image (validates localhost internally)
    content = download_localhost_image(request.image_url)
    
    # Check if it's PDF
    if content[:4] == b'%PDF':
        try:
            content = convert_pdf_to_image(content)
        except Exception as e:
            raise HTTPException(
                status_code=400,
                detail=f"Failed to convert PDF: {str(e)}"
            )
    
    # Determine template
    template_path = DEFAULT_TEMPLATE
    if request.template:
        custom_template = CONFIG_DIR / "templates" / f"{request.template}.json"
        if custom_template.exists():
            template_path = custom_template
    
    # Scan the image
    try:
        result = scan_from_bytes(content, str(template_path))
        
        # Generate annotation
        annotate_result(result, str(template_path))
        
        return JSONResponse(content=result)
        
    except Exception as e:
        logger.exception("Scan failed")
        raise HTTPException(
            status_code=500,
            detail=f"Scan failed: {str(e)}"
        )


@app.get("/runs/{run_id}/result.json")
async def get_result_json(run_id: str):
    """Get scan result JSON for a run."""
    result_path = RUNS_DIR / run_id / "result.json"
    
    if not result_path.exists():
        raise HTTPException(status_code=404, detail="Run not found")
    
    with open(result_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    return JSONResponse(content=data)


@app.get("/runs/{run_id}/annotated.png")
async def get_annotated_image(run_id: str):
    """Get annotated image for a run."""
    image_path = RUNS_DIR / run_id / "annotated.png"
    
    if not image_path.exists():
        raise HTTPException(status_code=404, detail="Annotated image not found")
    
    return FileResponse(
        str(image_path),
        media_type="image/png",
        filename=f"{run_id}_annotated.png"
    )


@app.get("/runs/{run_id}/warped.png")
async def get_warped_image(run_id: str):
    """Get warped (aligned) image for a run."""
    image_path = RUNS_DIR / run_id / "warped.png"
    
    if not image_path.exists():
        raise HTTPException(status_code=404, detail="Warped image not found")
    
    return FileResponse(
        str(image_path),
        media_type="image/png",
        filename=f"{run_id}_warped.png"
    )


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "version": "1.0.0"
    }


@app.get("/templates")
async def list_templates():
    """List available templates."""
    templates = ["default"]
    
    templates_dir = CONFIG_DIR / "templates"
    if templates_dir.exists():
        for f in templates_dir.glob("*.json"):
            templates.append(f.stem)
    
    return {"templates": templates}


@app.post("/templates/preview")
async def preview_template(
    file: UploadFile = File(...),
    template: Optional[str] = Form(None)
):
    """
    Preview template overlay on an uploaded image.
    
    Returns the image with bubble grid overlay for debugging template alignment.
    """
    # Read and decode image
    content = await file.read()
    
    if len(content) > MAX_FILE_SIZE:
        raise HTTPException(status_code=400, detail="File too large")
    
    # Handle PDF
    content_type = file.content_type or ""
    if content_type == "application/pdf":
        content = convert_pdf_to_image(content)
    
    # Decode image
    nparr = np.frombuffer(content, np.uint8)
    image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    
    if image is None:
        raise HTTPException(status_code=400, detail="Could not decode image")
    
    # Load template
    template_path = DEFAULT_TEMPLATE
    if template:
        custom_template = CONFIG_DIR / "templates" / f"{template}.json"
        if custom_template.exists():
            template_path = custom_template
    
    with open(template_path, 'r') as f:
        template_config = json.load(f)
    
    # Import alignment module
    from omr_local.core.alignment import align_sheet
    
    warp_size = tuple(template_config.get("warp_size", [1700, 2200]))
    corner_config = template_config.get("corner_markers", {})
    
    # Align image
    warped, corners, status = align_sheet(
        image,
        target_size=warp_size,
        min_area=corner_config.get("min_area", 500),
        max_area=corner_config.get("max_area", 5000)
    )
    
    # Draw grid overlay
    grid = template_config["grid"]
    top_left = grid["top_left"]
    radius = grid["bubble_radius"]
    spacing_x = grid["spacing_x"]
    spacing_y = grid["spacing_y"]
    questions_per_col = grid.get("questions_per_column", 25)
    col_spacing = grid.get("column_spacing", 400)
    
    num_questions = template_config["questions"]
    num_choices = template_config["choices"]
    
    # Draw bubbles
    for q in range(num_questions):
        col = q // questions_per_col
        row = q % questions_per_col
        
        base_x = top_left[0] + col * col_spacing
        base_y = top_left[1] + row * spacing_y
        
        for c in range(num_choices):
            cx = base_x + c * spacing_x
            cy = base_y
            cv2.circle(warped, (cx, cy), radius, (0, 255, 0), 1)
        
        # Question number
        cv2.putText(warped, str(q+1), (base_x - 30, base_y + 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 0, 0), 1)
    
    # Draw corner markers if detected
    if corners is not None:
        for i, corner in enumerate(corners):
            cv2.circle(warped, (int(corner[0]), int(corner[1])), 10, (0, 0, 255), 2)
            cv2.putText(warped, str(i), (int(corner[0])+15, int(corner[1])),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
    
    # Encode as PNG
    _, buffer = cv2.imencode('.png', warped)
    
    from fastapi.responses import Response
    return Response(
        content=buffer.tobytes(),
        media_type="image/png",
        headers={
            "X-Alignment-Status": status,
            "X-Template": template_config.get("name", "unknown")
        }
    )


@app.get("/debug/write")
async def debug_write():
    """Debug write to runs dir."""
    test_file = RUNS_DIR / "debug_write_test.txt"
    with open(test_file, "w") as f:
        f.write("test content")
    return {
        "written_to": str(test_file),
        "exists": test_file.exists(),
        "runs_dir_content": [p.name for p in RUNS_DIR.iterdir()]
    }


@app.get("/debug/runs")
async def debug_runs(path: str = ""):
    """Debug static files path."""
    target = (RUNS_DIR / path).resolve()
    
    dirs = []
    if RUNS_DIR.exists():
        dirs = [d.name for d in RUNS_DIR.iterdir() if d.is_dir()]
        
    return {
        "runs_dir": str(RUNS_DIR),
        "directories": sorted(dirs),
        "target_resolved": str(target),
        "exists_check": target.exists() 
    }


@app.get("/ollama/status")
async def ollama_status():
    """Check Ollama availability and vision model status."""
    try:
        from omr_local.llm.ollama_client import check_ollama_status
        return check_ollama_status()
    except Exception as e:
        return {
            "available": False,
            "error": str(e)
        }




# CALIBRATION ENDPOINTS REMOVED - Using automatic YOLO scan only
# (All /calibrate/* endpoints have been removed to simplify the system)


# Run with: py -3.11 -m uvicorn omr_local.app.main:app --reload --port 1001
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=1001)


