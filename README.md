# OMR Local - YOLO-Powered Bubble Detection

**Local-first Optical Mark Recognition** — A Python-based OMR module powered by YOLOv8 for accurate bubble detection. Features FastAPI backend and minimal web UI.

## ✨ Features

- 🚀 **YOLO Detection** — Trained YOLOv8 model for accurate bubble detection
- 📤 **Upload Image/PDF** — Via web UI or API
- � **Automatic Processing** — No manual calibration needed
- 📊 **Annotated Output** — Visual overlay with detection boxes
- ⚙️ **Configurable Templates** — Support for different sheet layouts

## 🎯 YOLO Model

The system uses a custom-trained YOLOv8 model for bubble detection. The model was trained on the OMR Bubble Detection dataset.

### Training Dataset

**Kaggle Dataset:** [YOLO OMR Dataset](https://www.kaggle.com/datasets/nghaanv/yolo-omr-dataset)

This dataset contains labeled OMR bubble images in COCO format, suitable for training object detection models.

### Training on Google Colab

We provide a Colab notebook for training the YOLO model. See `colab_yolo_training.ipynb` for:

1. **GPU Setup** — Uses Colab's L4/T4 GPU
2. **Dataset Download** — From Kaggle API
3. **COCO to YOLO Conversion** — Automatic format conversion
4. **Model Training** — YOLOv8n fine-tuning
5. **Model Export** — Download trained `best.pt`

## 🚀 Quick Start

### Requirements

- Python 3.11+ (recommended)
- pip packages: see `requirements.txt`

### Installation

```bash
# Clone repository
git clone https://github.com/YOUR_USERNAME/OMR_Test.git
cd OMR_Test

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
# or
.\venv\Scripts\activate  # Windows

# Install dependencies
pip install -r requirements.txt
```

### Start Server

```bash
# Windows
py -3.11 -m uvicorn omr_local.app.main:app --reload --port 1001

# Linux/Mac
python -m uvicorn omr_local.app.main:app --reload --port 1001
```

### Open Browser

Navigate to: **http://localhost:1001**

## 📡 API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | Web UI |
| `/scan` | POST | Upload and scan image/PDF |
| `/scan-url` | POST | Download from localhost URL and scan |
| `/runs/{run_id}/result.json` | GET | Get scan results |
| `/runs/{run_id}/annotated.png` | GET | Get annotated image |
| `/templates` | GET | List available templates |
| `/health` | GET | Health check |

## 💻 Usage Examples

### Upload Image via API

```bash
curl -X POST http://localhost:1001/scan -F "file=@sheet.png"
```

### Python Example

```python
import requests

with open("sheet.png", "rb") as f:
    response = requests.post(
        "http://localhost:1001/scan",
        files={"file": ("sheet.png", f, "image/png")}
    )
    result = response.json()
    print(f"Detected answers: {result['answers']}")
```

## 📁 Project Structure

```
OMR_Test/
├── omr_local/
│   ├── app/main.py          # FastAPI application + Web UI
│   ├── core/
│   │   ├── alignment.py     # Perspective transform
│   │   ├── omr.py           # Bubble detection (YOLO integration)
│   │   ├── annotate.py      # Result overlay
│   │   ├── calibrate.py     # Grid calibration
│   │   └── yolo_detector.py # YOLO model wrapper
│   ├── llm/ollama_client.py # Ollama integration (optional)
│   ├── config/
│   │   ├── template_default.json
│   │   └── templates/       # Custom templates
│   └── tests/               # Unit tests
├── omr_yolo_model/
│   └── best.pt              # Trained YOLO model
├── scripts/
│   ├── train_yolo.py        # Training utilities
│   ├── convert_coco_to_yolo.py  # Format conversion
│   └── download_dataset.py  # Dataset download
├── colab_yolo_training.ipynb  # Colab training notebook
├── requirements.txt
└── README.md
```

## ⚙️ Template Configuration

Templates define the bubble grid layout. Default: `omr_local/config/template_default.json`

```json
{
  "name": "my_template",
  "questions": 50,
  "choices": 5,
  "choice_labels": ["A", "B", "C", "D", "E"],
  "grid": {
    "top_left": [100, 300],
    "bubble_radius": 15,
    "spacing_x": 40,
    "spacing_y": 40
  },
  "thresholds": {
    "blank": 0.15,
    "filled": 0.45
  }
}
```

## 🔧 Training Your Own Model

1. **Download Dataset**
   ```bash
   # Via Kaggle CLI
   kaggle datasets download -d nghaanv/yolo-omr-dataset
   ```

2. **Convert to YOLO Format**
   ```bash
   python scripts/convert_coco_to_yolo.py
   ```

3. **Train Model**
   Use `colab_yolo_training.ipynb` on Google Colab, or locally:
   ```bash
   python scripts/train_yolo.py train --data data.yaml --epochs 100
   ```

4. **Place Model**
   Copy `best.pt` to `omr_yolo_model/` directory.

## � Troubleshooting

| Problem | Solution |
|---------|----------|
| All BLANK | Check image quality, adjust thresholds |
| Wrong bubbles | Adjust template `grid.top_left` coordinates |
| Low detection | Lower YOLO confidence threshold in `omr.py` |

## 📄 License

MIT License

---

**Server URL:** http://localhost:1001
