<p align="center">
  <h1 align="center">Object Detection & Classification PoC</h1>
  <p align="center">
    <strong>YOLOv8-based object detection with custom fine-tuning, REST API serving, and video processing</strong>
  </p>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/PyTorch-2.0+-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch">
  <img src="https://img.shields.io/badge/OpenCV-4.8+-5C3EE8?logo=opencv&logoColor=white" alt="OpenCV">
  <img src="https://img.shields.io/badge/YOLOv8-Ultralytics-00FFFF?logo=yolo&logoColor=white" alt="YOLOv8">
  <img src="https://img.shields.io/badge/FastAPI-0.100+-009688?logo=fastapi&logoColor=white" alt="FastAPI">
  <img src="https://img.shields.io/badge/Docker-Ready-2496ED?logo=docker&logoColor=white" alt="Docker">
  <img src="https://img.shields.io/badge/License-MIT-green.svg" alt="License">
</p>

---

## Overview

Production-ready Proof of Concept demonstrating end-to-end object detection and classification using **YOLOv8**. The project covers the full ML lifecycle — from exploratory analysis and model fine-tuning through to a containerized REST API and real-time video inference pipeline.

Built by **Javier Colladon** as a portfolio showcase for AI/ML consulting engagements in Computer Vision.

## Features

- **Pretrained & Fine-tuned Models** — Start with COCO-pretrained YOLOv8 and fine-tune on custom domains
- **REST API** — FastAPI endpoint for single and batch image inference with JSON response
- **Video Pipeline** — Frame-by-frame processing with simple centroid-based object tracking and FPS overlay
- **ONNX Export** — Convert trained models to ONNX for cross-platform deployment
- **Docker-ready** — Multi-stage Dockerfile for lean production images
- **Interactive Notebooks** — Step-by-step exploration and training workflows in Jupyter

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│                      Client Layer                       │
│  (cURL / Browser / Frontend / Video Feed / Webcam)      │
└──────────────────────┬──────────────────────────────────┘
                       │
                       ▼
┌─────────────────────────────────────────────────────────┐
│                   FastAPI Service                       │
│  POST /detect  ·  POST /detect/batch  ·  GET /health   │
└──────────────────────┬──────────────────────────────────┘
                       │
                       ▼
┌─────────────────────────────────────────────────────────┐
│                  ObjectDetector                         │
│  YOLOv8 / ONNX runtime  ·  NMS  ·  Confidence filter   │
└──────────────────────┬──────────────────────────────────┘
                       │
              ┌────────┴────────┐
              ▼                 ▼
     ┌──────────────┐  ┌──────────────────┐
     │ Image Input  │  │ Video Processor  │
     │ (single/     │  │ (file / webcam / │
     │  batch)      │  │  tracking)       │
     └──────────────┘  └──────────────────┘
```

## Project Structure

```
cv-object-detection-poc/
├── config/
│   └── model_config.yaml       # Model, dataset, training & API settings
├── notebooks/
│   ├── 01_exploration.ipynb    # Data exploration & pretrained inference
│   └── 02_fine_tuning.ipynb    # Custom fine-tuning & evaluation
├── src/
│   ├── detector.py             # ObjectDetector class (YOLO + ONNX)
│   ├── video_processor.py      # Video & webcam processing pipeline
│   └── api.py                  # FastAPI REST service
├── data/                       # Dataset root (not tracked)
│   ├── images/
│   └── labels/
├── models/                     # Saved weights (not tracked)
├── outputs/                    # Inference results (not tracked)
├── Dockerfile
├── requirements.txt
├── .gitignore
└── README.md
```

## Quick Start

### 1. Clone & Install

```bash
git clone https://github.com/jcolladon/cv-object-detection-poc.git
cd cv-object-detection-poc

python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux/macOS
source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Run Inference (CLI)

```python
from src.detector import ObjectDetector

detector = ObjectDetector(model_path="yolov8n.pt", confidence_threshold=0.4)

detections = detector.detect("path/to/image.jpg")
for det in detections:
    print(f"{det.class_name}: {det.confidence:.2f} @ {det.bbox}")
```

### 3. Launch API

```bash
uvicorn src.api:app --host 0.0.0.0 --port 8000 --reload
```

```bash
# Single image detection
curl -X POST http://localhost:8000/detect \
  -F "file=@test_image.jpg"

# Batch detection
curl -X POST http://localhost:8000/detect/batch \
  -F "files=@img1.jpg" \
  -F "files=@img2.jpg"
```

### 4. Process Video

```python
from src.video_processor import VideoProcessor
from src.detector import ObjectDetector

detector = ObjectDetector("yolov8n.pt")
processor = VideoProcessor(detector)

# Process video file
processor.process_video("input.mp4", output_path="output.mp4")

# Real-time webcam
processor.process_webcam()
```

### 5. Docker

```bash
docker build -t cv-detection-poc .
docker run -p 8000:8000 cv-detection-poc
```

## Notebooks

| Notebook | Description |
|----------|-------------|
| `01_exploration.ipynb` | Load pretrained YOLOv8, run inference on sample images, visualize bounding boxes, analyze class and confidence distributions |
| `02_fine_tuning.ipynb` | Configure custom dataset, fine-tune YOLOv8, evaluate mAP/precision/recall, compare models, export to ONNX |

## Results

> *Results below are from fine-tuning on a sample custom dataset. Replace with your own metrics.*

| Metric | Base Model | Fine-tuned |
|--------|-----------|------------|
| mAP@0.5 | 0.45 | **0.78** |
| mAP@0.5:0.95 | 0.28 | **0.54** |
| Precision | 0.62 | **0.84** |
| Recall | 0.51 | **0.76** |
| Inference (ms/img) | 8.2 | 8.5 |

## Configuration

All tunable parameters live in `config/model_config.yaml`:

```yaml
model:
  path: "yolov8n.pt"
  confidence_threshold: 0.4
  nms_threshold: 0.45
  device: "auto"          # auto | cpu | cuda | mps

training:
  epochs: 50
  batch_size: 16
  learning_rate: 0.001
```

## Tech Stack

| Category | Technology |
|----------|-----------|
| Detection | YOLOv8 (Ultralytics) |
| Deep Learning | PyTorch 2.0+ |
| Vision | OpenCV 4.8+ |
| API | FastAPI + Uvicorn |
| Serialization | ONNX Runtime |
| Containerization | Docker (multi-stage) |
| Notebooks | Jupyter |

## License

This project is licensed under the MIT License.

```
MIT License

Copyright (c) 2026 Javier Colladon

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
