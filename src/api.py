"""
FastAPI REST service for object detection inference.

Endpoints
---------
POST /detect          — single-image detection
POST /detect/batch    — multi-image detection
GET  /health          — liveness probe
GET  /model/info      — loaded model metadata
"""

from __future__ import annotations

import io
import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

import cv2
import numpy as np
import yaml
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from src.detector import ObjectDetector

logger = logging.getLogger(__name__)

CONFIG_PATH = Path("config/model_config.yaml")

_detector: ObjectDetector | None = None


def _load_config() -> dict:
    if CONFIG_PATH.exists():
        with open(CONFIG_PATH) as f:
            return yaml.safe_load(f)
    return {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the model once at startup, release on shutdown."""
    global _detector
    cfg = _load_config()
    model_cfg = cfg.get("model", {})
    _detector = ObjectDetector(
        model_path=model_cfg.get("path", "yolov8n.pt"),
        confidence_threshold=model_cfg.get("confidence_threshold", 0.4),
        nms_threshold=model_cfg.get("nms_threshold", 0.45),
        device=model_cfg.get("device", "auto"),
    )
    logger.info("Model loaded — API ready")
    yield
    _detector = None


app = FastAPI(
    title="CV Object Detection API",
    description="YOLOv8-powered object detection REST service",
    version="1.0.0",
    lifespan=lifespan,
)

cfg = _load_config()
api_cfg = cfg.get("api", {})

app.add_middleware(
    CORSMiddleware,
    allow_origins=api_cfg.get("cors_origins", ["*"]),
    allow_methods=["*"],
    allow_headers=["*"],
)


# ======================================================================
# Response schemas
# ======================================================================

class DetectionItem(BaseModel):
    bbox: list[int]
    class_name: str
    confidence: float
    class_id: int


class DetectResponse(BaseModel):
    detections: list[DetectionItem]
    count: int
    inference_ms: float


class BatchDetectResponse(BaseModel):
    results: list[DetectResponse]
    total_images: int
    total_inference_ms: float


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool


class ModelInfoResponse(BaseModel):
    model_path: str
    format: str
    device: str
    num_classes: int
    class_names: list[str]
    confidence_threshold: float
    nms_threshold: float


# ======================================================================
# Helpers
# ======================================================================

def _get_detector() -> ObjectDetector:
    if _detector is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    return _detector


async def _read_image(upload: UploadFile) -> np.ndarray:
    contents = await upload.read()
    if not contents:
        raise HTTPException(status_code=400, detail="Empty file upload")
    arr = np.frombuffer(contents, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(status_code=400, detail="Invalid image file")
    return img


# ======================================================================
# Endpoints
# ======================================================================

@app.post("/detect", response_model=DetectResponse)
async def detect_single(file: Annotated[UploadFile, File(description="Image file")]):
    """Run object detection on a single uploaded image."""
    detector = _get_detector()
    img = await _read_image(file)
    result = detector.detect(img)
    return DetectResponse(
        detections=[
            DetectionItem(
                bbox=list(d.bbox),
                class_name=d.class_name,
                confidence=round(d.confidence, 4),
                class_id=d.class_id,
            )
            for d in result.detections
        ],
        count=result.count,
        inference_ms=round(result.inference_ms, 2),
    )


@app.post("/detect/batch", response_model=BatchDetectResponse)
async def detect_batch(files: list[UploadFile] = File(..., description="Image files")):
    """Run object detection on multiple uploaded images."""
    if not files:
        raise HTTPException(status_code=400, detail="No files provided")

    detector = _get_detector()
    images = [await _read_image(f) for f in files]

    t0 = time.perf_counter()
    results = detector.detect_batch(images)
    total_ms = (time.perf_counter() - t0) * 1000

    responses = []
    for result in results:
        responses.append(DetectResponse(
            detections=[
                DetectionItem(
                    bbox=list(d.bbox),
                    class_name=d.class_name,
                    confidence=round(d.confidence, 4),
                    class_id=d.class_id,
                )
                for d in result.detections
            ],
            count=result.count,
            inference_ms=round(result.inference_ms, 2),
        ))

    return BatchDetectResponse(
        results=responses,
        total_images=len(files),
        total_inference_ms=round(total_ms, 2),
    )


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Liveness probe."""
    return HealthResponse(
        status="healthy",
        model_loaded=_detector is not None,
    )


@app.get("/model/info", response_model=ModelInfoResponse)
async def model_info():
    """Return metadata about the currently loaded model."""
    detector = _get_detector()
    info = detector.model_info()
    return ModelInfoResponse(**info)
