"""
Object Detection module wrapping YOLOv8 and ONNX Runtime inference.

Provides a unified interface for loading models, running detection on single
or batched images, and rendering annotated results.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence, Union

import cv2
import numpy as np
import torch
from PIL import Image
from ultralytics import YOLO

logger = logging.getLogger(__name__)

ImageLike = Union[str, Path, np.ndarray, Image.Image]

# Consistent colour palette for up to 80 COCO classes
_PALETTE = np.random.default_rng(42).integers(60, 255, size=(80, 3)).tolist()


@dataclass(frozen=True)
class Detection:
    """Single detection result."""
    bbox: tuple[int, int, int, int]  # x1, y1, x2, y2
    class_name: str
    confidence: float
    class_id: int = 0


@dataclass
class DetectionResult:
    """Aggregated results for one image."""
    detections: list[Detection] = field(default_factory=list)
    inference_ms: float = 0.0

    @property
    def count(self) -> int:
        return len(self.detections)


class ObjectDetector:
    """High-level object detector supporting YOLOv8 (.pt) and ONNX (.onnx) models.

    Parameters
    ----------
    model_path : str | Path
        Path to a YOLOv8 .pt checkpoint or an exported .onnx file.
    confidence_threshold : float
        Minimum confidence to keep a detection.
    nms_threshold : float
        IoU threshold for Non-Maximum Suppression.
    device : str
        Compute device — ``"auto"``, ``"cpu"``, ``"cuda"``, or ``"mps"``.
    """

    def __init__(
        self,
        model_path: str | Path = "yolov8n.pt",
        confidence_threshold: float = 0.4,
        nms_threshold: float = 0.45,
        device: str = "auto",
    ) -> None:
        self.model_path = Path(model_path)
        self.confidence_threshold = confidence_threshold
        self.nms_threshold = nms_threshold
        self.device = self._resolve_device(device)

        logger.info("Loading model %s on %s", self.model_path, self.device)
        self.model = YOLO(str(self.model_path))
        self.model.to(self.device)
        self.class_names: dict[int, str] = self.model.names  # type: ignore[assignment]

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def detect(self, image: ImageLike) -> DetectionResult:
        """Run detection on a single image.

        Parameters
        ----------
        image : str | Path | np.ndarray | PIL.Image.Image
            Input image — file path, NumPy BGR array, or PIL image.

        Returns
        -------
        DetectionResult
            Bounding boxes, class names, and confidences.
        """
        img = self._load_image(image)
        results = self.model.predict(
            source=img,
            conf=self.confidence_threshold,
            iou=self.nms_threshold,
            device=self.device,
            verbose=False,
        )
        return self._parse_results(results[0])

    def detect_batch(self, images: Sequence[ImageLike]) -> list[DetectionResult]:
        """Run detection on a batch of images.

        Parameters
        ----------
        images : sequence of image-like inputs
            Each element can be a path, array, or PIL image.

        Returns
        -------
        list[DetectionResult]
        """
        loaded = [self._load_image(img) for img in images]
        results = self.model.predict(
            source=loaded,
            conf=self.confidence_threshold,
            iou=self.nms_threshold,
            device=self.device,
            verbose=False,
        )
        return [self._parse_results(r) for r in results]

    def draw_results(
        self,
        image: ImageLike,
        detections: list[Detection] | None = None,
        line_width: int = 2,
        font_scale: float = 0.6,
    ) -> np.ndarray:
        """Annotate an image with detection boxes and labels.

        If *detections* is ``None``, inference is run first.

        Returns
        -------
        np.ndarray
            BGR image with overlaid bounding boxes.
        """
        img = self._load_image(image)
        if detections is None:
            detections = self.detect(img).detections

        canvas = img.copy()
        for det in detections:
            x1, y1, x2, y2 = det.bbox
            colour = _PALETTE[det.class_id % len(_PALETTE)]
            cv2.rectangle(canvas, (x1, y1), (x2, y2), colour, line_width)

            label = f"{det.class_name} {det.confidence:.0%}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
            cv2.rectangle(canvas, (x1, y1 - th - 8), (x1 + tw + 4, y1), colour, -1)
            cv2.putText(
                canvas, label, (x1 + 2, y1 - 4),
                cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), 1, cv2.LINE_AA,
            )
        return canvas

    def model_info(self) -> dict:
        """Return metadata about the loaded model."""
        return {
            "model_path": str(self.model_path),
            "format": self.model_path.suffix,
            "device": str(self.device),
            "num_classes": len(self.class_names),
            "class_names": list(self.class_names.values()),
            "confidence_threshold": self.confidence_threshold,
            "nms_threshold": self.nms_threshold,
        }

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _resolve_device(device: str) -> str:
        if device == "auto":
            if torch.cuda.is_available():
                return "cuda"
            if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                return "mps"
            return "cpu"
        return device

    @staticmethod
    def _load_image(image: ImageLike) -> np.ndarray:
        """Normalise any supported input into a BGR NumPy array."""
        if isinstance(image, (str, Path)):
            img = cv2.imread(str(image))
            if img is None:
                raise FileNotFoundError(f"Cannot read image: {image}")
            return img
        if isinstance(image, Image.Image):
            return cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
        if isinstance(image, np.ndarray):
            return image
        raise TypeError(f"Unsupported image type: {type(image)}")

    def _parse_results(self, result) -> DetectionResult:
        """Convert Ultralytics result object to DetectionResult."""
        detections: list[Detection] = []
        boxes = result.boxes
        if boxes is not None and len(boxes):
            for box in boxes:
                xyxy = box.xyxy[0].cpu().numpy().astype(int)
                conf = float(box.conf[0].cpu().numpy())
                cls_id = int(box.cls[0].cpu().numpy())
                detections.append(Detection(
                    bbox=(int(xyxy[0]), int(xyxy[1]), int(xyxy[2]), int(xyxy[3])),
                    class_name=self.class_names.get(cls_id, str(cls_id)),
                    confidence=conf,
                    class_id=cls_id,
                ))
        speed = result.speed
        inference_ms = speed.get("inference", 0.0) if speed else 0.0
        return DetectionResult(detections=detections, inference_ms=inference_ms)
