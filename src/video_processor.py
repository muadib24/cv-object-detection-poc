"""
Video processing pipeline with real-time object detection and simple
centroid-based tracking.

Supports file-based processing, webcam capture, and statistics collection.
"""

from __future__ import annotations

import logging
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np

from src.detector import Detection, ObjectDetector

logger = logging.getLogger(__name__)


# ======================================================================
# Centroid Tracker
# ======================================================================

@dataclass
class TrackedObject:
    object_id: int
    centroid: tuple[int, int]
    class_name: str
    disappeared: int = 0


class CentroidTracker:
    """Lightweight centroid-based multi-object tracker.

    Associates detections across frames by minimum Euclidean distance
    between centroids, with a configurable maximum distance gate.
    """

    def __init__(self, max_disappeared: int = 20, max_distance: float = 50.0) -> None:
        self._next_id = 0
        self.objects: OrderedDict[int, TrackedObject] = OrderedDict()
        self.max_disappeared = max_disappeared
        self.max_distance = max_distance

    def update(self, detections: list[Detection]) -> OrderedDict[int, TrackedObject]:
        """Update tracker state with new frame detections."""
        if not detections:
            for obj in list(self.objects.values()):
                obj.disappeared += 1
                if obj.disappeared > self.max_disappeared:
                    del self.objects[obj.object_id]
            return self.objects

        input_centroids = []
        input_classes = []
        for det in detections:
            x1, y1, x2, y2 = det.bbox
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            input_centroids.append((cx, cy))
            input_classes.append(det.class_name)

        if not self.objects:
            for centroid, cls in zip(input_centroids, input_classes):
                self._register(centroid, cls)
            return self.objects

        object_ids = list(self.objects.keys())
        object_centroids = [self.objects[oid].centroid for oid in object_ids]

        dist_matrix = self._compute_distances(object_centroids, input_centroids)

        rows = dist_matrix.min(axis=1).argsort()
        cols = dist_matrix.argmin(axis=1)[rows]

        used_rows: set[int] = set()
        used_cols: set[int] = set()

        for row, col in zip(rows, cols):
            if row in used_rows or col in used_cols:
                continue
            if dist_matrix[row, col] > self.max_distance:
                continue

            oid = object_ids[row]
            self.objects[oid].centroid = input_centroids[col]
            self.objects[oid].class_name = input_classes[col]
            self.objects[oid].disappeared = 0
            used_rows.add(row)
            used_cols.add(col)

        unused_rows = set(range(len(object_ids))) - used_rows
        unused_cols = set(range(len(input_centroids))) - used_cols

        for row in unused_rows:
            oid = object_ids[row]
            self.objects[oid].disappeared += 1
            if self.objects[oid].disappeared > self.max_disappeared:
                del self.objects[oid]

        for col in unused_cols:
            self._register(input_centroids[col], input_classes[col])

        return self.objects

    def _register(self, centroid: tuple[int, int], class_name: str) -> None:
        self.objects[self._next_id] = TrackedObject(
            object_id=self._next_id,
            centroid=centroid,
            class_name=class_name,
        )
        self._next_id += 1

    @staticmethod
    def _compute_distances(
        existing: list[tuple[int, int]],
        incoming: list[tuple[int, int]],
    ) -> np.ndarray:
        e = np.array(existing)
        i = np.array(incoming)
        return np.linalg.norm(e[:, np.newaxis] - i[np.newaxis, :], axis=2)


# ======================================================================
# Frame Statistics
# ======================================================================

@dataclass
class FrameStats:
    frame_index: int
    object_count: int
    avg_confidence: float
    class_counts: dict[str, int] = field(default_factory=dict)
    fps: float = 0.0


# ======================================================================
# Video Processor
# ======================================================================

class VideoProcessor:
    """End-to-end video pipeline with detection, tracking, and annotation.

    Parameters
    ----------
    detector : ObjectDetector
        Pre-configured detector instance.
    max_disappeared : int
        Frames before dropping a tracked object.
    max_distance : float
        Maximum centroid distance (px) for track association.
    """

    def __init__(
        self,
        detector: ObjectDetector,
        max_disappeared: int = 20,
        max_distance: float = 50.0,
    ) -> None:
        self.detector = detector
        self.tracker = CentroidTracker(max_disappeared, max_distance)
        self.stats: list[FrameStats] = []

    def process_video(
        self,
        source: str | Path,
        output_path: str | Path | None = None,
        show: bool = False,
        max_frames: int | None = None,
    ) -> list[FrameStats]:
        """Process a video file and optionally write annotated output.

        Parameters
        ----------
        source : path to video file
        output_path : if set, write annotated video here
        show : display frames in a window (press 'q' to quit)
        max_frames : stop after N frames (useful for testing)

        Returns
        -------
        list[FrameStats]  per-frame statistics
        """
        self.stats.clear()
        self.tracker = CentroidTracker(
            self.tracker.max_disappeared, self.tracker.max_distance,
        )

        cap = cv2.VideoCapture(str(source))
        if not cap.isOpened():
            raise IOError(f"Cannot open video source: {source}")

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

        writer = None
        if output_path:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(output_path), fourcc, src_fps, (width, height))

        try:
            for frame_idx, annotated, stat in self._frame_iterator(cap, max_frames):
                self.stats.append(stat)
                if writer:
                    writer.write(annotated)
                if show:
                    cv2.imshow("Detection", annotated)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
        finally:
            cap.release()
            if writer:
                writer.release()
            if show:
                cv2.destroyAllWindows()

        logger.info("Processed %d frames from %s", len(self.stats), source)
        return self.stats

    def process_webcam(
        self,
        camera_id: int = 0,
        output_path: str | Path | None = None,
    ) -> list[FrameStats]:
        """Capture from webcam with real-time detection overlay.

        Press ``q`` to stop.
        """
        return self.process_video(
            source=str(camera_id),
            output_path=output_path,
            show=True,
        )

    def summary(self) -> dict:
        """Aggregate statistics over all processed frames."""
        if not self.stats:
            return {"frames": 0}

        counts = [s.object_count for s in self.stats]
        confs = [s.avg_confidence for s in self.stats if s.avg_confidence > 0]
        fps_vals = [s.fps for s in self.stats if s.fps > 0]

        all_classes: dict[str, int] = {}
        for s in self.stats:
            for cls, cnt in s.class_counts.items():
                all_classes[cls] = all_classes.get(cls, 0) + cnt

        return {
            "frames": len(self.stats),
            "avg_objects_per_frame": float(np.mean(counts)),
            "max_objects_in_frame": int(np.max(counts)),
            "avg_confidence": float(np.mean(confs)) if confs else 0.0,
            "avg_fps": float(np.mean(fps_vals)) if fps_vals else 0.0,
            "class_totals": all_classes,
        }

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _frame_iterator(
        self, cap: cv2.VideoCapture, max_frames: int | None,
    ) -> Iterator[tuple[int, np.ndarray, FrameStats]]:
        """Yield (frame_index, annotated_frame, stats) for each frame."""
        frame_idx = 0
        prev_time = time.perf_counter()

        while cap.isOpened():
            if max_frames is not None and frame_idx >= max_frames:
                break

            ret, frame = cap.read()
            if not ret:
                break

            result = self.detector.detect(frame)
            tracked = self.tracker.update(result.detections)

            annotated = self.detector.draw_results(frame, result.detections)

            for obj in tracked.values():
                cx, cy = obj.centroid
                label = f"ID {obj.object_id}"
                cv2.putText(
                    annotated, label, (cx - 10, cy - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2,
                )
                cv2.circle(annotated, (cx, cy), 4, (0, 255, 0), -1)

            now = time.perf_counter()
            fps = 1.0 / max(now - prev_time, 1e-6)
            prev_time = now

            cv2.putText(
                annotated, f"FPS: {fps:.1f}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2,
            )

            class_counts: dict[str, int] = {}
            confidences: list[float] = []
            for det in result.detections:
                class_counts[det.class_name] = class_counts.get(det.class_name, 0) + 1
                confidences.append(det.confidence)

            stat = FrameStats(
                frame_index=frame_idx,
                object_count=len(result.detections),
                avg_confidence=float(np.mean(confidences)) if confidences else 0.0,
                class_counts=class_counts,
                fps=fps,
            )

            yield frame_idx, annotated, stat
            frame_idx += 1
