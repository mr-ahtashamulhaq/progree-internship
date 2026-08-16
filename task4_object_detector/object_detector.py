"""OpenCV object detection and frame-by-frame tracking pipeline.

The detector uses Gaussian smoothing and adaptive thresholding to isolate
pixel-bounded objects.  It is deliberately dependency-light and does not
require downloading model weights; YOLO can be substituted at the ``detect``
boundary for a production deployment.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter
from typing import Iterable, Iterator

import cv2
import numpy as np


@dataclass
class Detection:
    """One contour-based object detection in image coordinates."""

    label: str
    bbox: tuple[int, int, int, int]
    centroid: tuple[int, int]
    area: float
    confidence: float
    track_id: int | None = None

    def to_dict(self) -> dict:
        payload = asdict(self)
        payload["bbox"] = list(self.bbox)
        payload["centroid"] = list(self.centroid)
        return payload


@dataclass
class FrameMetrics:
    """Frame-level inference and tracking metrics."""

    frame_index: int
    timestamp_ms: float
    processing_ms: float
    detection_count: int
    shape_counts: dict[str, int]
    tracked_ids: list[int]
    detections: list[Detection]

    def to_dict(self) -> dict:
        payload = asdict(self)
        payload["detections"] = [detection.to_dict() for detection in self.detections]
        return payload


class ShapeObjectDetector:
    """Detect and track simple foreground shapes with OpenCV."""

    def __init__(
        self,
        min_area: float = 250.0,
        max_area: float | None = None,
        gaussian_kernel: int = 5,
        adaptive_block_size: int = 31,
        adaptive_c: int = 7,
        max_match_distance: float = 90.0,
    ) -> None:
        if min_area <= 0:
            raise ValueError("min_area must be positive")
        if gaussian_kernel < 3 or gaussian_kernel % 2 == 0:
            raise ValueError("gaussian_kernel must be an odd integer >= 3")
        if adaptive_block_size < 3 or adaptive_block_size % 2 == 0:
            raise ValueError("adaptive_block_size must be an odd integer >= 3")
        self.min_area = min_area
        self.max_area = max_area
        self.gaussian_kernel = gaussian_kernel
        self.adaptive_block_size = adaptive_block_size
        self.adaptive_c = adaptive_c
        self.max_match_distance = max_match_distance
        self._tracks: dict[int, tuple[int, int]] = {}
        self._next_track_id = 1

    def preprocess(self, frame: np.ndarray) -> np.ndarray:
        """Apply grayscale conversion, Gaussian filtering, and adaptive thresholding."""

        if frame is None or frame.size == 0:
            raise ValueError("frame must be a non-empty image")
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        blurred = cv2.GaussianBlur(gray, (self.gaussian_kernel, self.gaussian_kernel), 0)
        return cv2.adaptiveThreshold(
            blurred,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            self.adaptive_block_size,
            self.adaptive_c,
        )

    @staticmethod
    def _classify(contour: np.ndarray, area: float) -> tuple[str, float]:
        perimeter = cv2.arcLength(contour, True)
        if perimeter == 0:
            return "unknown", 0.0
        approximation = cv2.approxPolyDP(contour, 0.04 * perimeter, True)
        circularity = float(4 * np.pi * area / (perimeter * perimeter))
        vertices = len(approximation)
        if vertices == 3:
            label = "triangle"
        elif vertices == 4:
            x, y, width, height = cv2.boundingRect(contour)
            label = "square" if 0.8 <= width / max(height, 1) <= 1.2 else "rectangle"
        elif circularity >= 0.72:
            label = "circle"
        elif vertices > 4:
            label = "polygon"
        else:
            label = "unknown"
        confidence = float(np.clip(0.45 + 0.55 * max(circularity, 0.0), 0.0, 1.0))
        return label, confidence

    def detect(self, frame: np.ndarray) -> list[Detection]:
        """Return contour detections that fall within the configured pixel bounds."""

        mask = self.preprocess(frame)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        detections: list[Detection] = []
        for contour in contours:
            area = float(cv2.contourArea(contour))
            if area < self.min_area or (self.max_area is not None and area > self.max_area):
                continue
            x, y, width, height = cv2.boundingRect(contour)
            moments = cv2.moments(contour)
            if moments["m00"]:
                centroid = (int(moments["m10"] / moments["m00"]), int(moments["m01"] / moments["m00"]))
            else:
                centroid = (x + width // 2, y + height // 2)
            label, confidence = self._classify(contour, area)
            detections.append(Detection(label, (x, y, width, height), centroid, area, confidence))
        detections.sort(key=lambda detection: (detection.centroid[1], detection.centroid[0]))
        return detections

    def track(self, detections: list[Detection]) -> list[Detection]:
        """Assign persistent IDs using greedy nearest-centroid matching."""

        unmatched_tracks = set(self._tracks)
        for detection in detections:
            best_id: int | None = None
            best_distance = self.max_match_distance
            for track_id in unmatched_tracks:
                previous = self._tracks[track_id]
                distance = float(np.linalg.norm(np.subtract(detection.centroid, previous)))
                if distance < best_distance:
                    best_id, best_distance = track_id, distance
            if best_id is None:
                best_id = self._next_track_id
                self._next_track_id += 1
            else:
                unmatched_tracks.remove(best_id)
            detection.track_id = best_id
            self._tracks[best_id] = detection.centroid
        return detections

    @staticmethod
    def draw_overlay(frame: np.ndarray, detections: list[Detection], frame_index: int) -> np.ndarray:
        """Draw boxes, labels, IDs, and a live shape-count vector on a copy."""

        output = frame.copy()
        counts = Counter(detection.label for detection in detections)
        count_vector = ", ".join(f"{label}={count}" for label, count in sorted(counts.items())) or "none"
        cv2.putText(output, f"frame={frame_index} | objects={len(detections)}", (12, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (20, 20, 20), 2, cv2.LINE_AA)
        cv2.putText(output, f"shape vector: {count_vector}", (12, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (20, 20, 20), 2, cv2.LINE_AA)
        palette = {"circle": (255, 80, 40), "triangle": (40, 160, 40), "square": (40, 80, 220), "rectangle": (180, 70, 180), "polygon": (40, 150, 200), "unknown": (80, 80, 80)}
        for detection in detections:
            x, y, width, height = detection.bbox
            color = palette.get(detection.label, (80, 80, 80))
            cv2.rectangle(output, (x, y), (x + width, y + height), color, 2)
            label = f"{detection.label} #{detection.track_id} {detection.confidence:.2f}"
            cv2.putText(output, label, (x, max(16, y - 7)), cv2.FONT_HERSHEY_SIMPLEX, 0.48, color, 2, cv2.LINE_AA)
        return output

    def process_frames(
        self,
        frames: Iterable[np.ndarray],
        output_path: str | Path | None = None,
        fps: float = 10.0,
        max_frames: int | None = None,
    ) -> tuple[list[FrameMetrics], Path | None]:
        """Process an iterable of BGR frames and optionally save an annotated video."""

        metrics: list[FrameMetrics] = []
        writer: cv2.VideoWriter | None = None
        saved_path = Path(output_path) if output_path is not None else None
        for index, frame in enumerate(frames):
            if max_frames is not None and index >= max_frames:
                break
            if writer is None and saved_path is not None:
                saved_path.parent.mkdir(parents=True, exist_ok=True)
                height, width = frame.shape[:2]
                writer = cv2.VideoWriter(str(saved_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
                if not writer.isOpened():
                    raise RuntimeError(f"could not open video writer for {saved_path}")
            began = perf_counter()
            detections = self.track(self.detect(frame))
            processing_ms = (perf_counter() - began) * 1000
            counts = dict(sorted(Counter(detection.label for detection in detections).items()))
            item = FrameMetrics(index, index * 1000 / fps, processing_ms, len(detections), counts, [d.track_id for d in detections if d.track_id is not None], detections)
            metrics.append(item)
            if writer is not None:
                writer.write(self.draw_overlay(frame, detections, index))
        if writer is not None:
            writer.release()
        return metrics, saved_path if saved_path and saved_path.exists() else None

    def process_video(
        self,
        input_path: str | int,
        output_path: str | Path | None = None,
        max_frames: int | None = None,
    ) -> tuple[list[FrameMetrics], Path | None]:
        """Process a webcam index or a video file without displaying GUI windows."""

        capture = cv2.VideoCapture(input_path)
        if not capture.isOpened():
            raise RuntimeError(f"could not open video source: {input_path}")
        fps = capture.get(cv2.CAP_PROP_FPS) or 10.0

        def frames() -> Iterator[np.ndarray]:
            try:
                while True:
                    ok, frame = capture.read()
                    if not ok:
                        break
                    yield frame
            finally:
                capture.release()

        return self.process_frames(frames(), output_path=output_path, fps=fps, max_frames=max_frames)


def synthetic_frames(frame_count: int = 24, width: int = 640, height: int = 360) -> Iterator[np.ndarray]:
    """Generate a deterministic moving-shapes stream for demos and tests."""

    for index in range(frame_count):
        frame = np.full((height, width, 3), 245, dtype=np.uint8)
        circle_center = (120 + index * 5, 110)
        cv2.circle(frame, circle_center, 34, (40, 40, 40), -1)
        rectangle_x = 340 + index * 2
        cv2.rectangle(frame, (rectangle_x, 65), (rectangle_x + 74, 130), (30, 30, 30), -1)
        triangle = np.array([[175, 265], [215, 190], [255, 265]], dtype=np.int32)
        cv2.fillPoly(frame, [triangle], (30, 30, 30))
        yield frame


def summarize_metrics(metrics: Iterable[FrameMetrics]) -> dict:
    """Aggregate frame-by-frame inference metrics into a JSON-ready summary."""

    values = list(metrics)
    if not values:
        return {"frames": 0, "mean_processing_ms": 0.0, "mean_detection_count": 0.0, "unique_track_ids": 0}
    counts = [item.detection_count for item in values]
    track_ids = {track_id for item in values for track_id in item.tracked_ids}
    return {
        "frames": len(values),
        "mean_processing_ms": float(np.mean([item.processing_ms for item in values])),
        "p95_processing_ms": float(np.percentile([item.processing_ms for item in values], 95)),
        "mean_detection_count": float(np.mean(counts)),
        "min_detection_count": min(counts),
        "max_detection_count": max(counts),
        "unique_track_ids": len(track_ids),
        "shape_totals": dict(sum((Counter(item.shape_counts) for item in values), Counter())),
    }
