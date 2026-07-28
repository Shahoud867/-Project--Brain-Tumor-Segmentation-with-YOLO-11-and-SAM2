"""Tumor detection stage: locates candidate regions with a YOLO model.

`Detector` is a `Protocol` rather than a base class so the pipeline can be
unit-tested against a lightweight fake without importing/loading Ultralytics
or any GPU weights.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from tumorseg.config import DetectorConfig

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class BoundingBox:
    """Axis-aligned box in absolute pixel coordinates, (x1, y1) top-left."""

    x1: float
    y1: float
    x2: float
    y2: float

    def __post_init__(self) -> None:
        if self.x2 <= self.x1 or self.y2 <= self.y1:
            raise ValueError(f"Invalid box coordinates: {self}")

    def as_xyxy(self) -> tuple[float, float, float, float]:
        return (self.x1, self.y1, self.x2, self.y2)

    def area(self) -> float:
        return (self.x2 - self.x1) * (self.y2 - self.y1)


@dataclass(frozen=True)
class Detection:
    box: BoundingBox
    class_id: int
    class_name: str
    confidence: float


class Detector(Protocol):
    """Anything that turns an image into a list of tumor detections."""

    def detect(self, image: np.ndarray) -> list[Detection]: ...


class YoloDetector:
    """Ultralytics YOLO-backed implementation of :class:`Detector`.

    The Ultralytics import is deferred to construction time (not module import
    time) so the rest of the package — and its tests — don't require the
    dependency or a downloaded checkpoint just to be imported.
    """

    def __init__(self, config: DetectorConfig, class_names: tuple[str, ...]):
        try:
            from ultralytics import YOLO
        except ImportError as exc:  # pragma: no cover - exercised only without the dep
            raise ImportError(
                "ultralytics is required for YoloDetector. Install it with "
                "`pip install ultralytics`."
            ) from exc

        self._config = config
        self._class_names = class_names
        self._model = YOLO(config.weights)
        logger.info("Loaded YOLO weights from %s", config.weights)

    def detect(self, image: np.ndarray) -> list[Detection]:
        results = self._model.predict(
            source=image,
            imgsz=self._config.image_size,
            conf=self._config.confidence_threshold,
            iou=self._config.iou_threshold,
            device=None if self._config.device == "auto" else self._config.device,
            verbose=False,
        )

        detections: list[Detection] = []
        for result in results:
            boxes = result.boxes
            if boxes is None:
                continue
            for xyxy, conf, cls in zip(
                boxes.xyxy.tolist(), boxes.conf.tolist(), boxes.cls.tolist(), strict=False
            ):
                class_id = int(cls)
                detections.append(
                    Detection(
                        box=BoundingBox(*xyxy),
                        class_id=class_id,
                        class_name=(
                            self._class_names[class_id]
                            if class_id < len(self._class_names)
                            else f"class_{class_id}"
                        ),
                        confidence=float(conf),
                    )
                )
        return detections
