"""End-to-end tumor detection + segmentation pipeline.

This is the piece the original repository's name promised but never
implemented: YOLO detects candidate tumor regions, and each detected box is
passed as a prompt into SAM2 to produce a precise segmentation mask.

`TumorSegmentationPipeline` takes its `Detector` and `Segmenter` through the
constructor rather than constructing them itself, so pipeline logic (box
filtering, packaging results) can be unit-tested with lightweight fakes
instead of real YOLO/SAM2 models.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np

from tumorseg.models.detector import Detection, Detector
from tumorseg.models.segmenter import SegmentationResult, Segmenter

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TumorFinding:
    """A single detected-and-segmented tumor region."""

    detection: Detection
    segmentation: SegmentationResult


class TumorSegmentationPipeline:
    """Orchestrates detection followed by mask refinement."""

    def __init__(
        self,
        detector: Detector,
        segmenter: Segmenter,
        *,
        min_confidence: float = 0.0,
    ):
        self._detector = detector
        self._segmenter = segmenter
        self._min_confidence = min_confidence

    def run(self, image: np.ndarray) -> list[TumorFinding]:
        detections = [
            d for d in self._detector.detect(image) if d.confidence >= self._min_confidence
        ]
        if not detections:
            logger.info("No detections above confidence threshold %.2f", self._min_confidence)
            return []

        boxes = [d.box for d in detections]
        segmentations = self._segmenter.segment(image, boxes)

        if len(segmentations) != len(detections):
            raise RuntimeError(
                f"Segmenter returned {len(segmentations)} masks for "
                f"{len(detections)} detections; these must correspond 1:1."
            )

        return [
            TumorFinding(detection=det, segmentation=seg)
            for det, seg in zip(detections, segmentations, strict=False)
        ]
