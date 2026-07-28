"""Mask refinement stage: turns YOLO boxes into SAM2 segmentation masks.

This is the step that was entirely missing from the original notebook —
YOLO produced boxes and nothing consumed them. `Sam2Segmenter` takes each
detected bounding box as a prompt into SAM2's predictor and returns a
per-detection binary mask.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from tumorseg.config import SegmenterConfig
from tumorseg.models.detector import BoundingBox

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SegmentationResult:
    box: BoundingBox
    mask: np.ndarray  # bool array, shape (H, W)
    score: float


class Segmenter(Protocol):
    """Anything that turns an image + box prompts into segmentation masks."""

    def segment(self, image: np.ndarray, boxes: list[BoundingBox]) -> list[SegmentationResult]: ...


class Sam2Segmenter:
    """SAM2-backed implementation of :class:`Segmenter`.

    Like `YoloDetector`, the SAM2 import and checkpoint load are deferred to
    construction time so importing this module doesn't require the
    (large, GPU-oriented) `sam2` package or its checkpoints.
    """

    def __init__(self, config: SegmenterConfig):
        try:
            from sam2.build_sam import build_sam2
            from sam2.sam2_image_predictor import SAM2ImagePredictor
        except ImportError as exc:  # pragma: no cover - exercised only without the dep
            raise ImportError(
                "sam2 is required for Sam2Segmenter. Install it from "
                "https://github.com/facebookresearch/sam2 and download a checkpoint "
                "(see docs/MODELS.md)."
            ) from exc

        self._config = config
        device = None if config.device == "auto" else config.device
        sam2_model = build_sam2(config.model_config, config.checkpoint, device=device)
        self._predictor = SAM2ImagePredictor(sam2_model)
        logger.info("Loaded SAM2 checkpoint from %s", config.checkpoint)

    def segment(self, image: np.ndarray, boxes: list[BoundingBox]) -> list[SegmentationResult]:
        if not boxes:
            return []

        self._predictor.set_image(image)
        results: list[SegmentationResult] = []
        for box in boxes:
            masks, scores, _ = self._predictor.predict(
                box=np.array(box.as_xyxy()),
                multimask_output=self._config.multimask_output,
            )
            best_idx = int(np.argmax(scores))
            results.append(
                SegmentationResult(
                    box=box,
                    mask=masks[best_idx].astype(bool),
                    score=float(scores[best_idx]),
                )
            )
        return results
