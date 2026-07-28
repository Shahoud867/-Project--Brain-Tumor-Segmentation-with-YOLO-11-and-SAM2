"""Rendering detected boxes and segmentation masks onto an image for review."""

from __future__ import annotations

import numpy as np

from tumorseg.pipeline import TumorFinding

_PALETTE = [
    (66, 133, 244),
    (219, 68, 55),
    (244, 180, 0),
    (15, 157, 88),
    (171, 71, 188),
]


def overlay_findings(
    image: np.ndarray, findings: list[TumorFinding], alpha: float = 0.45
) -> np.ndarray:
    """Return a copy of `image` (RGB, uint8) with boxes and masks drawn on top."""
    import cv2  # deferred: keeps metrics/pipeline importable without opencv installed

    canvas = image.copy()
    overlay = image.copy()

    for finding in findings:
        color = _PALETTE[finding.detection.class_id % len(_PALETTE)]
        overlay[finding.segmentation.mask] = color

        box = finding.detection.box
        cv2.rectangle(
            canvas,
            (int(box.x1), int(box.y1)),
            (int(box.x2), int(box.y2)),
            color,
            2,
        )
        label = f"{finding.detection.class_name} {finding.detection.confidence:.2f}"
        cv2.putText(
            canvas,
            label,
            (int(box.x1), max(0, int(box.y1) - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            1,
            cv2.LINE_AA,
        )

    return cv2.addWeighted(overlay, alpha, canvas, 1 - alpha, 0)
