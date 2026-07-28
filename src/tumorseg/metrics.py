"""Mask-level evaluation metrics: IoU and Dice.

Kept dependency-free (pure NumPy) so they're trivial to unit test without
any model backend.
"""

from __future__ import annotations

import numpy as np


def iou(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    """Intersection-over-union between two boolean masks of the same shape."""
    if mask_a.shape != mask_b.shape:
        raise ValueError(f"Shape mismatch: {mask_a.shape} vs {mask_b.shape}")
    mask_a = mask_a.astype(bool)
    mask_b = mask_b.astype(bool)

    union = np.logical_or(mask_a, mask_b).sum()
    if union == 0:
        return 1.0  # both masks empty: trivially perfect agreement
    intersection = np.logical_and(mask_a, mask_b).sum()
    return float(intersection) / float(union)


def dice(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    """Dice/F1 coefficient between two boolean masks of the same shape."""
    if mask_a.shape != mask_b.shape:
        raise ValueError(f"Shape mismatch: {mask_a.shape} vs {mask_b.shape}")
    mask_a = mask_a.astype(bool)
    mask_b = mask_b.astype(bool)

    denom = mask_a.sum() + mask_b.sum()
    if denom == 0:
        return 1.0  # both masks empty: trivially perfect agreement
    intersection = np.logical_and(mask_a, mask_b).sum()
    return float(2 * intersection) / float(denom)
