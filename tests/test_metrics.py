import numpy as np
import pytest

from tumorseg.metrics import dice, iou


def _mask(rows: list[list[int]]) -> np.ndarray:
    return np.array(rows, dtype=bool)


def test_iou_identical_masks_is_one():
    m = _mask([[1, 1], [0, 0]])
    assert iou(m, m) == pytest.approx(1.0)


def test_iou_disjoint_masks_is_zero():
    a = _mask([[1, 0], [0, 0]])
    b = _mask([[0, 1], [0, 0]])
    assert iou(a, b) == pytest.approx(0.0)


def test_iou_partial_overlap():
    a = _mask([[1, 1], [0, 0]])
    b = _mask([[1, 0], [0, 0]])
    # intersection = 1, union = 2
    assert iou(a, b) == pytest.approx(0.5)


def test_iou_both_empty_is_trivially_perfect():
    empty = _mask([[0, 0], [0, 0]])
    assert iou(empty, empty) == pytest.approx(1.0)


def test_iou_shape_mismatch_raises():
    a = _mask([[1, 0]])
    b = _mask([[1, 0], [0, 1]])
    with pytest.raises(ValueError):
        iou(a, b)


def test_dice_identical_masks_is_one():
    m = _mask([[1, 1], [1, 0]])
    assert dice(m, m) == pytest.approx(1.0)


def test_dice_partial_overlap():
    a = _mask([[1, 1], [0, 0]])
    b = _mask([[1, 0], [0, 0]])
    # 2 * intersection(1) / (2 + 1) = 2/3
    assert dice(a, b) == pytest.approx(2 / 3)


def test_dice_both_empty_is_trivially_perfect():
    empty = _mask([[0, 0]])
    assert dice(empty, empty) == pytest.approx(1.0)
