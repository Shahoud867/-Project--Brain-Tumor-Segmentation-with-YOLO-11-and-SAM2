import numpy as np
import pytest

from tumorseg.models.detector import BoundingBox, Detection
from tumorseg.models.segmenter import SegmentationResult
from tumorseg.pipeline import TumorSegmentationPipeline


class FakeDetector:
    def __init__(self, detections: list[Detection]):
        self._detections = detections

    def detect(self, image: np.ndarray) -> list[Detection]:
        return self._detections


class FakeSegmenter:
    def __init__(self, mask_shape: tuple[int, int]):
        self._mask_shape = mask_shape

    def segment(self, image, boxes) -> list[SegmentationResult]:
        return [
            SegmentationResult(box=box, mask=np.ones(self._mask_shape, dtype=bool), score=0.9)
            for box in boxes
        ]


def _detection(confidence: float, class_id: int = 1) -> Detection:
    return Detection(
        box=BoundingBox(10, 10, 50, 50),
        class_id=class_id,
        class_name="glioma",
        confidence=confidence,
    )


def test_pipeline_pairs_each_detection_with_a_mask():
    detections = [_detection(0.9), _detection(0.8, class_id=2)]
    pipeline = TumorSegmentationPipeline(FakeDetector(detections), FakeSegmenter((100, 100)))

    findings = pipeline.run(np.zeros((100, 100, 3), dtype=np.uint8))

    assert len(findings) == 2
    assert findings[0].detection is detections[0]
    assert findings[0].segmentation.mask.shape == (100, 100)


def test_pipeline_filters_by_min_confidence():
    detections = [_detection(0.9), _detection(0.1)]
    pipeline = TumorSegmentationPipeline(
        FakeDetector(detections), FakeSegmenter((100, 100)), min_confidence=0.5
    )

    findings = pipeline.run(np.zeros((100, 100, 3), dtype=np.uint8))

    assert len(findings) == 1
    assert findings[0].detection.confidence == 0.9


def test_pipeline_returns_empty_list_when_no_detections():
    pipeline = TumorSegmentationPipeline(FakeDetector([]), FakeSegmenter((100, 100)))
    assert pipeline.run(np.zeros((10, 10, 3), dtype=np.uint8)) == []


def test_pipeline_raises_on_segmenter_count_mismatch():
    class MismatchedSegmenter:
        def segment(self, image, boxes):
            return []  # wrong: should return one result per box

    detections = [_detection(0.9)]
    pipeline = TumorSegmentationPipeline(FakeDetector(detections), MismatchedSegmenter())

    with pytest.raises(RuntimeError, match="must correspond 1:1"):
        pipeline.run(np.zeros((10, 10, 3), dtype=np.uint8))


def test_bounding_box_rejects_degenerate_coordinates():
    with pytest.raises(ValueError):
        BoundingBox(10, 10, 10, 20)  # zero width
