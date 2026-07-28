"""Verifies the optional heavy dependencies (ultralytics, sam2) fail with a
clear, actionable error rather than a bare ImportError traceback, in
environments where they aren't installed (e.g. this CI job, which only
installs the lightweight core dependencies).
"""

import pytest

from tumorseg.config import DetectorConfig, SegmenterConfig
from tumorseg.models.detector import YoloDetector
from tumorseg.models.segmenter import Sam2Segmenter


def test_yolo_detector_missing_ultralytics_gives_actionable_error():
    with pytest.raises(ImportError, match="ultralytics"):
        YoloDetector(DetectorConfig(), class_names=("a",))


def test_sam2_segmenter_missing_sam2_gives_actionable_error():
    with pytest.raises(ImportError, match="sam2"):
        Sam2Segmenter(SegmenterConfig())
