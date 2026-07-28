from pathlib import Path

import pytest

from tumorseg.data.dataset import DatasetValidationError, DatasetValidator

CLASS_NAMES = ("no_tumor", "glioma", "meningioma", "pituitary", "space_occupying_lesion")


def _write_split(
    tmp_path: Path, images: dict[str, str], labels: dict[str, str]
) -> tuple[Path, Path]:
    images_dir = tmp_path / "images"
    labels_dir = tmp_path / "labels"
    images_dir.mkdir(parents=True)
    labels_dir.mkdir(parents=True)
    for name in images:
        (images_dir / name).write_bytes(b"\x00")
    for name, content in labels.items():
        (labels_dir / name).write_text(content, encoding="utf-8")
    return images_dir, labels_dir


@pytest.fixture
def validator() -> DatasetValidator:
    return DatasetValidator(num_classes=len(CLASS_NAMES), class_names=CLASS_NAMES)


def test_valid_split_passes(tmp_path, validator):
    images_dir, labels_dir = _write_split(
        tmp_path,
        images={"img1.jpg": "", "img2.jpg": ""},
        labels={"img1.txt": "1 0.5 0.5 0.2 0.2", "img2.txt": "0 0.5 0.5 0.1 0.1"},
    )
    report = validator.validate_split(images_dir, labels_dir)
    assert report.num_images == 2
    assert report.num_label_files == 2
    assert not report.has_errors


def test_out_of_range_class_id_raises(tmp_path, validator):
    images_dir, labels_dir = _write_split(
        tmp_path,
        images={"img1.jpg": ""},
        labels={"img1.txt": "99 0.5 0.5 0.2 0.2"},
    )
    with pytest.raises(DatasetValidationError, match="out of range"):
        validator.validate_split(images_dir, labels_dir)


def test_label_without_matching_image_raises(tmp_path, validator):
    images_dir, labels_dir = _write_split(
        tmp_path,
        images={},
        labels={"orphan.txt": "0 0.5 0.5 0.2 0.2"},
    )
    with pytest.raises(DatasetValidationError, match="no matching image"):
        validator.validate_split(images_dir, labels_dir)


def test_duplicate_label_line_is_a_warning_not_an_error(tmp_path, validator, caplog):
    images_dir, labels_dir = _write_split(
        tmp_path,
        images={"img1.jpg": ""},
        labels={"img1.txt": "0 0.5 0.5 0.2 0.2\n0 0.5 0.5 0.2 0.2"},
    )
    report = validator.validate_split(images_dir, labels_dir)
    assert not report.has_errors
    assert len(report.duplicate_lines) == 1


def test_mixed_box_and_segmentation_annotations_flagged(tmp_path, validator):
    images_dir, labels_dir = _write_split(
        tmp_path,
        images={"img1.jpg": ""},
        labels={"img1.txt": "0 0.1 0.1 0.2 0.2\n0 0.1 0.1 0.2 0.2 0.3 0.3 0.4 0.4"},
    )
    report = validator.validate_split(images_dir, labels_dir)
    assert len(report.mixed_annotation_files) == 1


def test_empty_labels_dir_raises(tmp_path, validator):
    images_dir = tmp_path / "images"
    labels_dir = tmp_path / "labels"
    images_dir.mkdir()
    labels_dir.mkdir()
    with pytest.raises(DatasetValidationError, match="No label files"):
        validator.validate_split(images_dir, labels_dir)


def test_num_classes_mismatch_raises():
    with pytest.raises(DatasetValidationError):
        DatasetValidator(num_classes=3, class_names=CLASS_NAMES)
