"""Dataset validation for YOLO-format label directories.

The original notebook let Ultralytics silently drop a duplicate label and
auto-convert a mixed segment/box dataset with only a printed warning. That
kind of data-quality issue should fail loudly during a validation step
*before* a training run burns compute on it, not get discovered by reading
console output after the fact.
"""

from __future__ import annotations

import logging
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)


class DatasetValidationError(ValueError):
    """Raised when a dataset fails structural or label-quality checks."""


@dataclass(frozen=True)
class LabelRecord:
    """One parsed line of a YOLO label file."""

    image_stem: str
    label_path: Path
    class_id: int
    is_segmentation: bool
    raw: str


def _parse_label_file(label_path: Path) -> list[LabelRecord]:
    records: list[LabelRecord] = []
    text = label_path.read_text(encoding="utf-8").strip()
    if not text:
        return records

    for line in text.splitlines():
        parts = line.split()
        if len(parts) < 5:
            raise DatasetValidationError(
                f"Malformed label line in {label_path}: {line!r} "
                "(expected at least 5 whitespace-separated values)"
            )
        class_id = int(float(parts[0]))
        # box: class cx cy w h (5 values). segmentation: class x1 y1 x2 y2 ... (odd, >5 values)
        is_segmentation = len(parts) > 5
        records.append(
            LabelRecord(
                image_stem=label_path.stem,
                label_path=label_path,
                class_id=class_id,
                is_segmentation=is_segmentation,
                raw=line,
            )
        )
    return records


class DatasetValidator:
    """Validates a YOLO-format dataset split before it's used for training."""

    def __init__(self, num_classes: int, class_names: tuple[str, ...]):
        if num_classes != len(class_names):
            raise DatasetValidationError(
                f"num_classes ({num_classes}) does not match len(class_names) "
                f"({len(class_names)})"
            )
        self.num_classes = num_classes
        self.class_names = class_names

    def validate_split(self, images_dir: Path, labels_dir: Path) -> ValidationReport:
        if not images_dir.is_dir():
            raise DatasetValidationError(f"Images directory not found: {images_dir}")
        if not labels_dir.is_dir():
            raise DatasetValidationError(f"Labels directory not found: {labels_dir}")

        label_files = sorted(labels_dir.glob("*.txt"))
        if not label_files:
            raise DatasetValidationError(f"No label files found in {labels_dir}")

        all_records: list[LabelRecord] = []
        duplicate_lines: list[tuple[Path, str]] = []
        mixed_annotation_files: list[Path] = []
        out_of_range_classes: set[int] = set()

        for label_path in label_files:
            records = _parse_label_file(label_path)
            all_records.extend(records)

            seen: Counter[str] = Counter(r.raw for r in records)
            for raw, count in seen.items():
                if count > 1:
                    duplicate_lines.append((label_path, raw))

            annotation_types = {r.is_segmentation for r in records}
            if len(annotation_types) > 1:
                mixed_annotation_files.append(label_path)

            for r in records:
                if not (0 <= r.class_id < self.num_classes):
                    out_of_range_classes.add(r.class_id)

        image_stems = {p.stem for p in images_dir.iterdir() if p.is_file()}
        label_stems = {p.stem for p in label_files}
        images_without_labels = image_stems - label_stems
        labels_without_images = label_stems - image_stems

        report = ValidationReport(
            num_images=len(image_stems),
            num_label_files=len(label_files),
            class_distribution=Counter(r.class_id for r in all_records),
            duplicate_lines=duplicate_lines,
            mixed_annotation_files=mixed_annotation_files,
            out_of_range_classes=out_of_range_classes,
            images_without_labels=images_without_labels,
            labels_without_images=labels_without_images,
        )

        if report.has_errors:
            raise DatasetValidationError(report.format_errors())
        if report.has_warnings:
            logger.warning("Dataset validation warnings:\n%s", report.format_warnings())

        return report


@dataclass
class ValidationReport:
    num_images: int
    num_label_files: int
    class_distribution: Counter
    duplicate_lines: list[tuple[Path, str]]
    mixed_annotation_files: list[Path]
    out_of_range_classes: set[int]
    images_without_labels: set[str]
    labels_without_images: set[str]

    @property
    def has_errors(self) -> bool:
        return bool(self.out_of_range_classes) or bool(self.labels_without_images)

    @property
    def has_warnings(self) -> bool:
        return (
            bool(self.duplicate_lines)
            or bool(self.mixed_annotation_files)
            or bool(self.images_without_labels)
        )

    def format_errors(self) -> str:
        lines = []
        if self.out_of_range_classes:
            lines.append(
                f"Class IDs out of range for {self.num_label_files} classes: "
                f"{sorted(self.out_of_range_classes)}"
            )
        if self.labels_without_images:
            lines.append(f"{len(self.labels_without_images)} label file(s) have no matching image")
        return "\n".join(lines)

    def format_warnings(self) -> str:
        lines = []
        if self.duplicate_lines:
            lines.append(f"{len(self.duplicate_lines)} duplicate label line(s) found")
        if self.mixed_annotation_files:
            lines.append(
                f"{len(self.mixed_annotation_files)} file(s) mix box and segmentation "
                "annotations in the same file"
            )
        if self.images_without_labels:
            lines.append(f"{len(self.images_without_labels)} image(s) have no label file")
        return "\n".join(lines)
