"""Typed configuration objects loaded from YAML.

Every tunable (dataset paths, hyperparameters, model checkpoints) lives here
instead of being hardcoded inline in notebooks, so a run is fully described
by a single config file and can be diffed, versioned, and reproduced.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


class ConfigError(ValueError):
    """Raised when a config file is missing required fields or malformed."""


@dataclass(frozen=True)
class DetectorConfig:
    weights: str = "yolov8n.pt"
    image_size: int = 640
    confidence_threshold: float = 0.25
    iou_threshold: float = 0.45
    device: str = "auto"  # "auto" | "cpu" | "cuda" | "cuda:0" ...


@dataclass(frozen=True)
class SegmenterConfig:
    checkpoint: str = "sam2_hiera_small.pt"
    model_config: str = "sam2_hiera_s.yaml"
    device: str = "auto"
    multimask_output: bool = False


@dataclass(frozen=True)
class DataConfig:
    root: str = "data"
    train_split: str = "train"
    val_split: str = "valid"
    data_yaml: str = "data.yaml"
    class_names: tuple[str, ...] = (
        "no_tumor",
        "glioma",
        "meningioma",
        "pituitary",
        "space_occupying_lesion",
    )


@dataclass(frozen=True)
class TrainConfig:
    epochs: int = 100
    batch_size: int = 16
    image_size: int = 640
    device: str = "auto"
    project: str = "runs/detect"
    experiment_name: str = "tumor_yolo"
    seed: int = 42


@dataclass(frozen=True)
class PipelineConfig:
    """Root config combining data, detector, segmenter, and training settings."""

    data: DataConfig = field(default_factory=DataConfig)
    detector: DetectorConfig = field(default_factory=DetectorConfig)
    segmenter: SegmenterConfig = field(default_factory=SegmenterConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    @staticmethod
    def from_yaml(path: str | Path) -> PipelineConfig:
        path = Path(path)
        if not path.is_file():
            raise ConfigError(f"Config file not found: {path}")

        with path.open("r", encoding="utf-8") as fh:
            raw: dict[str, Any] = yaml.safe_load(fh) or {}

        try:
            data_cfg = DataConfig(**raw.get("data", {}))
            detector_cfg = DetectorConfig(**raw.get("detector", {}))
            segmenter_cfg = SegmenterConfig(**raw.get("segmenter", {}))
            train_cfg = TrainConfig(**raw.get("train", {}))
        except TypeError as exc:
            raise ConfigError(f"Invalid field in config {path}: {exc}") from exc

        return PipelineConfig(
            data=data_cfg, detector=detector_cfg, segmenter=segmenter_cfg, train=train_cfg
        )
