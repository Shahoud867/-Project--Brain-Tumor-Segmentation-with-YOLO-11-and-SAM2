from pathlib import Path

import pytest

from tumorseg.config import ConfigError, PipelineConfig


def test_from_yaml_loads_defaults_repo_config(tmp_path: Path):
    config_path = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"
    config = PipelineConfig.from_yaml(config_path)

    assert config.detector.weights == "yolov8n.pt"
    assert len(config.data.class_names) == 5
    assert config.train.epochs == 100


def test_from_yaml_missing_file_raises(tmp_path: Path):
    with pytest.raises(ConfigError):
        PipelineConfig.from_yaml(tmp_path / "does_not_exist.yaml")


def test_from_yaml_partial_override(tmp_path: Path):
    config_file = tmp_path / "custom.yaml"
    config_file.write_text(
        """
detector:
  weights: yolov8s.pt
  confidence_threshold: 0.5
""".strip(),
        encoding="utf-8",
    )
    config = PipelineConfig.from_yaml(config_file)

    assert config.detector.weights == "yolov8s.pt"
    assert config.detector.confidence_threshold == 0.5
    # unspecified fields fall back to defaults
    assert config.detector.image_size == 640
    assert config.train.epochs == 100


def test_from_yaml_invalid_field_raises(tmp_path: Path):
    config_file = tmp_path / "bad.yaml"
    config_file.write_text("detector:\n  nonexistent_field: 1\n", encoding="utf-8")

    with pytest.raises(ConfigError):
        PipelineConfig.from_yaml(config_file)
