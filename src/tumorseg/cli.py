"""Command-line entry points: `tumorseg train|infer|validate-data`.

Replaces the original notebook's copy-paste-and-edit-a-cell workflow with a
scriptable interface that also runs headlessly in CI.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from tumorseg.config import ConfigError, PipelineConfig
from tumorseg.data.dataset import DatasetValidationError, DatasetValidator
from tumorseg.logging_config import configure_logging

logger = logging.getLogger(__name__)


def _cmd_validate_data(args: argparse.Namespace) -> int:
    config = PipelineConfig.from_yaml(args.config)
    data_root = Path(config.data.root)
    validator = DatasetValidator(
        num_classes=len(config.data.class_names), class_names=config.data.class_names
    )
    try:
        for split in (config.data.train_split, config.data.val_split):
            report = validator.validate_split(
                images_dir=data_root / split / "images",
                labels_dir=data_root / split / "labels",
            )
            logger.info(
                "[%s] %d images, %d label files, class distribution: %s",
                split,
                report.num_images,
                report.num_label_files,
                dict(report.class_distribution),
            )
    except DatasetValidationError as exc:
        logger.error("Dataset validation failed: %s", exc)
        return 1
    logger.info("Dataset validation passed.")
    return 0


def _cmd_train(args: argparse.Namespace) -> int:
    config = PipelineConfig.from_yaml(args.config)
    try:
        from ultralytics import YOLO
    except ImportError:
        logger.error(
            "ultralytics is required for training. Install with `pip install ultralytics`."
        )
        return 1

    model = YOLO(config.detector.weights)
    model.train(
        data=str(Path(config.data.root) / config.data.data_yaml),
        epochs=config.train.epochs,
        imgsz=config.train.image_size,
        batch=config.train.batch_size,
        device=None if config.train.device == "auto" else config.train.device,
        project=config.train.project,
        name=config.train.experiment_name,
        seed=config.train.seed,
    )
    return 0


def _cmd_infer(args: argparse.Namespace) -> int:
    import cv2

    from tumorseg.models.detector import YoloDetector
    from tumorseg.models.segmenter import Sam2Segmenter
    from tumorseg.pipeline import TumorSegmentationPipeline
    from tumorseg.visualize import overlay_findings

    config = PipelineConfig.from_yaml(args.config)
    image_bgr = cv2.imread(args.image)
    if image_bgr is None:
        logger.error("Could not read image: %s", args.image)
        return 1
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

    detector = YoloDetector(config.detector, config.data.class_names)
    segmenter = Sam2Segmenter(config.segmenter)
    pipeline = TumorSegmentationPipeline(detector, segmenter)

    findings = pipeline.run(image_rgb)
    logger.info("Found %d tumor region(s)", len(findings))

    output_rgb = overlay_findings(image_rgb, findings)
    output_bgr = cv2.cvtColor(output_rgb, cv2.COLOR_RGB2BGR)
    cv2.imwrite(args.output, output_bgr)
    logger.info("Wrote annotated image to %s", args.output)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="tumorseg", description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    validate_p = subparsers.add_parser("validate-data", help="Validate a YOLO-format dataset")
    validate_p.add_argument("--config", default="configs/default.yaml")
    validate_p.set_defaults(func=_cmd_validate_data)

    train_p = subparsers.add_parser("train", help="Train the YOLO detector")
    train_p.add_argument("--config", default="configs/default.yaml")
    train_p.set_defaults(func=_cmd_train)

    infer_p = subparsers.add_parser("infer", help="Run detection + segmentation on one image")
    infer_p.add_argument("--config", default="configs/default.yaml")
    infer_p.add_argument("--image", required=True)
    infer_p.add_argument("--output", default="output.png")
    infer_p.set_defaults(func=_cmd_infer)

    return parser


def main(argv: list[str] | None = None) -> int:
    configure_logging()
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except ConfigError as exc:
        logger.error("Configuration error: %s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
