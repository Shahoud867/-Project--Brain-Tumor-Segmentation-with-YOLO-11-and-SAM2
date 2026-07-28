# Architecture

## Pipeline

```
MRI slice → YoloDetector.detect() → list[Detection] → Sam2Segmenter.segment() → list[SegmentationResult]
```

`TumorSegmentationPipeline` (`src/tumorseg/pipeline.py`) is the only thing that knows about
both stages. It takes a `Detector` and a `Segmenter` through its constructor rather than
constructing them itself — both are `typing.Protocol`s, not base classes, so the pipeline's
own logic (confidence filtering, pairing each detection with its mask, error handling when
counts don't match) can be unit-tested with lightweight fakes
(`tests/test_pipeline.py`) instead of a real YOLO model and a downloaded SAM2 checkpoint.
This is also why `tumorseg.models` doesn't import `ultralytics` or `sam2` at module load
time — `YoloDetector.__init__` and `Sam2Segmenter.__init__` import them lazily, so the rest
of the package (and its test suite) stays importable in an environment that doesn't have
either installed. `tests/test_model_backends_missing_deps.py` asserts this fails with an
actionable message rather than a bare `ModuleNotFoundError` traceback.

## Why detection, then segmentation, instead of one segmentation model

Training a segmentation network from scratch requires per-pixel masks for every training
image. Detection-only bounding-box datasets (like the Roboflow export this project
currently uses) are far more common and cheaper to produce. Using YOLO to localize first and
SAM2 (a promptable, pretrained segmentation foundation model) to refine each box into a mask
means the project gets pixel-accurate segmentation without needing a fully-annotated
segmentation dataset.

## Data flow and validation

`tumorseg.data.dataset.DatasetValidator` runs structural checks on a YOLO-format split
*before* training starts:

- every class ID is in range for the configured class list
- every label file has a matching image and vice versa
- duplicate label lines and mixed box/segmentation annotation files are flagged

This exists because the original notebook let Ultralytics silently drop a duplicate label
and auto-convert a mixed-annotation dataset, with only a printed warning buried in training
output. Data-quality issues that affect what the model learns should fail the run (or at
minimum log loudly), not disappear into console scrollback.

`tumorseg.data.download.download_dataset` replaces the original notebook's
`google.colab.files.upload()` step — an interactive browser dialog that made the notebook
unrunnable outside Colab — with a scripted HTTPS download that verifies a SHA-256 checksum
when one is provided.

## Configuration

Every path and hyperparameter lives in a YAML file loaded through
`tumorseg.config.PipelineConfig`, not hardcoded in a notebook cell. A `PipelineConfig` is a
tree of frozen dataclasses (`DataConfig`, `DetectorConfig`, `SegmenterConfig`,
`TrainConfig`); `from_yaml()` merges the file's contents over each dataclass's defaults, so a
config only needs to specify the fields it's overriding.

## Why not a single "god" pipeline class

`Detector`, `Segmenter`, dataset validation, and visualization are separate modules with no
knowledge of each other beyond the small `Detection` / `SegmentationResult` / `TumorFinding`
data classes that pass between them. This keeps each piece independently testable and
replaceable — e.g. swapping YOLOv8 for YOLO11, or SAM2 for a future SAM3, only requires a new
class that satisfies the existing `Detector`/`Segmenter` `Protocol`, with no changes to
`TumorSegmentationPipeline` itself.

## Known limitations (see README Roadmap for planned fixes)

- The detection baseline was trained for 5 epochs on CPU — a smoke test, not a tuned model.
- The SAM2 segmentation stage has not yet been evaluated against ground-truth masks; no
  Dice/IoU numbers are reported yet for that stage specifically.
- Single 2D MRI slices only; no volumetric (3D) support.
