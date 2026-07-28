# Brain Tumor Detection & Segmentation — YOLO + SAM2

[![CI](https://github.com/Shahoud867/-Project--Brain-Tumor-Segmentation-with-YOLO-11-and-SAM2/actions/workflows/ci.yml/badge.svg)](https://github.com/Shahoud867/-Project--Brain-Tumor-Segmentation-with-YOLO-11-and-SAM2/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)
[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)
[![Ruff](https://img.shields.io/badge/lint-ruff-red.svg)](https://github.com/astral-sh/ruff)

A two-stage pipeline for MRI-based brain tumor analysis: **YOLO** detects candidate tumor
regions, and **SAM2** turns each detection into a precise segmentation mask. Detects and
segments four tumor types plus a "no tumor" class.

<p align="center">
  <img src="assets/pipeline_placeholder.svg" alt="Pipeline diagram" width="640">
</p>

> **Status**: the detection stage (YOLOv8) has a trained baseline (see [Results](#results)
> below). The SAM2 mask-refinement stage has the full integration code in place
> (`src/tumorseg/models/segmenter.py`) but has not yet been run end-to-end against a labeled
> segmentation dataset on a GPU — see the [Roadmap](#roadmap). This README describes the
> project as it exists today, not aspirationally.

## Table of contents

- [Why this project](#why-this-project)
- [Architecture](#architecture)
- [Installation](#installation)
- [Usage](#usage)
- [Results](#results)
- [Configuration](#configuration)
- [Testing](#testing)
- [Docker](#docker)
- [Roadmap](#roadmap)
- [Contributing](#contributing)
- [License](#license)

## Why this project

Manual review of MRI slices for tumor presence, type, and extent is slow and
inter-observer variability is well documented in the radiology literature. This project
explores a practical two-stage approach that mirrors how a clinician might work: first
localize anything suspicious (detection), then delineate its exact boundary (segmentation).
Splitting the problem this way lets each stage use the model best suited to it — YOLO for
fast, well-studied object localization, and SAM2 for high-quality, prompt-driven
segmentation — instead of training a single monolithic segmentation network from scratch.

## Architecture

```
MRI slice ──▶ YOLO detector ──▶ bounding boxes ──▶ SAM2 predictor ──▶ per-tumor masks
                (src/tumorseg/            (prompts)      (src/tumorseg/
                 models/detector.py)                      models/segmenter.py)
```

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the full module layout, the data-quality
validation step, and the design rationale (why `Detector`/`Segmenter` are `Protocol`s, why
the heavy ML deps are lazy-imported, etc).

```
src/tumorseg/
├── config.py          # typed, YAML-loaded configuration (no hardcoded paths/hyperparams)
├── data/
│   ├── dataset.py      # validates YOLO-format datasets before training (fails loudly)
│   └── download.py     # scripted + checksummed dataset download (no manual upload step)
├── models/
│   ├── detector.py     # YoloDetector: image -> Detection[]
│   └── segmenter.py    # Sam2Segmenter: image + boxes -> SegmentationResult[]
├── pipeline.py         # TumorSegmentationPipeline: wires detector + segmenter together
├── metrics.py           # IoU / Dice for mask evaluation
├── visualize.py         # draws boxes + mask overlays for review
└── cli.py               # `tumorseg train|infer|validate-data`
```

## Installation

Requires Python 3.10+.

```bash
git clone https://github.com/Shahoud867/-Project--Brain-Tumor-Segmentation-with-YOLO-11-and-SAM2.git
cd -Project--Brain-Tumor-Segmentation-with-YOLO-11-and-SAM2
python -m venv .venv && source .venv/bin/activate  # .venv\Scripts\activate on Windows
pip install -e ".[dev]"
```

SAM2 is not published on PyPI; install it separately to run inference/training locally:

```bash
pip install -e ".[sam2]"
```

Download a SAM2 checkpoint per [Meta's instructions](https://github.com/facebookresearch/sam2#getting-started)
and point `configs/default.yaml`'s `segmenter.checkpoint` at it. See
[docs/MODELS.md](docs/MODELS.md) for exact checkpoint URLs and expected file layout.

## Usage

**1. Validate a dataset** before training on it (checks for out-of-range classes, orphaned
labels, mixed box/segmentation annotations, and duplicate label lines):

```bash
tumorseg validate-data --config configs/default.yaml
```

**2. Train the YOLO detector:**

```bash
tumorseg train --config configs/default.yaml
```

**3. Run detection + segmentation on a single image:**

```bash
tumorseg infer --config configs/default.yaml --image path/to/mri_slice.jpg --output result.png
```

**4. Try the interactive demo:**

```bash
pip install -e ".[demo,sam2]"
python app/gradio_app.py
# open http://localhost:7860
```

## Results

The current YOLOv8n detection baseline (see [notebooks/01_yolo_detection_baseline.ipynb](notebooks/01_yolo_detection_baseline.ipynb)
for the original training run) on a 5-class Roboflow tumor-detection dataset:

| Metric   | Value |
|----------|-------|
| mAP50    | 0.627 |
| mAP50-95 | 0.486 |
| Epochs   | 5 (CPU) |

This is a smoke-test-quality baseline, not a production model — see
[Roadmap](#roadmap) for the planned GPU retraining run with a realistic epoch count, and
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for why these numbers should be treated as a
starting point rather than a final result.

## Configuration

All paths and hyperparameters live in YAML configs under [`configs/`](configs/), loaded via
[`tumorseg.config.PipelineConfig`](src/tumorseg/config.py). Copy `configs/default.yaml` and
override only the fields you need — unspecified fields fall back to sensible defaults.

## Testing

```bash
pytest tests -v
ruff check src tests
black --check src tests
```

The test suite (33 tests, see [`tests/`](tests/)) covers config loading, dataset validation,
IoU/Dice math, and the detection→segmentation pipeline glue logic — the latter via
lightweight fakes (see [`tests/test_pipeline.py`](tests/test_pipeline.py)), so it runs in CI
without needing GPU hardware, a SAM2 checkpoint, or ultralytics installed.

## Docker

```bash
docker build -t tumorseg .
docker run -p 7860:7860 tumorseg
```

## Roadmap

- [ ] Retrain the YOLO detector on GPU for a realistic epoch count (currently 5 epochs/CPU)
- [ ] Run the SAM2 segmentation stage end-to-end against ground-truth masks and report Dice/IoU
- [ ] Publish per-class precision/recall and a confusion matrix alongside the headline mAP
- [ ] Deploy the Gradio demo to a public endpoint (e.g. Hugging Face Spaces)
- [ ] Add 3D/volumetric MRI support (currently single-slice only)

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) and our [Code of Conduct](CODE_OF_CONDUCT.md).

## Security

See [SECURITY.md](SECURITY.md) for how to report a vulnerability.

## License

[MIT](LICENSE)
