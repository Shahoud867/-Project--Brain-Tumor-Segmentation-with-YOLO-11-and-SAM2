# Changelog

All notable changes to this project are documented here. Format loosely follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

## [0.1.0] — 2026-07-28

### Added

- Restructured the project from two standalone notebooks into an installable `tumorseg`
  package (`src/tumorseg/`) with typed YAML configuration, dataset validation, a
  `Detector`/`Segmenter`-based pipeline, and a CLI (`tumorseg train|infer|validate-data`).
- Implemented the SAM2 mask-refinement stage (`Sam2Segmenter`) that the original repository's
  name described but never contained — YOLO detections are now used as box prompts into SAM2.
- Added a scripted, checksum-verified dataset download (`tumorseg.data.download`), replacing
  the original notebook's manual `google.colab.files.upload()` step.
- Added dataset validation (`tumorseg.data.dataset.DatasetValidator`) that fails loudly on
  out-of-range classes, orphaned labels, and mixed box/segmentation annotation files, instead
  of silently auto-correcting them as Ultralytics did in the original run.
- Added a full test suite (33 tests: config, dataset validation, IoU/Dice metrics, pipeline
  glue via fakes, CLI, missing-dependency error messages).
- Added `ruff`, `black`, `mypy`, and `pre-commit` configuration.
- Added GitHub Actions CI (lint, format check, tests, Docker build) and Dependabot.
- Added a Gradio demo app (`app/gradio_app.py`) and a `Dockerfile`.
- Added README, `docs/ARCHITECTURE.md`, `docs/MODELS.md`, `CONTRIBUTING.md`,
  `CODE_OF_CONDUCT.md`, `SECURITY.md`, issue templates, and a PR template.
- Added `LICENSE` (MIT).

### Changed

- Moved the original YOLO training notebook to `notebooks/01_yolo_detection_baseline.ipynb`.

### Removed / archived

- Moved the unrelated scikit-learn housing-price regression notebook (`Task_02.ipynb`) to
  `archive/legacy-housing-regression-notebook.ipynb`; it is not part of the tumor-segmentation
  codebase.

[Unreleased]: https://github.com/Shahoud867/-Project--Brain-Tumor-Segmentation-with-YOLO-11-and-SAM2/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/Shahoud867/-Project--Brain-Tumor-Segmentation-with-YOLO-11-and-SAM2/releases/tag/v0.1.0
