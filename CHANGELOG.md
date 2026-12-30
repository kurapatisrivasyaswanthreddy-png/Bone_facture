# Changelog

All notable changes to this project will be documented in this file.

## [Unreleased]
### Added
- `pyproject.toml` pytest configuration that puts the repository root on the import path, so `pytest` and `python -m pytest` behave the same.
- `requirements-ci.txt` with pinned lightweight test dependencies.
- `tests/test_entry_points.py`, which starts every documented CLI script and fails on broken imports.

### Fixed
- Training with `--batch 1` hid GPU out-of-memory errors and ended as if it had succeeded, and `--batch 4` tried the same size twice.
- `--image-level` calibration in `scripts/yolo11/evaluate.py` and `scripts/yolo26/evaluate.py` discarded scores below YOLO's default 0.25 cutoff, so it could not find thresholds such as the published 0.16 and 0.23.
- `scripts/yolo11/evaluate.py` and `scripts/yolo26/evaluate.py` failed with `No module named 'scripts'` when run as documented in the README.
- Raised the minimum `ultralytics` version to 8.4.0, the first release that supports YOLO26.

### Changed
- CI uses Node.js 24 versions of `actions/checkout` and `actions/setup-python`, read-only permissions, and a 10-minute limit.

## [1.4.0] - 2026-12-09
### Added
- `evaluate_threshold_sweep` in `scripts/utils.py` for sensitivity/specificity trade-off analysis across confidence thresholds, with unit tests in `tests/test_utils.py`.
- Weekly research & development progress report in `reports/weekly-progress.md`.

## [1.3.0] - 2026-12-09
### Added
- Standalone single-image inference CLI `predict.py` supporting `yolo26n` and `yolo11n` with calibrated default thresholds (`tau*`), optional `--save-dir`, and `--json` output.
- Unit tests for `predict.py` CLI/configuration helpers in `tests/test_predict.py`.
- Updated `README.md` with `predict.py` usage instructions and research disclaimer.

## [1.2.0] - 2026-12-06
### Added
- Shared pure-Python/NumPy utility module `scripts/utils.py` (`load_results_csv`, `check_overfitting_from_rows`, `compute_binary_classification_metrics`, `calibrate_optimal_threshold`).
- Unit test suite `tests/test_utils.py` covering CSV parsing, overfitting detection, threshold calibration, and binary classification metrics.

### Changed
- Refactored `full_pipeline.py`, `scripts/yolo11/evaluate.py`, and `scripts/yolo26/evaluate.py` to reuse `scripts/utils.py` and eliminate duplicated evaluation/calibration logic.

## [1.1.0] - 2026-12-04
### Added
- Automated unit and repository integrity test suite in `tests/test_project.py` (syntax, `data.yaml` schema, benchmark CSV integrity, and model weight presence).
- GitHub Actions CI workflow (`.github/workflows/ci.yml`) running excluded-file verification, Python syntax checks, and `pytest` on every push and pull request to `main`.
- `CHANGELOG.md` and `CONTRIBUTING.md` documentation.

### Fixed
- Updated `scan_split` in `scripts/yolo11/evaluate.py` and `scripts/yolo26/evaluate.py` to support `.png`, `.jpg`, and `.jpeg` images consistently with `full_pipeline.py`.

## [1.0.0] - 2026-12-03
### Added
- Initial repository upload of the FracAtlas YOLO11n vs. YOLO26n bone fracture detection pipeline (`full_pipeline.py`, `scripts/`, `models/`, `yolov11 results/`, `yolov26n results/`, `comparision/`).
- Added `.gitignore`, `requirements.txt`, and `README.md`.
- Fixed broken `scripts.compare` import and added CPU device fallback in `full_pipeline.py`.

