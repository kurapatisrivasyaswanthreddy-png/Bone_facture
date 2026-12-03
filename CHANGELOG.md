# Changelog

All notable changes to this project will be documented in this file.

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
