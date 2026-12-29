# Contributing to FracAtlas Bone Fracture Detection

Thank you for contributing! This is an academic and research-oriented ML benchmarking project comparing **YOLO11n** and **YOLO26n** on the FracAtlas dataset.

> **Research Disclaimer:** This software is an experimental research system and is **not** a clinically validated medical diagnostic device. Model confidence scores must not be treated as confirmed medical diagnoses.

## Development Workflow

1. Fork the repository and create a feature branch from `main`.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Maintain experimental fairness:
   - Keep dataset splits, image sizes (`640x640`), and evaluation protocols consistent across models.
   - Never fabricate or alter existing benchmark metrics.
4. Run syntax checks and unit tests before committing:
   ```bash
   pip install -r requirements-ci.txt
   python -m py_compile full_pipeline.py predict.py scripts/*.py scripts/yolo11/*.py scripts/yolo26/*.py tests/*.py
   python -m pytest -v
   ```
5. Use conventional commit prefixes (`feat:`, `fix:`, `test:`, `docs:`, `refactor:`, `ci:`, `chore:`).

## Repository Safety Rules
- Never commit raw dataset images (`data/`), `.env` files, or credentials.
- Never commit files larger than GitHub's 100 MB limit.
