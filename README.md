# CardiacSense Sleep-Coverage Monitor

Headless analytics tool that tracks overnight sleep-study recording coverage in AWS PROD and renders a polished single-file HTML dashboard.

See the technical plan: `../CardiacSense-s3-downloader-tool/.claude/...` (referenced plan file) and `docs/` (added in later phases).

## Status
- **Phase 0**: scaffolding, config loader, CLI skeleton, read-only guard.

## Install (local dev)
```bash
# From this repo's root:
python -m venv .venv
.venv\Scripts\activate              # Windows
pip install -e ../CardiacSense-s3-downloader-tool
pip install -e ".[dev]"
```

## First smoke run
```bash
sleep-monitor --help
sleep-monitor config show
```

## Read-only guarantee
This project never calls any S3 mutating API. The rule is enforced by `tests/test_readonly_guard.py`, which greps the source for `put_object`/`delete_object`/`copy_object`/`upload_file`/etc. and fails CI if any appear. All derived artifacts (Parquet cache, HTML reports) are written only to the local `data/` directory.

## Configuration
- `config/settings.yaml` — thresholds and AWS env pointer
- `config/patients.yaml` — cohort (add new patients here; no code change)

PROD credentials are read from `../CardiacSense-s3-downloader-tool/config.json`.
