"""Phase 0 — config loader smoke tests."""
from __future__ import annotations

from datetime import time
from pathlib import Path

import pytest

from sleep_monitor.config import load_settings


def _paths(root: Path) -> tuple[Path, Path]:
    return root / "conf" / "settings.yaml", root / "conf" / "patients.yaml"


def test_load_happy_path(project_with_configs: Path) -> None:
    settings_path, patients_path = _paths(project_with_configs)
    settings = load_settings(settings_path, patients_path, project_with_configs)

    assert settings.aws.environment == "prod"
    assert settings.aws.aws_access_key_id == "AKIA_TEST_KEY"
    assert settings.aws.account_id == "123456789012"
    assert settings.aws.bucket == "123456789012-app-events"
    assert settings.aws.flow == "sleep_flow"

    assert settings.paths.cache_dir.is_absolute()
    assert settings.paths.runs_dir.is_absolute()

    assert settings.session.gap_threshold_min == 15
    assert settings.session.gap_threshold_s == 900

    assert settings.night.timezone == "Asia/Jerusalem"
    assert settings.night.window_start_local == time(22, 0)
    assert settings.night.window_end_local == time(8, 0)
    assert 0 < settings.night.partial_night_min_coverage_ratio < settings.night.full_night_min_coverage_ratio <= 1

    assert [p.id for p in settings.patients] == [3489, 3525]


def test_load_missing_environment_raises(project_with_configs: Path, tmp_path: Path) -> None:
    # Rewrite settings.yaml to reference an environment that doesn't exist in the creds file.
    settings_path = project_with_configs / "conf" / "settings.yaml"
    text = settings_path.read_text(encoding="utf-8").replace("environment: prod", "environment: nonexistent")
    settings_path.write_text(text, encoding="utf-8")

    _, patients_path = _paths(project_with_configs)
    with pytest.raises(ValueError, match="nonexistent"):
        load_settings(settings_path, patients_path, project_with_configs)


def test_load_missing_creds_raises(project_with_configs: Path) -> None:
    import json
    import yaml

    settings_path, patients_path = _paths(project_with_configs)
    cfg = yaml.safe_load(settings_path.read_text(encoding="utf-8"))
    existing_cfg_path = Path(cfg["aws"]["existing_config_path"])

    data = json.loads(existing_cfg_path.read_text(encoding="utf-8"))
    data["environments"]["prod"]["aws_access_key_id"] = ""
    existing_cfg_path.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(ValueError, match="missing required keys"):
        load_settings(settings_path, patients_path, project_with_configs)
