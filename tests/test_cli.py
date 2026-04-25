"""Phase 6 CLI smoke tests: --since parsing, cache clear, run_log audit."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

from click.testing import CliRunner

from sleep_monitor.cli import main
from sleep_monitor.config import load_settings
from sleep_monitor.metadata_store import MetadataStore


def _load(root: Path):
    return load_settings(
        settings_path=root / "conf" / "settings.yaml",
        patients_path=root / "conf" / "patients.yaml",
        project_root=root,
    )


def test_cli_run_records_run_log(
    project_with_configs: Path, s3_mock, upload_csv,
) -> None:
    t0 = datetime(2026, 4, 20, 22, 0, tzinfo=timezone.utc)
    upload_csv(3489, t0, duration_s=900)

    runner = CliRunner()
    with patch("sleep_monitor.discovery.create_s3_client", return_value=s3_mock):
        result = runner.invoke(
            main, ["--project-root", str(project_with_configs), "run"],
        )
    assert result.exit_code == 0, result.output

    settings = _load(project_with_configs)
    store = MetadataStore(settings.paths.cache_dir)
    log = store.load_run_log()
    assert len(log) == 1
    assert log.iloc[0]["files_probed"] == 1
    assert log.iloc[0]["report_path"].endswith("report.html")


def test_cli_since_rejects_bad_date(project_with_configs: Path) -> None:
    runner = CliRunner()
    result = runner.invoke(
        main,
        ["--project-root", str(project_with_configs), "run", "--since", "not-a-date"],
    )
    assert result.exit_code == 2
    assert "invalid --since" in result.output


def test_cli_cache_clear_removes_patient(
    project_with_configs: Path, s3_mock, upload_csv,
) -> None:
    t0 = datetime(2026, 4, 20, 22, 0, tzinfo=timezone.utc)
    upload_csv(3489, t0, duration_s=60)
    upload_csv(3525, t0 + timedelta(hours=1), duration_s=60)

    runner = CliRunner()
    with patch("sleep_monitor.discovery.create_s3_client", return_value=s3_mock):
        r_run = runner.invoke(main, ["--project-root", str(project_with_configs), "run"])
    assert r_run.exit_code == 0, r_run.output

    r_clear = runner.invoke(
        main,
        ["--project-root", str(project_with_configs), "cache", "clear", "--patient", "3489"],
    )
    assert r_clear.exit_code == 0, r_clear.output
    assert "removed 1" in r_clear.output

    settings = _load(project_with_configs)
    store = MetadataStore(settings.paths.cache_dir)
    df = store.load_files()
    assert set(df["patient_id"].tolist()) == {3525}
