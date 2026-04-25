"""End-to-end Phase-1 tests: discovery orchestrator against moto S3."""
from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

import pytest

from sleep_monitor.config import load_settings
from sleep_monitor.discovery import discover_and_cache
from sleep_monitor.metadata_store import MetadataStore
from tests.conftest import BUCKET


def _load(root: Path):
    return load_settings(
        settings_path=root / "conf" / "settings.yaml",
        patients_path=root / "conf" / "patients.yaml",
        project_root=root,
    )


def test_discover_then_rerun_is_noop(
    project_with_configs: Path, s3_mock, upload_csv, monkeypatch,
) -> None:
    """First run probes everything; second run skips all (StartAfter + ETag cache)."""
    t0 = datetime(2026, 3, 1, 22, 0, tzinfo=timezone.utc)
    upload_csv(3489, t0, duration_s=60)
    upload_csv(3489, t0 + timedelta(hours=1), duration_s=60)
    upload_csv(3525, t0, duration_s=60)

    settings = _load(project_with_configs)

    # Patch create_s3_client so our orchestrator uses the moto client instead of real boto3.
    with patch("sleep_monitor.discovery.create_s3_client", return_value=s3_mock):
        store = MetadataStore(settings.paths.cache_dir)
        r1 = discover_and_cache(settings, store)
        assert r1.files_discovered == 3
        assert r1.files_probed == 3
        assert r1.files_cached == 0
        assert r1.probe_failures == 0
        assert sorted(r1.per_patient.keys()) == [3489, 3525]

        r2 = discover_and_cache(settings, store)
        # Second run: StartAfter returns no new keys, so nothing discovered or probed.
        assert r2.files_discovered == 0
        assert r2.files_probed == 0
        assert r2.files_cached == 0


def test_discover_new_files_on_second_run(
    project_with_configs: Path, s3_mock, upload_csv,
) -> None:
    t0 = datetime(2026, 3, 1, 22, 0, tzinfo=timezone.utc)
    upload_csv(3489, t0, duration_s=60)

    settings = _load(project_with_configs)
    with patch("sleep_monitor.discovery.create_s3_client", return_value=s3_mock):
        store = MetadataStore(settings.paths.cache_dir)
        r1 = discover_and_cache(settings, store)
        assert r1.files_probed == 1

        # New upload arrives after the first run.
        upload_csv(3489, t0 + timedelta(hours=2), duration_s=60)

        r2 = discover_and_cache(settings, store)
        assert r2.files_discovered == 1
        assert r2.files_probed == 1

    df = store.load_files()
    assert len(df) == 2  # both probes cached
    assert all(df["probe_success"])


def test_force_reprobe_ignores_cache(
    project_with_configs: Path, s3_mock, upload_csv,
) -> None:
    t0 = datetime(2026, 3, 1, 22, 0, tzinfo=timezone.utc)
    upload_csv(3489, t0, duration_s=60)
    settings = _load(project_with_configs)
    with patch("sleep_monitor.discovery.create_s3_client", return_value=s3_mock):
        store = MetadataStore(settings.paths.cache_dir)
        r1 = discover_and_cache(settings, store)
        assert r1.files_probed == 1

        r2 = discover_and_cache(settings, store, force_reprobe=True)
        # force_reprobe bypasses StartAfter AND the ETag cache, so we re-probe.
        assert r2.files_discovered == 1
        assert r2.files_probed == 1


def test_since_filter_skips_older_uploads(
    project_with_configs: Path, s3_mock, upload_csv,
) -> None:
    """--since raises the listing floor; files uploaded before that date are ignored."""
    old = datetime(2026, 2, 10, 22, 0, tzinfo=timezone.utc)
    new = datetime(2026, 3, 15, 22, 0, tzinfo=timezone.utc)
    upload_csv(3489, old, duration_s=60)
    upload_csv(3489, new, duration_s=60)

    settings = _load(project_with_configs)
    with patch("sleep_monitor.discovery.create_s3_client", return_value=s3_mock):
        store = MetadataStore(settings.paths.cache_dir)
        r = discover_and_cache(settings, store, since=date(2026, 3, 1))

    assert r.files_discovered == 1
    assert r.files_probed == 1
    df = store.load_files()
    assert len(df) == 1
    # The cached file must be the newer upload.
    assert df.iloc[0]["filename_upload_utc"].to_pydatetime().date() >= date(2026, 3, 1)


def test_patients_filter_restricts_scope(
    project_with_configs: Path, s3_mock, upload_csv,
) -> None:
    t0 = datetime(2026, 3, 1, 22, 0, tzinfo=timezone.utc)
    upload_csv(3489, t0, duration_s=60)
    upload_csv(3525, t0, duration_s=60)
    settings = _load(project_with_configs)
    with patch("sleep_monitor.discovery.create_s3_client", return_value=s3_mock):
        store = MetadataStore(settings.paths.cache_dir)
        r = discover_and_cache(settings, store, patients=[3489])
    assert list(r.per_patient.keys()) == [3489]
    assert r.files_probed == 1
