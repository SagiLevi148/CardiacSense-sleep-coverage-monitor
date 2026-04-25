"""Tests for metadata_store: upsert, decide, incremental keys."""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from sleep_monitor.metadata_store import FILES_COLUMNS, MetadataStore
from sleep_monitor.probe_pool import probe_many
from sleep_monitor.s3_index import list_patient_files
from tests.conftest import BUCKET


def _store(tmp_path: Path) -> MetadataStore:
    return MetadataStore(tmp_path / "cache")


def test_load_files_empty_cache(tmp_path: Path) -> None:
    df = _store(tmp_path).load_files()
    assert list(df.columns) == FILES_COLUMNS
    assert df.empty


def test_upsert_and_reload_roundtrip(tmp_path: Path, s3_mock, upload_csv) -> None:
    start = datetime(2026, 3, 1, 22, 0, tzinfo=timezone.utc)
    upload_csv(3489, start, duration_s=120)
    files = list_patient_files(s3_mock, BUCKET, 3489)
    probed = probe_many(s3_mock, BUCKET, files, max_workers=2, retry_on_failure=0)

    store = _store(tmp_path)
    n = store.upsert_probed(BUCKET, probed)
    assert n == 1

    df = store.load_files()
    assert len(df) == 1
    row = df.iloc[0]
    assert row["patient_id"] == 3489
    assert row["probe_success"]
    assert row["duration_s"] > 0
    # upload_lag_s = filename_upload - probed_max; our fixture uses upload_lag_s=1800 default.
    assert 1700 < row["upload_lag_s"] < 1900


def test_upsert_preserves_first_seen_at(tmp_path: Path, s3_mock, upload_csv) -> None:
    start = datetime(2026, 3, 1, 22, 0, tzinfo=timezone.utc)
    upload_csv(3489, start, duration_s=60)
    files = list_patient_files(s3_mock, BUCKET, 3489)
    probed = probe_many(s3_mock, BUCKET, files, max_workers=1, retry_on_failure=0)

    store = _store(tmp_path)
    store.upsert_probed(BUCKET, probed)
    first_seen_original = store.load_files().iloc[0]["first_seen_at"]

    # Re-probe and upsert again — first_seen_at should stay, last_probed_at should advance.
    probed2 = probe_many(s3_mock, BUCKET, files, max_workers=1, retry_on_failure=0)
    store.upsert_probed(BUCKET, probed2)
    row = store.load_files().iloc[0]
    assert row["first_seen_at"] == first_seen_original
    assert row["last_probed_at"] >= first_seen_original


def test_last_known_epoch_per_patient(tmp_path: Path, s3_mock, upload_csv) -> None:
    from datetime import timedelta

    t0 = datetime(2026, 3, 1, 22, 0, tzinfo=timezone.utc)
    upload_csv(3489, t0, duration_s=60)
    upload_csv(3489, t0 + timedelta(hours=1), duration_s=60)
    upload_csv(3525, t0, duration_s=60)

    store = _store(tmp_path)
    for pid in (3489, 3525):
        files = list_patient_files(s3_mock, BUCKET, pid)
        probed = probe_many(s3_mock, BUCKET, files, max_workers=2, retry_on_failure=0)
        store.upsert_probed(BUCKET, probed)

    mapping = store.last_known_epoch_per_patient()
    assert set(mapping.keys()) == {3489, 3525}
    # 3489's max should be greater than 3525's single upload epoch.
    assert mapping[3489] > mapping[3525]


def test_decide_new_then_cached_then_etag_changed(tmp_path: Path, s3_mock, upload_csv) -> None:
    start = datetime(2026, 3, 1, 22, 0, tzinfo=timezone.utc)
    upload_csv(3489, start, duration_s=60)
    files = list_patient_files(s3_mock, BUCKET, 3489)
    store = _store(tmp_path)

    # Before any probe: decision is "new".
    d = store.decide(files[0].s3_key, files[0].etag)
    assert d.needs_probe and d.reason == "new"

    # Upsert a success -> decision is "cached".
    probed = probe_many(s3_mock, BUCKET, files, max_workers=1, retry_on_failure=0)
    store.upsert_probed(BUCKET, probed)
    d = store.decide(files[0].s3_key, files[0].etag)
    assert not d.needs_probe and d.reason == "cached"

    # A different ETag for the same key -> decision is "etag_changed".
    d2 = store.decide(files[0].s3_key, "some-different-etag")
    assert d2.needs_probe and d2.reason == "etag_changed"


def test_clear_patient_removes_only_that_patient(tmp_path: Path, s3_mock, upload_csv) -> None:
    start = datetime(2026, 3, 1, 22, 0, tzinfo=timezone.utc)
    upload_csv(3489, start, duration_s=60)
    upload_csv(3525, start, duration_s=60)

    store = _store(tmp_path)
    for pid in (3489, 3525):
        files = list_patient_files(s3_mock, BUCKET, pid)
        probed = probe_many(s3_mock, BUCKET, files, max_workers=1, retry_on_failure=0)
        store.upsert_probed(BUCKET, probed)
    assert len(store.load_files()) == 2

    removed = store.clear_patient(3489)
    assert removed == 1

    remaining = store.load_files()
    assert len(remaining) == 1
    assert remaining.iloc[0]["patient_id"] == 3525

    # Clearing again is a no-op.
    assert store.clear_patient(3489) == 0


def test_run_log_append_and_load_roundtrip(tmp_path: Path) -> None:
    store = _store(tmp_path)
    assert store.load_run_log().empty

    store.append_run_log({
        "run_id": "20260422T100000Z",
        "started_at": datetime(2026, 4, 22, 10, 0, tzinfo=timezone.utc),
        "finished_at": datetime(2026, 4, 22, 10, 5, tzinfo=timezone.utc),
        "patient_ids": "3489,3525",
        "files_discovered": 12,
        "files_probed": 3,
        "files_cached": 9,
        "probe_failures": 0,
        "report_path": "data/runs/20260422T100000Z/report.html",
        "since": None,
        "force_reprobe": False,
    })
    store.append_run_log({
        "run_id": "20260422T110000Z",
        "started_at": datetime(2026, 4, 22, 11, 0, tzinfo=timezone.utc),
        "finished_at": datetime(2026, 4, 22, 11, 1, tzinfo=timezone.utc),
        "patient_ids": "3489",
        "files_discovered": 0,
        "files_probed": 0,
        "files_cached": 0,
        "probe_failures": 0,
        "report_path": "data/runs/20260422T110000Z/report.html",
        "since": "2026-04-20",
        "force_reprobe": False,
    })

    log = store.load_run_log()
    assert len(log) == 2
    assert list(log["run_id"]) == ["20260422T100000Z", "20260422T110000Z"]
    assert log.iloc[1]["since"] == "2026-04-20"


def test_decide_prior_failure_reprobes(tmp_path: Path, s3_mock, upload_csv) -> None:
    start = datetime(2026, 3, 1, 22, 0, tzinfo=timezone.utc)
    key = upload_csv(3489, start, duration_s=60)
    # Make it unprobable (header only).
    s3_mock.put_object(Bucket=BUCKET, Key=key, Body=b"sampling_time,value\n")

    files = list_patient_files(s3_mock, BUCKET, 3489)
    probed = probe_many(s3_mock, BUCKET, files, max_workers=1, retry_on_failure=0)
    assert probed[0].probe_success is False

    store = _store(tmp_path)
    store.upsert_probed(BUCKET, probed)

    d = store.decide(files[0].s3_key, files[0].etag)
    assert d.needs_probe and d.reason == "prior_failure"
