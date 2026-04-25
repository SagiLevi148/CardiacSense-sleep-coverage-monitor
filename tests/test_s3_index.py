"""Tests for s3_index: listing, ETag capture, StartAfter incremental discovery."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from sleep_monitor.s3_index import iter_cohort_listings, list_patient_files
from tests.conftest import BUCKET


def test_list_returns_empty_for_unknown_patient(s3_mock) -> None:
    assert list_patient_files(s3_mock, BUCKET, 9999) == []


def test_list_captures_etag_size_and_filename_epoch(s3_mock, upload_csv) -> None:
    start = datetime(2026, 3, 1, 22, 0, tzinfo=timezone.utc)
    key = upload_csv(patient_id=3489, recording_start_utc=start, duration_s=60)

    files = list_patient_files(s3_mock, BUCKET, 3489)
    assert len(files) == 1
    f = files[0]
    assert f.s3_key == key
    assert f.patient_id == 3489
    assert f.size_bytes > 0
    assert f.etag  # non-empty ETag string
    assert '"' not in f.etag  # stripped
    # Filename epoch parsed correctly — derived from the key suffix.
    assert f.s3_key.endswith(f"_{f.filename_epoch_ms}.csv")


def test_list_sorts_by_filename_epoch_ascending(s3_mock, upload_csv) -> None:
    t0 = datetime(2026, 3, 1, 22, 0, tzinfo=timezone.utc)
    # Upload out of order on purpose.
    upload_csv(3489, t0 + timedelta(hours=2), duration_s=60)
    upload_csv(3489, t0, duration_s=60)
    upload_csv(3489, t0 + timedelta(hours=1), duration_s=60)

    files = list_patient_files(s3_mock, BUCKET, 3489)
    epochs = [f.filename_epoch_ms for f in files]
    assert epochs == sorted(epochs)


def test_list_isolates_per_patient(s3_mock, upload_csv) -> None:
    t0 = datetime(2026, 3, 1, 22, 0, tzinfo=timezone.utc)
    upload_csv(3489, t0, duration_s=60)
    upload_csv(3525, t0, duration_s=60)

    assert len(list_patient_files(s3_mock, BUCKET, 3489)) == 1
    assert len(list_patient_files(s3_mock, BUCKET, 3525)) == 1
    assert len(list_patient_files(s3_mock, BUCKET, 3573)) == 0


def test_list_start_after_skips_old_files(s3_mock, upload_csv) -> None:
    t0 = datetime(2026, 3, 1, 22, 0, tzinfo=timezone.utc)
    upload_csv(3489, t0, duration_s=60)
    upload_csv(3489, t0 + timedelta(hours=1), duration_s=60)
    upload_csv(3489, t0 + timedelta(hours=2), duration_s=60)

    all_files = list_patient_files(s3_mock, BUCKET, 3489)
    mid_epoch = all_files[0].filename_epoch_ms
    newer = list_patient_files(s3_mock, BUCKET, 3489, start_after_epoch_ms=mid_epoch)
    # StartAfter is exclusive — we should get the two files strictly after the first.
    assert len(newer) == 2
    assert all(f.filename_epoch_ms > mid_epoch for f in newer)


def test_iter_cohort_listings_per_patient_start_after(s3_mock, upload_csv) -> None:
    t0 = datetime(2026, 3, 1, 22, 0, tzinfo=timezone.utc)
    upload_csv(3489, t0, duration_s=60)
    upload_csv(3489, t0 + timedelta(hours=1), duration_s=60)
    upload_csv(3525, t0, duration_s=60)

    first = list_patient_files(s3_mock, BUCKET, 3489)[0]
    mapping = {3489: first.filename_epoch_ms}  # only 3489 had history

    by_pid = dict(iter_cohort_listings(
        s3_mock, BUCKET, [3489, 3525], last_known_epoch_per_patient=mapping,
    ))
    # 3489 had 2 files, one was "already known" -> 1 new
    assert len(by_pid[3489]) == 1
    # 3525 had no history, so all files returned (1)
    assert len(by_pid[3525]) == 1
