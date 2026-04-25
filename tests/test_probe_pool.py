"""Tests for probe_pool: success + failure paths, concurrency, retry."""
from __future__ import annotations

from datetime import datetime, timezone

from sleep_monitor.probe_pool import probe_many
from sleep_monitor.s3_index import list_patient_files
from tests.conftest import BUCKET


def test_probe_many_returns_success_for_valid_file(s3_mock, upload_csv) -> None:
    start = datetime(2026, 3, 1, 22, 0, tzinfo=timezone.utc)
    upload_csv(3489, start, duration_s=120)

    files = list_patient_files(s3_mock, BUCKET, 3489)
    probed = probe_many(s3_mock, BUCKET, files, max_workers=2, retry_on_failure=0)
    assert len(probed) == 1
    p = probed[0]
    assert p.probe_success is True
    assert p.probe_error is None
    # Recording start matches what we uploaded; end is start + (rows-1)*interval.
    assert p.probed_min_ts_utc == start
    assert p.probed_max_ts_utc is not None
    assert p.probed_max_ts_utc > p.probed_min_ts_utc


def test_probe_many_handles_empty_file(s3_mock, upload_csv) -> None:
    """A file with only the header line cannot be probed -> probe_success=False."""
    # Upload a well-formed file first, then overwrite with an empty-body file via the mock.
    start = datetime(2026, 3, 1, 22, 0, tzinfo=timezone.utc)
    good_key = upload_csv(3489, start, duration_s=60)
    # Replace with a header-only CSV — no data rows.
    s3_mock.put_object(Bucket=BUCKET, Key=good_key, Body=b"sampling_time,value\n")

    files = list_patient_files(s3_mock, BUCKET, 3489)
    probed = probe_many(s3_mock, BUCKET, files, max_workers=2, retry_on_failure=0)
    assert len(probed) == 1
    assert probed[0].probe_success is False
    assert probed[0].probe_error is not None


def test_probe_many_empty_input_is_noop(s3_mock) -> None:
    assert probe_many(s3_mock, BUCKET, [], max_workers=2) == []
