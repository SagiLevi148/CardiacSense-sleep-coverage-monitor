"""Phase 4 tests: quality flag detection on synthetic files frames."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pandas as pd

from sleep_monitor.config import QualityFlagSettings
from sleep_monitor.quality_flags import (
    detect_all,
    detect_duplicate_files,
    detect_impossible_timestamps,
    detect_silent_dropouts,
    detect_tiny_files,
    detect_upload_lag_outliers,
)


def _qf() -> QualityFlagSettings:
    return QualityFlagSettings(
        upload_lag_outlier_min=120,
        silent_dropout_days=3,
        tiny_file_max_duration_s=10,
        future_ts_tolerance_min=5,
        earliest_plausible_year=2020,
    )


def _row(
    s3_key: str,
    pid: int,
    *,
    start: datetime,
    end: datetime,
    size: int = 1024,
    upload_lag_s: float = 1800.0,
    probe_success: bool = True,
) -> dict:
    return {
        "s3_key": s3_key,
        "patient_id": pid,
        "bucket": "b",
        "etag": f"e-{s3_key}",
        "size_bytes": size,
        "filename_epoch_ms": int(end.timestamp() * 1000) + int(upload_lag_s * 1000),
        "filename_upload_utc": pd.Timestamp(end + timedelta(seconds=upload_lag_s)),
        "probed_min_ts_utc": pd.Timestamp(start),
        "probed_max_ts_utc": pd.Timestamp(end),
        "duration_s": (end - start).total_seconds(),
        "upload_lag_s": upload_lag_s,
        "probe_success": probe_success,
        "probe_error": None,
        "first_seen_at": pd.Timestamp(start),
        "last_probed_at": pd.Timestamp(start),
    }


def test_detect_duplicate_files_flags_same_min_max_size_across_keys() -> None:
    t0 = datetime(2026, 4, 20, 22, 0, tzinfo=timezone.utc)
    df = pd.DataFrame.from_records([
        _row("a", 3489, start=t0, end=t0 + timedelta(minutes=25)),
        _row("b", 3489, start=t0, end=t0 + timedelta(minutes=25)),  # duplicate
        _row("c", 3489, start=t0 + timedelta(hours=1),
             end=t0 + timedelta(hours=1, minutes=25)),
    ])
    flags = detect_duplicate_files(df)
    assert len(flags) == 1
    assert flags[0].kind == "duplicate_file"
    assert set(flags[0].evidence["keys"]) == {"a", "b"}


def test_detect_upload_lag_outliers_flags_over_threshold() -> None:
    t0 = datetime(2026, 4, 20, 22, 0, tzinfo=timezone.utc)
    df = pd.DataFrame.from_records([
        _row("ok", 3489, start=t0, end=t0 + timedelta(minutes=25), upload_lag_s=1800),
        _row("bad", 3489, start=t0, end=t0 + timedelta(minutes=25), upload_lag_s=3 * 3600),
    ])
    flags = detect_upload_lag_outliers(df, _qf())
    assert len(flags) == 1
    assert flags[0].evidence["s3_key"] == "bad"


def test_detect_tiny_files() -> None:
    t0 = datetime(2026, 4, 20, 22, 0, tzinfo=timezone.utc)
    df = pd.DataFrame.from_records([
        _row("tiny", 3489, start=t0, end=t0 + timedelta(seconds=5)),
        _row("ok", 3489, start=t0, end=t0 + timedelta(seconds=30)),
    ])
    flags = detect_tiny_files(df, _qf())
    assert len(flags) == 1
    assert flags[0].evidence["s3_key"] == "tiny"


def test_detect_impossible_future_timestamp() -> None:
    now = datetime(2026, 4, 22, 12, 0, tzinfo=timezone.utc)
    df = pd.DataFrame.from_records([
        _row("future", 3489, start=now + timedelta(hours=1),
             end=now + timedelta(hours=2)),
        _row("old", 3489, start=datetime(2019, 1, 1, tzinfo=timezone.utc),
             end=datetime(2019, 1, 1, 1, tzinfo=timezone.utc)),
    ])
    flags = detect_impossible_timestamps(df, _qf(), as_of=now)
    kinds = {f.kind for f in flags}
    assert "future_timestamp" in kinds
    assert "pre_plausible_year" in kinds


def test_detect_silent_dropouts_with_empty_frame_flags_all_patients() -> None:
    flags = detect_silent_dropouts(
        pd.DataFrame(), _qf(), patients=[3489, 3525],
        as_of=datetime(2026, 4, 22, tzinfo=timezone.utc),
    )
    assert {f.patient_id for f in flags} == {3489, 3525}


def test_detect_silent_dropouts_respects_recent_data() -> None:
    as_of = datetime(2026, 4, 22, tzinfo=timezone.utc)
    df = pd.DataFrame.from_records([
        _row("recent", 3489,
             start=as_of - timedelta(hours=3), end=as_of - timedelta(hours=2)),
        _row("stale", 3525,
             start=as_of - timedelta(days=10), end=as_of - timedelta(days=10) + timedelta(hours=1)),
    ])
    flags = detect_silent_dropouts(df, _qf(), [3489, 3525], as_of=as_of)
    assert {f.patient_id for f in flags} == {3525}


def test_detect_all_returns_flat_list() -> None:
    t0 = datetime(2026, 4, 20, 22, 0, tzinfo=timezone.utc)
    df = pd.DataFrame.from_records([
        _row("a", 3489, start=t0, end=t0 + timedelta(minutes=25), upload_lag_s=3 * 3600),
    ])
    flags = detect_all(df, _qf(), patient_ids=[3489, 3525],
                      as_of=datetime(2026, 4, 22, tzinfo=timezone.utc))
    # Expect upload_lag_outlier + silent_dropout for 3525 at least.
    kinds = {f.kind for f in flags}
    assert "upload_lag_outlier" in kinds
    assert "silent_dropout" in kinds
