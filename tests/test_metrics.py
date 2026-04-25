"""Phase 4 tests: per-patient + cohort metrics from synthetic frames."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pandas as pd

from sleep_monitor.config import Patient
from sleep_monitor.metrics import (
    CohortMetrics, PatientMetrics,
    compute_cohort_metrics, compute_patient_metrics,
)


def _patient(pid: int = 3489) -> Patient:
    return Patient(id=pid, display_name=f"P-{pid}", cohort="test")


def _files_row(pid: int, key: str, start: datetime, end: datetime) -> dict:
    return {
        "s3_key": key,
        "patient_id": pid,
        "bucket": "b",
        "etag": "e",
        "size_bytes": 1024,
        "filename_epoch_ms": int(end.timestamp() * 1000),
        "filename_upload_utc": pd.Timestamp(end),
        "probed_min_ts_utc": pd.Timestamp(start),
        "probed_max_ts_utc": pd.Timestamp(end),
        "duration_s": (end - start).total_seconds(),
        "upload_lag_s": 1800.0,
        "probe_success": True,
        "probe_error": None,
        "first_seen_at": pd.Timestamp(start),
        "last_probed_at": pd.Timestamp(start),
    }


def _session_row(pid: int, start: datetime, end: datetime, *, file_count: int = 1) -> dict:
    span = (end - start).total_seconds()
    return {
        "session_id": f"{pid}_{int(start.timestamp() * 1000)}",
        "patient_id": pid,
        "start_utc": pd.Timestamp(start),
        "end_utc": pd.Timestamp(end),
        "span_s": span,
        "recorded_s": span,
        "fragmentation_ratio": 0.0,
        "file_count": file_count,
        "largest_internal_gap_s": 0.0,
        "internal_gap_count": 0,
        "s3_keys": [f"k{i}" for i in range(file_count)],
    }


def _night_row(pid: int, local_date: str, classification: str, coverage: float) -> dict:
    return {
        "night_id": f"{pid}_{local_date}",
        "patient_id": pid,
        "local_date": local_date,
        "local_tz": "Asia/Jerusalem",
        "night_start_local": pd.Timestamp(f"{local_date}T22:00:00"),
        "night_end_local": pd.Timestamp(f"{local_date}T08:00:00") + pd.Timedelta(days=1),
        "recorded_s_in_window": coverage * 36000,
        "coverage_ratio": coverage,
        "session_count": 1,
        "largest_gap_s": 900.0 if classification == "full_night" else 3600.0,
        "classification": classification,
        "day_recording_s": 0.0,
        "worn_flag_heuristic": coverage >= 0.5,
    }


def test_empty_inputs_yield_zero_metrics() -> None:
    m = compute_patient_metrics(_patient(), pd.DataFrame(), pd.DataFrame(), pd.DataFrame())
    assert isinstance(m, PatientMetrics)
    assert m.file_count == 0
    assert m.full_nights == 0
    assert m.total_recorded_hours == 0.0
    assert m.fragmentation_index == 0.0


def test_counts_and_hours_from_sessions() -> None:
    t0 = datetime(2026, 4, 20, 22, 30, tzinfo=timezone.utc)
    files = pd.DataFrame.from_records([
        _files_row(3489, "a", t0, t0 + timedelta(minutes=25)),
        _files_row(3489, "b", t0 + timedelta(minutes=30), t0 + timedelta(minutes=55)),
    ])
    sessions = pd.DataFrame.from_records([
        _session_row(3489, t0, t0 + timedelta(minutes=55), file_count=2),
    ])
    nights = pd.DataFrame.from_records([
        _night_row(3489, "2026-04-20", "partial_night", 0.40),
    ])
    m = compute_patient_metrics(_patient(3489), files, sessions, nights)
    assert m.file_count == 2
    assert m.session_count == 1
    assert m.total_recorded_hours > 0.9  # 55 min ≈ 0.917 h
    assert m.partial_nights == 1
    assert m.full_nights == 0
    assert m.first_recording_date == "2026-04-20"


def test_full_night_streak_is_computed() -> None:
    pid = 3489
    sessions = pd.DataFrame.from_records([
        _session_row(pid, datetime(2026, 4, d, 22, 30, tzinfo=timezone.utc),
                     datetime(2026, 4, d + 1, 7, 30, tzinfo=timezone.utc))
        for d in (20, 21, 22, 24)   # gap on the 23rd → breaks the streak
    ])
    nights = pd.DataFrame.from_records([
        _night_row(pid, "2026-04-20", "full_night", 0.90),
        _night_row(pid, "2026-04-21", "full_night", 0.90),
        _night_row(pid, "2026-04-22", "full_night", 0.90),
        _night_row(pid, "2026-04-24", "full_night", 0.90),
    ])
    m = compute_patient_metrics(_patient(pid), pd.DataFrame(), sessions, nights)
    assert m.full_nights == 4
    assert m.longest_full_night_streak == 3


def test_cohort_aggregates_across_patients() -> None:
    t0 = datetime(2026, 4, 20, 22, 30, tzinfo=timezone.utc)
    files = pd.DataFrame.from_records([
        _files_row(3489, "a", t0, t0 + timedelta(hours=1)),
        _files_row(3525, "b", t0, t0 + timedelta(hours=2)),
    ])
    sessions = pd.DataFrame.from_records([
        _session_row(3489, t0, t0 + timedelta(hours=1)),
        _session_row(3525, t0, t0 + timedelta(hours=2)),
    ])
    nights = pd.DataFrame.from_records([
        _night_row(3489, "2026-04-20", "partial_night", 0.30),
        _night_row(3525, "2026-04-20", "full_night", 0.90),
    ])
    patients = [_patient(3489), _patient(3525)]
    cm = compute_cohort_metrics(patients, files, sessions, nights)
    assert isinstance(cm, CohortMetrics)
    assert cm.patient_count == 2
    assert cm.total_files == 2
    assert cm.total_full_nights == 1
    assert cm.total_recorded_hours >= 3.0
