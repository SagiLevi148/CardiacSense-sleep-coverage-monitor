"""Phase 3 tests: night classification from sessions."""
from __future__ import annotations

from datetime import datetime, time, timedelta, timezone
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

from sleep_monitor.config import NightSettings
from sleep_monitor.night_logic import NIGHTS_COLUMNS, build_nights


JERUSALEM = ZoneInfo("Asia/Jerusalem")


def _settings(
    *,
    window_start: time = time(22, 0),
    window_end: time = time(8, 0),
    full_ratio: float = 0.80,
    full_max_gap_min: int = 30,
    partial_ratio: float = 0.25,
    day_min_min: int = 20,
) -> NightSettings:
    return NightSettings(
        timezone="Asia/Jerusalem",
        window_start_local=window_start,
        window_end_local=window_end,
        full_night_min_coverage_ratio=full_ratio,
        full_night_max_largest_gap_min=full_max_gap_min,
        partial_night_min_coverage_ratio=partial_ratio,
        day_recording_min_duration_min=day_min_min,
    )


def _session(pid: int, start_local: datetime, duration: timedelta) -> dict:
    """Build one synthetic sessions-frame row from a local Asia/Jerusalem start."""
    if start_local.tzinfo is None:
        start_local = start_local.replace(tzinfo=JERUSALEM)
    start_utc = start_local.astimezone(timezone.utc)
    end_utc = start_utc + duration
    return {
        "session_id": f"{pid}_{int(start_utc.timestamp() * 1000)}",
        "patient_id": pid,
        "start_utc": pd.Timestamp(start_utc),
        "end_utc": pd.Timestamp(end_utc),
        "span_s": duration.total_seconds(),
        "recorded_s": duration.total_seconds(),
        "fragmentation_ratio": 0.0,
        "file_count": 1,
        "largest_internal_gap_s": 0.0,
        "internal_gap_count": 0,
        "s3_keys": ["fake"],
    }


def _df(rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame.from_records(rows)


def test_empty_sessions_returns_empty_nights() -> None:
    nights = build_nights(_df([]), _settings())
    assert nights.empty
    assert list(nights.columns) == NIGHTS_COLUMNS


def test_continuous_full_night_is_full_classified() -> None:
    # Night of 2026-04-20: 22:00 local on the 20th → 08:00 on the 21st.
    # Session: 22:30 local on 20th for 9 hours → covers 22:30→07:30 (9h out of 10h = 0.9).
    rows = [_session(3489, datetime(2026, 4, 20, 22, 30), timedelta(hours=9))]
    nights = build_nights(_df(rows), _settings())

    assert len(nights) == 1
    n = nights.iloc[0]
    assert n["patient_id"] == 3489
    assert n["local_date"] == "2026-04-20"
    assert n["classification"] == "full_night"
    assert n["coverage_ratio"] == pytest.approx(0.90, rel=0.001)
    assert n["session_count"] == 1
    # largest_gap = max(22:00→22:30=30m, 07:30→08:00=30m) = 30 min; within threshold.
    assert n["largest_gap_s"] == pytest.approx(1800, abs=1)
    assert n["worn_flag_heuristic"] is True or n["worn_flag_heuristic"] == True  # noqa: E712


def test_gap_in_the_middle_prevents_full_classification() -> None:
    # Two sessions with a 60-min gap in the middle of the night window; total
    # coverage may still be > 0.80 but largest_gap exceeds 30-min cap → partial.
    rows = [
        _session(3489, datetime(2026, 4, 20, 22, 30), timedelta(hours=4)),   # 22:30–02:30
        _session(3489, datetime(2026, 4, 21, 3, 30), timedelta(hours=4)),    # 03:30–07:30
    ]
    nights = build_nights(_df(rows), _settings())
    assert len(nights) == 1
    n = nights.iloc[0]
    # 8h out of 10h = 0.8 coverage — but the 60-min middle gap disqualifies "full".
    assert n["coverage_ratio"] == pytest.approx(0.80, abs=0.01)
    assert n["largest_gap_s"] == pytest.approx(3600, abs=1)
    assert n["classification"] == "partial_night"


def test_tiny_night_overlap_classified_as_partial_or_none() -> None:
    # 2h of recording near the window edge → 0.2 coverage → below partial threshold (0.25).
    rows = [_session(3489, datetime(2026, 4, 20, 23, 0), timedelta(hours=2))]
    nights = build_nights(_df(rows), _settings())
    n = nights.iloc[0]
    assert n["coverage_ratio"] == pytest.approx(0.20, abs=0.01)
    assert n["classification"] == "none"


def test_day_only_recording_surfaces_as_day_recording() -> None:
    # 1h session fully inside the day window (12:00–13:00 local on the 20th).
    rows = [_session(3489, datetime(2026, 4, 20, 12, 0), timedelta(hours=1))]
    nights = build_nights(_df(rows), _settings())
    # Expect a row for night-date 2026-04-20 with day_recording_s > 0 and no night coverage.
    n = nights[nights["local_date"] == "2026-04-20"].iloc[0]
    assert n["recorded_s_in_window"] == pytest.approx(0.0)
    assert n["day_recording_s"] == pytest.approx(3600, abs=1)
    assert n["classification"] == "none"


def test_day_recording_below_min_duration_is_zeroed() -> None:
    # 10-min day session < day_recording_min_duration_min (default 20) → zeroed.
    rows = [_session(3489, datetime(2026, 4, 20, 12, 0), timedelta(minutes=10))]
    nights = build_nights(_df(rows), _settings())
    # No night coverage and day below threshold → row is skipped entirely.
    assert nights.empty


def test_multiple_patients_produce_independent_nights() -> None:
    rows = [
        _session(3489, datetime(2026, 4, 20, 22, 30), timedelta(hours=8)),
        _session(3525, datetime(2026, 4, 20, 23, 30), timedelta(hours=6)),
    ]
    nights = build_nights(_df(rows), _settings())
    assert set(nights["patient_id"].unique()) == {3489, 3525}
    by_pid = {int(r["patient_id"]): r for _, r in nights.iterrows()}
    assert by_pid[3489]["coverage_ratio"] > by_pid[3525]["coverage_ratio"]


def test_multi_night_series_produces_one_row_per_night() -> None:
    # 9h at 22:30 yields coverage 0.9 with head=30m/tail=30m gaps (both within the
    # 30-min full_night cap) → full_night on every night.
    rows = [
        _session(3489, datetime(2026, 4, 20, 22, 30), timedelta(hours=9)),
        _session(3489, datetime(2026, 4, 21, 22, 30), timedelta(hours=9)),
        _session(3489, datetime(2026, 4, 22, 22, 30), timedelta(hours=9)),
    ]
    nights = build_nights(_df(rows), _settings())
    assert sorted(nights["local_date"].tolist()) == [
        "2026-04-20", "2026-04-21", "2026-04-22",
    ]
    assert (nights["classification"] == "full_night").all()
