"""Phase 2 tests: gap-based session building from files.parquet rows."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import pytest

from sleep_monitor.metadata_store import MetadataStore
from sleep_monitor.sessions import SESSIONS_COLUMNS, build_sessions


def _row(
    s3_key: str,
    patient_id: int,
    start: datetime,
    end: datetime,
    *,
    probe_success: bool = True,
) -> dict:
    return {
        "s3_key": s3_key,
        "patient_id": patient_id,
        "bucket": "test-bucket",
        "etag": "etag-" + s3_key[-4:],
        "size_bytes": 1024,
        "filename_epoch_ms": int(end.timestamp() * 1000) + 1_800_000,
        "filename_upload_utc": pd.Timestamp(end + timedelta(minutes=30)),
        "probed_min_ts_utc": pd.Timestamp(start),
        "probed_max_ts_utc": pd.Timestamp(end),
        "duration_s": float((end - start).total_seconds()),
        "upload_lag_s": 1800.0,
        "probe_success": probe_success,
        "probe_error": None,
        "first_seen_at": pd.Timestamp(start),
        "last_probed_at": pd.Timestamp(start),
    }


def _df(rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame.from_records(rows)


def test_empty_input_returns_empty_frame_with_schema() -> None:
    df = build_sessions(_df([]), gap_threshold_s=900)
    assert df.empty
    assert list(df.columns) == SESSIONS_COLUMNS


def test_single_file_produces_single_session() -> None:
    t0 = datetime(2026, 3, 1, 22, 0, tzinfo=timezone.utc)
    rows = [_row("k1", 3489, t0, t0 + timedelta(minutes=25))]
    sessions = build_sessions(_df(rows), gap_threshold_s=900)

    assert len(sessions) == 1
    s = sessions.iloc[0]
    assert s["patient_id"] == 3489
    assert s["file_count"] == 1
    assert s["internal_gap_count"] == 0
    assert s["largest_internal_gap_s"] == pytest.approx(0.0)
    assert s["span_s"] == pytest.approx(s["recorded_s"])
    assert s["fragmentation_ratio"] == pytest.approx(0.0)
    assert s["s3_keys"] == ["k1"]
    # Session id format: "{patient_id}_{start_ms}"
    assert s["session_id"].startswith("3489_")


def test_two_close_files_merge_into_one_session() -> None:
    t0 = datetime(2026, 3, 1, 22, 0, tzinfo=timezone.utc)
    # Chunk A: 22:00–22:25. Chunk B: 22:30–22:55 (5-minute gap, well under 15-min threshold).
    rows = [
        _row("k1", 3489, t0, t0 + timedelta(minutes=25)),
        _row("k2", 3489, t0 + timedelta(minutes=30), t0 + timedelta(minutes=55)),
    ]
    s = build_sessions(_df(rows), gap_threshold_s=900).iloc[0]
    assert s["file_count"] == 2
    assert s["internal_gap_count"] == 1
    assert s["largest_internal_gap_s"] == pytest.approx(300.0)  # 5 min
    assert s["span_s"] == pytest.approx(55 * 60.0)
    assert s["recorded_s"] == pytest.approx(50 * 60.0)  # two 25-min chunks
    assert 0.09 < s["fragmentation_ratio"] < 0.1
    assert s["s3_keys"] == ["k1", "k2"]


def test_large_gap_splits_into_two_sessions() -> None:
    t0 = datetime(2026, 3, 1, 22, 0, tzinfo=timezone.utc)
    # Chunk A ends at 22:25; Chunk B starts at 23:00 (35-min gap; exceeds 15-min threshold).
    rows = [
        _row("k1", 3489, t0, t0 + timedelta(minutes=25)),
        _row("k2", 3489, t0 + timedelta(hours=1), t0 + timedelta(hours=1, minutes=25)),
    ]
    out = build_sessions(_df(rows), gap_threshold_s=900)
    assert len(out) == 2
    assert out["file_count"].tolist() == [1, 1]
    assert out["session_id"].iloc[0] != out["session_id"].iloc[1]


def test_sessions_are_isolated_per_patient() -> None:
    t0 = datetime(2026, 3, 1, 22, 0, tzinfo=timezone.utc)
    rows = [
        _row("a", 3489, t0, t0 + timedelta(minutes=25)),
        _row("b", 3489, t0 + timedelta(minutes=30), t0 + timedelta(minutes=55)),
        _row("c", 3525, t0, t0 + timedelta(minutes=25)),
    ]
    out = build_sessions(_df(rows), gap_threshold_s=900)
    assert len(out) == 2
    by_pid = {int(r["patient_id"]): r for _, r in out.iterrows()}
    assert by_pid[3489]["file_count"] == 2
    assert by_pid[3525]["file_count"] == 1


def test_failed_probes_are_excluded() -> None:
    t0 = datetime(2026, 3, 1, 22, 0, tzinfo=timezone.utc)
    rows = [
        _row("good", 3489, t0, t0 + timedelta(minutes=25)),
        _row("bad", 3489, t0, t0 + timedelta(minutes=25), probe_success=False),
    ]
    out = build_sessions(_df(rows), gap_threshold_s=900)
    assert len(out) == 1
    assert out.iloc[0]["s3_keys"] == ["good"]


def test_rebuild_sessions_from_files_roundtrip(tmp_path: Path) -> None:
    t0 = datetime(2026, 3, 1, 22, 0, tzinfo=timezone.utc)
    rows = [
        _row("k1", 3489, t0, t0 + timedelta(minutes=25)),
        _row("k2", 3489, t0 + timedelta(minutes=30), t0 + timedelta(minutes=55)),
        _row("k3", 3525, t0, t0 + timedelta(minutes=25)),
    ]
    store = MetadataStore(tmp_path / "cache")

    # Seed files.parquet by writing directly via pyarrow (skip the probed-upsert path).
    import pyarrow as pa
    import pyarrow.parquet as pq

    from sleep_monitor.metadata_store import FILES_COLUMNS
    df = _df(rows)[FILES_COLUMNS]
    pq.write_table(pa.Table.from_pandas(df, preserve_index=False), store.files_path)

    n = store.rebuild_sessions(gap_threshold_s=900)
    assert n == 2  # one merged for 3489, one standalone for 3525
    loaded = store.load_sessions()
    assert list(loaded.columns) == SESSIONS_COLUMNS
    assert sorted(loaded["patient_id"].tolist()) == [3489, 3525]
