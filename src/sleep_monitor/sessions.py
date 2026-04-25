"""Session building: group consecutive files into continuous recording sessions.

A *session* is a run of files where consecutive files' recording spans are
separated by at most ``gap_threshold_s`` seconds. This absorbs the natural
~25-min chunk boundary plus upload jitter, but splits whenever the watch
is genuinely off for longer than the threshold.

Only successfully-probed files (probe_success=True) participate; failures are
excluded so we don't build sessions on bogus timestamps.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

import pandas as pd

logger = logging.getLogger(__name__)

SESSIONS_COLUMNS: list[str] = [
    "session_id",
    "patient_id",
    "start_utc",
    "end_utc",
    "span_s",
    "recorded_s",
    "fragmentation_ratio",
    "file_count",
    "largest_internal_gap_s",
    "internal_gap_count",
    "s3_keys",
]


def _empty_sessions_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "session_id": pd.Series(dtype="string"),
            "patient_id": pd.Series(dtype="int32"),
            "start_utc": pd.Series(dtype="datetime64[ns, UTC]"),
            "end_utc": pd.Series(dtype="datetime64[ns, UTC]"),
            "span_s": pd.Series(dtype="float32"),
            "recorded_s": pd.Series(dtype="float32"),
            "fragmentation_ratio": pd.Series(dtype="float32"),
            "file_count": pd.Series(dtype="int32"),
            "largest_internal_gap_s": pd.Series(dtype="float32"),
            "internal_gap_count": pd.Series(dtype="int32"),
            "s3_keys": pd.Series(dtype="object"),
        }
    )


@dataclass(frozen=True)
class _FileRow:
    s3_key: str
    start: pd.Timestamp
    end: pd.Timestamp


def _build_patient_sessions(
    patient_id: int, files: list[_FileRow], gap_threshold_s: float,
) -> list[dict]:
    """Group one patient's files into sessions by gap-threshold rule."""
    if not files:
        return []

    # Sort by start timestamp; ties broken by end to keep ordering stable.
    files = sorted(files, key=lambda f: (f.start, f.end))

    sessions: list[dict] = []
    current: list[_FileRow] = [files[0]]
    current_end: pd.Timestamp = files[0].end
    gaps: list[float] = []

    def _flush(bucket: list[_FileRow], bucket_gaps: list[float]) -> None:
        start = bucket[0].start
        end = max(f.end for f in bucket)
        span_s = float((end - start).total_seconds())
        recorded_s = float(sum((f.end - f.start).total_seconds() for f in bucket))
        # Numerical safety: recorded can slightly exceed span if files overlap; clamp ratio to [0, 1].
        if span_s > 0:
            frag = 1.0 - (recorded_s / span_s)
        else:
            frag = 0.0
        frag = max(0.0, min(1.0, frag))
        session_id = f"{patient_id}_{int(start.timestamp() * 1000)}"
        sessions.append(
            {
                "session_id": session_id,
                "patient_id": patient_id,
                "start_utc": start,
                "end_utc": end,
                "span_s": span_s,
                "recorded_s": recorded_s,
                "fragmentation_ratio": frag,
                "file_count": len(bucket),
                "largest_internal_gap_s": max(bucket_gaps) if bucket_gaps else 0.0,
                "internal_gap_count": len(bucket_gaps),
                "s3_keys": [f.s3_key for f in bucket],
            }
        )

    for nxt in files[1:]:
        gap_s = (nxt.start - current_end).total_seconds()
        if gap_s <= gap_threshold_s:
            current.append(nxt)
            # Only count positive gaps as internal gaps (overlaps → 0 contribution).
            gaps.append(max(0.0, gap_s))
            if nxt.end > current_end:
                current_end = nxt.end
        else:
            _flush(current, gaps)
            current = [nxt]
            current_end = nxt.end
            gaps = []
    _flush(current, gaps)

    return sessions


def build_sessions(files_df: pd.DataFrame, gap_threshold_s: float) -> pd.DataFrame:
    """Build sessions for all patients present in ``files_df``.

    Expects at least ``patient_id``, ``s3_key``, ``probed_min_ts_utc``,
    ``probed_max_ts_utc``, ``probe_success`` columns (as written by MetadataStore).
    """
    if files_df.empty:
        return _empty_sessions_frame()

    # Drop rows without usable probe data; build sessions only on verified files.
    good = files_df[
        files_df["probe_success"].fillna(False).astype(bool)
        & files_df["probed_min_ts_utc"].notna()
        & files_df["probed_max_ts_utc"].notna()
    ]
    if good.empty:
        return _empty_sessions_frame()

    all_records: list[dict] = []
    for pid, group in good.groupby("patient_id", sort=True):
        rows = [
            _FileRow(
                s3_key=str(r["s3_key"]),
                start=pd.Timestamp(r["probed_min_ts_utc"]),
                end=pd.Timestamp(r["probed_max_ts_utc"]),
            )
            for _, r in group.iterrows()
        ]
        all_records.extend(_build_patient_sessions(int(pid), rows, gap_threshold_s))

    if not all_records:
        return _empty_sessions_frame()

    df = pd.DataFrame.from_records(all_records)
    # Normalize dtypes to the declared schema.
    schema = _empty_sessions_frame()
    for col, dtype in schema.dtypes.items():
        if col in df.columns and df[col].dtype != dtype:
            try:
                df[col] = df[col].astype(dtype)
            except (TypeError, ValueError):
                pass
    df = df[SESSIONS_COLUMNS].sort_values(["patient_id", "start_utc"]).reset_index(drop=True)
    return df
