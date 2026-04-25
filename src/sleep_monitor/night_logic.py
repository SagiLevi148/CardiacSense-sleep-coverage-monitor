"""Night classification from session intervals.

For each patient and each local-date D, we compute the night window
[22:00 local on D, 08:00 local on D+1], intersect it with overlapping sessions,
and classify the night as `full_night` / `partial_night` / `none` based on
coverage ratio and the largest internal gap.

The "night of D" belongs to the evening of D — i.e. the night of 2026-04-20
runs 22:00 on the 20th to 08:00 on the 21st (local Asia/Jerusalem).
"""
from __future__ import annotations

import logging
from datetime import date, datetime, time, timedelta
from zoneinfo import ZoneInfo

import pandas as pd

from .config import NightSettings

logger = logging.getLogger(__name__)

NIGHTS_COLUMNS: list[str] = [
    "night_id",
    "patient_id",
    "local_date",
    "local_tz",
    "night_start_local",
    "night_end_local",
    "recorded_s_in_window",
    "coverage_ratio",
    "session_count",
    "largest_gap_s",
    "classification",
    "day_recording_s",
    "worn_flag_heuristic",
]


def _empty_nights_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "night_id": pd.Series(dtype="string"),
            "patient_id": pd.Series(dtype="int32"),
            "local_date": pd.Series(dtype="string"),
            "local_tz": pd.Series(dtype="string"),
            "night_start_local": pd.Series(dtype="datetime64[ns]"),
            "night_end_local": pd.Series(dtype="datetime64[ns]"),
            "recorded_s_in_window": pd.Series(dtype="float32"),
            "coverage_ratio": pd.Series(dtype="float32"),
            "session_count": pd.Series(dtype="int32"),
            "largest_gap_s": pd.Series(dtype="float32"),
            "classification": pd.Series(dtype="string"),
            "day_recording_s": pd.Series(dtype="float32"),
            "worn_flag_heuristic": pd.Series(dtype="bool"),
        }
    )


def _window_for_date(
    local_date: date, tz: ZoneInfo, start: time, end: time,
) -> tuple[datetime, datetime]:
    s_local = datetime.combine(local_date, start).replace(tzinfo=tz)
    end_date = local_date + timedelta(days=1) if end <= start else local_date
    e_local = datetime.combine(end_date, end).replace(tzinfo=tz)
    return s_local, e_local


def _intersect(
    a_start: pd.Timestamp, a_end: pd.Timestamp,
    b_start: pd.Timestamp, b_end: pd.Timestamp,
) -> tuple[pd.Timestamp, pd.Timestamp] | None:
    lo = max(a_start, b_start)
    hi = min(a_end, b_end)
    if hi <= lo:
        return None
    return lo, hi


def _union_clips(
    clips: list[tuple[pd.Timestamp, pd.Timestamp]],
) -> list[list[pd.Timestamp]]:
    """Merge overlapping intervals so recorded_s never double-counts."""
    clips = sorted(clips)
    merged: list[list[pd.Timestamp]] = []
    for lo, hi in clips:
        if merged and lo <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], hi)
        else:
            merged.append([lo, hi])
    return merged


def _classify(coverage_ratio: float, largest_gap_s: float, s: NightSettings) -> str:
    if (coverage_ratio >= s.full_night_min_coverage_ratio
            and largest_gap_s <= s.full_night_max_largest_gap_min * 60):
        return "full_night"
    if coverage_ratio >= s.partial_night_min_coverage_ratio:
        return "partial_night"
    return "none"


def build_nights(sessions_df: pd.DataFrame, settings: NightSettings) -> pd.DataFrame:
    """Compute per-patient-per-night rows for all dates spanned by the sessions.

    Produces one row per night-date when *either* the night window *or* the
    paired daytime window has any recording (fully-empty nights are skipped so
    the table stays proportional to observations, not wall time).
    """
    if sessions_df.empty:
        return _empty_nights_frame()
    tz = ZoneInfo(settings.timezone)

    s = sessions_df.copy()
    s["start_utc"] = pd.to_datetime(s["start_utc"], utc=True)
    s["end_utc"] = pd.to_datetime(s["end_utc"], utc=True)

    records: list[dict] = []
    for pid, group in s.groupby("patient_id", sort=True):
        min_local = group["start_utc"].min().tz_convert(tz)
        max_local = group["end_utc"].max().tz_convert(tz)
        # Start one day earlier: a 22:00 session on the day *before* our min_local may
        # still belong to the previous night's window.
        d = (min_local - timedelta(days=1)).date()
        d_end = max_local.date()

        sessions = [
            (pd.Timestamp(row["start_utc"]), pd.Timestamp(row["end_utc"]))
            for _, row in group.iterrows()
        ]

        while d <= d_end:
            w_start_local, w_end_local = _window_for_date(
                d, tz, settings.window_start_local, settings.window_end_local,
            )
            w_start_utc = pd.Timestamp(w_start_local).tz_convert("UTC")
            w_end_utc = pd.Timestamp(w_end_local).tz_convert("UTC")
            window_s = (w_end_utc - w_start_utc).total_seconds()

            # Night-window clips.
            night_clips: list[tuple[pd.Timestamp, pd.Timestamp]] = []
            for st, en in sessions:
                clip = _intersect(st, en, w_start_utc, w_end_utc)
                if clip:
                    night_clips.append(clip)
            merged_night = _union_clips(night_clips)
            recorded_s = sum((hi - lo).total_seconds() for lo, hi in merged_night)
            coverage_ratio = (recorded_s / window_s) if window_s > 0 else 0.0

            if merged_night:
                gaps = [(merged_night[0][0] - w_start_utc).total_seconds()]
                for a, b in zip(merged_night, merged_night[1:]):
                    gaps.append((b[0] - a[1]).total_seconds())
                gaps.append((w_end_utc - merged_night[-1][1]).total_seconds())
                largest_gap_s = max(0.0, max(gaps))
            else:
                largest_gap_s = window_s  # fully empty night: gap is the entire window

            classification = _classify(coverage_ratio, largest_gap_s, settings)

            # Daytime window on the same calendar date D: [08:00 local D, 22:00 local D].
            day_s_local = datetime.combine(d, settings.window_end_local).replace(tzinfo=tz)
            day_e_local = datetime.combine(d, settings.window_start_local).replace(tzinfo=tz)
            day_start_utc = pd.Timestamp(day_s_local).tz_convert("UTC")
            day_end_utc = pd.Timestamp(day_e_local).tz_convert("UTC")

            day_clips: list[tuple[pd.Timestamp, pd.Timestamp]] = []
            for st, en in sessions:
                clip = _intersect(st, en, day_start_utc, day_end_utc)
                if clip:
                    day_clips.append(clip)
            merged_day = _union_clips(day_clips)
            day_recorded_s = sum((hi - lo).total_seconds() for lo, hi in merged_day)
            if day_recorded_s < settings.day_recording_min_duration_min * 60:
                day_recorded_s = 0.0

            # Skip fully-empty night-dates: no night overlap AND no qualifying day overlap.
            if recorded_s == 0 and day_recorded_s == 0:
                d += timedelta(days=1)
                continue

            records.append(
                {
                    "night_id": f"{int(pid)}_{d.isoformat()}",
                    "patient_id": int(pid),
                    "local_date": d.isoformat(),
                    "local_tz": settings.timezone,
                    "night_start_local": w_start_local.replace(tzinfo=None),
                    "night_end_local": w_end_local.replace(tzinfo=None),
                    "recorded_s_in_window": float(recorded_s),
                    "coverage_ratio": float(coverage_ratio),
                    "session_count": len(night_clips),
                    "largest_gap_s": float(largest_gap_s),
                    "classification": classification,
                    "day_recording_s": float(day_recorded_s),
                    "worn_flag_heuristic": coverage_ratio >= 0.5,
                }
            )
            d += timedelta(days=1)

    if not records:
        return _empty_nights_frame()

    df = pd.DataFrame.from_records(records)
    schema = _empty_nights_frame()
    for col, dtype in schema.dtypes.items():
        if col in df.columns and df[col].dtype != dtype:
            try:
                df[col] = df[col].astype(dtype)
            except (TypeError, ValueError):
                pass
    df = df[NIGHTS_COLUMNS].sort_values(["patient_id", "local_date"]).reset_index(drop=True)
    return df
