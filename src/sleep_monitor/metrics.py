"""Aggregate metrics per patient and across the cohort.

Everything here is computed from the local Parquet cache (files, sessions, nights);
nothing calls S3. Metrics are pure over their inputs, so the dashboard (and tests)
can feed synthetic frames in.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timezone
from typing import Any

import pandas as pd

from .config import Patient


@dataclass(frozen=True)
class PatientMetrics:
    patient_id: int
    display_name: str
    cohort: str
    # Volumes
    file_count: int
    session_count: int
    total_recorded_hours: float
    total_day_hours: float
    # Calendar
    first_recording_date: str | None        # ISO date or None
    last_recording_date: str | None
    days_observed: int
    days_with_any_recording: int
    # Nights
    nights_with_any_data: int
    full_nights: int
    partial_nights: int
    zero_nights: int
    longest_full_night_streak: int
    # Shape
    median_coverage_ratio: float
    median_largest_gap_min: float
    median_session_duration_min: float
    # Fragmentation
    fragmentation_index: float


@dataclass(frozen=True)
class CohortMetrics:
    generated_at: str                        # ISO UTC
    patient_count: int
    total_files: int
    total_recorded_hours: float
    total_full_nights: int
    patients: list[PatientMetrics] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["patients"] = [asdict(p) for p in self.patients]
        return d


def _hours(seconds: float | int) -> float:
    return float(seconds) / 3600.0


def _longest_true_streak(bools: list[bool]) -> int:
    best = cur = 0
    for b in bools:
        cur = cur + 1 if b else 0
        if cur > best:
            best = cur
    return best


def compute_patient_metrics(
    patient: Patient,
    files_df: pd.DataFrame,
    sessions_df: pd.DataFrame,
    nights_df: pd.DataFrame,
) -> PatientMetrics:
    pid = patient.id
    p_files = files_df[files_df["patient_id"] == pid] if not files_df.empty else files_df
    p_sessions = (
        sessions_df[sessions_df["patient_id"] == pid] if not sessions_df.empty else sessions_df
    )
    p_nights = nights_df[nights_df["patient_id"] == pid] if not nights_df.empty else nights_df

    good_files = p_files[p_files["probe_success"].fillna(False).astype(bool)] if not p_files.empty else p_files
    file_count = int(len(p_files))
    session_count = int(len(p_sessions))

    total_recorded_s = float(p_sessions["recorded_s"].sum()) if not p_sessions.empty else 0.0
    total_day_s = float(p_nights["day_recording_s"].sum()) if not p_nights.empty else 0.0

    # Calendar coverage (based on session start dates in UTC — acceptable for Phase 1).
    first_rec: str | None = None
    last_rec: str | None = None
    days_observed = 0
    days_with_any = 0
    if not p_sessions.empty:
        starts = pd.to_datetime(p_sessions["start_utc"], utc=True).dt.date
        first = starts.min()
        last = starts.max()
        first_rec = first.isoformat()
        last_rec = last.isoformat()
        days_observed = int((last - first).days + 1)
        days_with_any = int(starts.nunique())

    # Night classifications.
    if not p_nights.empty:
        cls = p_nights["classification"]
        full = int((cls == "full_night").sum())
        partial = int((cls == "partial_night").sum())
        zero = int((cls == "none").sum())
        any_data = int((p_nights["recorded_s_in_window"] > 0).sum())

        # Streak of consecutive calendar dates classified as full_night.
        sorted_n = p_nights.sort_values("local_date")
        local_dates = [date.fromisoformat(s) for s in sorted_n["local_date"].tolist()]
        classifications = sorted_n["classification"].tolist()
        # Walk the observed date range; a missing date breaks the streak.
        if local_dates:
            span = (local_dates[-1] - local_dates[0]).days + 1
            by_date = dict(zip(local_dates, classifications))
            bools = [
                by_date.get(local_dates[0] + pd.Timedelta(days=i).to_pytimedelta()) == "full_night"
                for i in range(span)
            ]
            longest_streak = _longest_true_streak(bools)
        else:
            longest_streak = 0

        median_cov = float(p_nights["coverage_ratio"].median())
        median_gap_min = float(p_nights["largest_gap_s"].median()) / 60.0
    else:
        full = partial = zero = any_data = 0
        longest_streak = 0
        median_cov = 0.0
        median_gap_min = 0.0

    # Session shape.
    if not p_sessions.empty:
        median_sess_min = float(p_sessions["span_s"].median()) / 60.0
        span_total = float(p_sessions["span_s"].sum())
        frag = 1.0 - (total_recorded_s / span_total) if span_total > 0 else 0.0
        frag = max(0.0, min(1.0, frag))
    else:
        median_sess_min = 0.0
        frag = 0.0

    return PatientMetrics(
        patient_id=pid,
        display_name=patient.display_name,
        cohort=patient.cohort,
        file_count=file_count,
        session_count=session_count,
        total_recorded_hours=_hours(total_recorded_s),
        total_day_hours=_hours(total_day_s),
        first_recording_date=first_rec,
        last_recording_date=last_rec,
        days_observed=days_observed,
        days_with_any_recording=days_with_any,
        nights_with_any_data=any_data,
        full_nights=full,
        partial_nights=partial,
        zero_nights=zero,
        longest_full_night_streak=longest_streak,
        median_coverage_ratio=median_cov,
        median_largest_gap_min=median_gap_min,
        median_session_duration_min=median_sess_min,
        fragmentation_index=frag,
    )


def compute_cohort_metrics(
    patients: list[Patient],
    files_df: pd.DataFrame,
    sessions_df: pd.DataFrame,
    nights_df: pd.DataFrame,
) -> CohortMetrics:
    pm = [compute_patient_metrics(p, files_df, sessions_df, nights_df) for p in patients]
    return CohortMetrics(
        generated_at=datetime.now(timezone.utc).isoformat(),
        patient_count=len(pm),
        total_files=sum(p.file_count for p in pm),
        total_recorded_hours=round(sum(p.total_recorded_hours for p in pm), 2),
        total_full_nights=sum(p.full_nights for p in pm),
        patients=pm,
    )
