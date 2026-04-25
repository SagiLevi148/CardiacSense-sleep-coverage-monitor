"""Detect data-quality anomalies over the cached file-level metadata.

Each check is deliberately simple and explainable; the goal is surfacing things
a human should look at on the dashboard, not "correcting" the data. Flags are
returned as a list of dataclass records; the dashboard and tests treat them
as data.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any

import pandas as pd

from .config import QualityFlagSettings


@dataclass(frozen=True)
class QualityFlag:
    patient_id: int | None   # None = cohort-level
    kind: str
    severity: str            # "info" | "warn" | "error"
    description: str
    evidence: dict[str, Any] = field(default_factory=dict)


def _good_files(files_df: pd.DataFrame) -> pd.DataFrame:
    if files_df.empty:
        return files_df
    return files_df[files_df["probe_success"].fillna(False).astype(bool)]


def detect_duplicate_files(files_df: pd.DataFrame) -> list[QualityFlag]:
    """Two files with the same (patient_id, probed_min_ts, probed_max_ts, size_bytes)
    but different S3 keys are probably double uploads."""
    df = _good_files(files_df)
    if df.empty:
        return []
    grouped = df.groupby(
        ["patient_id", "probed_min_ts_utc", "probed_max_ts_utc", "size_bytes"],
        dropna=False,
    )["s3_key"].apply(list)
    flags: list[QualityFlag] = []
    for (pid, mn, mx, size), keys in grouped.items():
        if len(keys) <= 1:
            continue
        flags.append(
            QualityFlag(
                patient_id=int(pid),
                kind="duplicate_file",
                severity="warn",
                description=f"{len(keys)} files with identical min/max/size for patient {pid}",
                evidence={
                    "keys": list(keys),
                    "probed_min_ts_utc": str(mn),
                    "probed_max_ts_utc": str(mx),
                    "size_bytes": int(size),
                },
            )
        )
    return flags


def detect_upload_lag_outliers(
    files_df: pd.DataFrame, settings: QualityFlagSettings,
) -> list[QualityFlag]:
    df = _good_files(files_df)
    if df.empty:
        return []
    limit_s = settings.upload_lag_outlier_min * 60
    bad = df[df["upload_lag_s"].fillna(0) > limit_s]
    return [
        QualityFlag(
            patient_id=int(r["patient_id"]),
            kind="upload_lag_outlier",
            severity="warn",
            description=(
                f"upload lag {float(r['upload_lag_s'])/60:.1f} min "
                f"exceeds {settings.upload_lag_outlier_min} min (connectivity issue?)"
            ),
            evidence={"s3_key": str(r["s3_key"]), "upload_lag_s": float(r["upload_lag_s"])},
        )
        for _, r in bad.iterrows()
    ]


def detect_tiny_files(
    files_df: pd.DataFrame, settings: QualityFlagSettings,
) -> list[QualityFlag]:
    df = _good_files(files_df)
    if df.empty:
        return []
    bad = df[df["duration_s"].fillna(0) < settings.tiny_file_max_duration_s]
    return [
        QualityFlag(
            patient_id=int(r["patient_id"]),
            kind="tiny_file",
            severity="info",
            description=f"duration {float(r['duration_s']):.1f}s < {settings.tiny_file_max_duration_s}s",
            evidence={"s3_key": str(r["s3_key"]), "duration_s": float(r["duration_s"])},
        )
        for _, r in bad.iterrows()
    ]


def detect_impossible_timestamps(
    files_df: pd.DataFrame,
    settings: QualityFlagSettings,
    as_of: datetime | None = None,
) -> list[QualityFlag]:
    """Flag files whose probed timestamps are in the future or before the earliest
    plausible year (device clock-drift or corruption)."""
    df = _good_files(files_df)
    if df.empty:
        return []
    if as_of is None:
        as_of = datetime.now(timezone.utc)
    tolerance = timedelta(minutes=settings.future_ts_tolerance_min)
    future_ts_upper = pd.Timestamp(as_of + tolerance)
    earliest = pd.Timestamp(f"{settings.earliest_plausible_year}-01-01", tz="UTC")

    flags: list[QualityFlag] = []
    # future
    fut = df[df["probed_max_ts_utc"] > future_ts_upper]
    for _, r in fut.iterrows():
        flags.append(QualityFlag(
            patient_id=int(r["patient_id"]),
            kind="future_timestamp",
            severity="error",
            description=f"probed_max_ts_utc {r['probed_max_ts_utc']} is in the future",
            evidence={"s3_key": str(r["s3_key"])},
        ))
    # pre-earliest-year
    pre = df[df["probed_min_ts_utc"] < earliest]
    for _, r in pre.iterrows():
        flags.append(QualityFlag(
            patient_id=int(r["patient_id"]),
            kind="pre_plausible_year",
            severity="error",
            description=f"probed_min_ts_utc {r['probed_min_ts_utc']} predates {settings.earliest_plausible_year}",
            evidence={"s3_key": str(r["s3_key"])},
        ))
    return flags


def detect_silent_dropouts(
    files_df: pd.DataFrame,
    settings: QualityFlagSettings,
    patients: list[int],
    as_of: datetime | None = None,
) -> list[QualityFlag]:
    """Flag patients with no file within `silent_dropout_days` of `as_of`."""
    if as_of is None:
        as_of = datetime.now(timezone.utc)
    cutoff = pd.Timestamp(as_of - timedelta(days=settings.silent_dropout_days))

    flags: list[QualityFlag] = []
    df = _good_files(files_df)
    for pid in patients:
        p_df = df[df["patient_id"] == pid] if not df.empty else df
        if p_df.empty:
            flags.append(QualityFlag(
                patient_id=pid,
                kind="silent_dropout",
                severity="warn",
                description=f"patient {pid} has no recorded files in the cache",
                evidence={},
            ))
            continue
        last = pd.to_datetime(p_df["probed_max_ts_utc"]).max()
        if last < cutoff:
            flags.append(QualityFlag(
                patient_id=pid,
                kind="silent_dropout",
                severity="warn",
                description=(
                    f"patient {pid} has no recording in the last "
                    f"{settings.silent_dropout_days} days (last: {last})"
                ),
                evidence={"last_recording_utc": str(last)},
            ))
    return flags


def detect_all(
    files_df: pd.DataFrame,
    settings: QualityFlagSettings,
    patient_ids: list[int],
    as_of: datetime | None = None,
) -> list[QualityFlag]:
    """Run every quality-flag check and return the flattened list."""
    return [
        *detect_duplicate_files(files_df),
        *detect_upload_lag_outliers(files_df, settings),
        *detect_tiny_files(files_df, settings),
        *detect_impossible_timestamps(files_df, settings, as_of=as_of),
        *detect_silent_dropouts(files_df, settings, patient_ids, as_of=as_of),
    ]
