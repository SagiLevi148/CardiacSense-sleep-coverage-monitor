"""Local Parquet metadata cache.

Single source of truth: ``data/cache/files.parquet``. Rows are unique on ``s3_key``.
ETag is the content fingerprint used to decide whether a cached row is still valid
for a given S3 object.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from .config import NightSettings
from .night_logic import NIGHTS_COLUMNS, _empty_nights_frame, build_nights
from .probe_pool import ProbedFile
from .sessions import SESSIONS_COLUMNS, _empty_sessions_frame, build_sessions

logger = logging.getLogger(__name__)

# Columns for files.parquet (order-insensitive; we always reindex before writing).
FILES_COLUMNS: list[str] = [
    "s3_key",
    "patient_id",
    "bucket",
    "etag",
    "size_bytes",
    "filename_epoch_ms",
    "filename_upload_utc",
    "probed_min_ts_utc",
    "probed_max_ts_utc",
    "duration_s",
    "upload_lag_s",
    "probe_success",
    "probe_error",
    "first_seen_at",
    "last_probed_at",
]


@dataclass(frozen=True)
class CacheDecision:
    """Result of deciding what to do about a single discovered file vs the cache."""

    needs_probe: bool
    reason: str  # "new" | "etag_changed" | "prior_failure" | "cached"


def _empty_files_frame() -> pd.DataFrame:
    """Empty frame with the declared schema so joins don't blow up on a fresh cache."""
    return pd.DataFrame(
        {
            "s3_key": pd.Series(dtype="string"),
            "patient_id": pd.Series(dtype="int32"),
            "bucket": pd.Series(dtype="string"),
            "etag": pd.Series(dtype="string"),
            "size_bytes": pd.Series(dtype="int64"),
            "filename_epoch_ms": pd.Series(dtype="int64"),
            "filename_upload_utc": pd.Series(dtype="datetime64[ns, UTC]"),
            "probed_min_ts_utc": pd.Series(dtype="datetime64[ns, UTC]"),
            "probed_max_ts_utc": pd.Series(dtype="datetime64[ns, UTC]"),
            "duration_s": pd.Series(dtype="float32"),
            "upload_lag_s": pd.Series(dtype="float32"),
            "probe_success": pd.Series(dtype="bool"),
            "probe_error": pd.Series(dtype="string"),
            "first_seen_at": pd.Series(dtype="datetime64[ns, UTC]"),
            "last_probed_at": pd.Series(dtype="datetime64[ns, UTC]"),
        }
    )


class MetadataStore:
    def __init__(self, cache_dir: Path) -> None:
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.files_path = self.cache_dir / "files.parquet"
        self.sessions_path = self.cache_dir / "sessions.parquet"
        self.nights_path = self.cache_dir / "nights.parquet"
        self.run_log_path = self.cache_dir / "run_log.parquet"

    # ── Read ─────────────────────────────────────────────────────────────
    def load_files(self) -> pd.DataFrame:
        if not self.files_path.exists():
            return _empty_files_frame()
        df = pq.read_table(self.files_path).to_pandas()
        # Ensure columns exist even if schema evolves.
        for col in FILES_COLUMNS:
            if col not in df.columns:
                df[col] = _empty_files_frame()[col]
        return df[FILES_COLUMNS]

    def last_known_epoch_per_patient(self) -> dict[int, int]:
        """For each patient in the cache, the max ``filename_epoch_ms`` seen."""
        df = self.load_files()
        if df.empty:
            return {}
        grouped = df.groupby("patient_id")["filename_epoch_ms"].max()
        return {int(pid): int(epoch) for pid, epoch in grouped.items()}

    # ── Decide ───────────────────────────────────────────────────────────
    def decide(self, s3_key: str, etag: str, cached: pd.DataFrame | None = None) -> CacheDecision:
        """Decide whether to (re-)probe a file. Pass ``cached`` for batch decisions."""
        df = cached if cached is not None else self.load_files()
        row = df[df["s3_key"] == s3_key]
        if row.empty:
            return CacheDecision(needs_probe=True, reason="new")
        r = row.iloc[0]
        if str(r["etag"]) != etag:
            return CacheDecision(needs_probe=True, reason="etag_changed")
        if not bool(r["probe_success"]):
            return CacheDecision(needs_probe=True, reason="prior_failure")
        return CacheDecision(needs_probe=False, reason="cached")

    # ── Write ────────────────────────────────────────────────────────────
    def upsert_probed(self, bucket: str, probed: list[ProbedFile]) -> int:
        """Merge probed rows into files.parquet. Returns number of rows upserted.

        Existing rows with the same ``s3_key`` are overwritten; the original
        ``first_seen_at`` is preserved so we can audit when a file first appeared.
        """
        if not probed:
            return 0

        now = pd.Timestamp.now(tz=timezone.utc)
        existing = self.load_files()
        existing_first_seen = dict(zip(existing["s3_key"], existing["first_seen_at"]))

        records = []
        for pf in probed:
            d = pf.discovered
            dur = (
                (pf.probed_max_ts_utc - pf.probed_min_ts_utc).total_seconds()
                if pf.probe_success and pf.probed_min_ts_utc and pf.probed_max_ts_utc
                else None
            )
            upload_lag = (
                (d.filename_upload_utc - pf.probed_max_ts_utc).total_seconds()
                if pf.probe_success and pf.probed_max_ts_utc is not None
                else None
            )
            records.append(
                {
                    "s3_key": d.s3_key,
                    "patient_id": d.patient_id,
                    "bucket": bucket,
                    "etag": d.etag,
                    "size_bytes": d.size_bytes,
                    "filename_epoch_ms": d.filename_epoch_ms,
                    "filename_upload_utc": pd.Timestamp(d.filename_upload_utc),
                    "probed_min_ts_utc": pd.Timestamp(pf.probed_min_ts_utc) if pf.probed_min_ts_utc else pd.NaT,
                    "probed_max_ts_utc": pd.Timestamp(pf.probed_max_ts_utc) if pf.probed_max_ts_utc else pd.NaT,
                    "duration_s": dur,
                    "upload_lag_s": upload_lag,
                    "probe_success": pf.probe_success,
                    "probe_error": pf.probe_error,
                    "first_seen_at": existing_first_seen.get(d.s3_key, now),
                    "last_probed_at": now,
                }
            )

        new_df = pd.DataFrame.from_records(records)
        # Force UTC timezone on datetime columns written this run
        for col in ("filename_upload_utc", "probed_min_ts_utc", "probed_max_ts_utc", "first_seen_at", "last_probed_at"):
            if col in new_df.columns and not new_df[col].empty:
                new_df[col] = pd.to_datetime(new_df[col], utc=True)

        # Remove any existing rows for the upserted keys, then append.
        keep = existing[~existing["s3_key"].isin(new_df["s3_key"])]
        merged = pd.concat([keep, new_df], ignore_index=True)

        # Apply dtypes consistently before serializing.
        schema_frame = _empty_files_frame()
        for col, dtype in schema_frame.dtypes.items():
            if col in merged.columns and merged[col].dtype != dtype:
                try:
                    merged[col] = merged[col].astype(dtype)
                except (TypeError, ValueError):
                    pass

        merged = merged[FILES_COLUMNS]
        table = pa.Table.from_pandas(merged, preserve_index=False)
        pq.write_table(table, self.files_path)
        return len(new_df)

    # ── Sessions ─────────────────────────────────────────────────────────
    def load_sessions(self) -> pd.DataFrame:
        if not self.sessions_path.exists():
            return _empty_sessions_frame()
        df = pq.read_table(self.sessions_path).to_pandas()
        for col in SESSIONS_COLUMNS:
            if col not in df.columns:
                df[col] = _empty_sessions_frame()[col]
        return df[SESSIONS_COLUMNS]

    def write_sessions(self, sessions_df: pd.DataFrame) -> int:
        """Replace sessions.parquet with the given frame. Returns row count written."""
        schema = _empty_sessions_frame()
        df = sessions_df.copy()
        for col in SESSIONS_COLUMNS:
            if col not in df.columns:
                df[col] = schema[col]
        for col, dtype in schema.dtypes.items():
            if col in df.columns and df[col].dtype != dtype:
                try:
                    df[col] = df[col].astype(dtype)
                except (TypeError, ValueError):
                    pass
        df = df[SESSIONS_COLUMNS]
        table = pa.Table.from_pandas(df, preserve_index=False)
        pq.write_table(table, self.sessions_path)
        return len(df)

    def rebuild_sessions(self, gap_threshold_s: float) -> int:
        """Rebuild sessions.parquet from the current files.parquet cache.

        Full rebuild is cheap at our scale (cohort ≤ 50 patients, ≤ 10k files each).
        Returns the number of sessions written.
        """
        files = self.load_files()
        sessions = build_sessions(files, gap_threshold_s)
        return self.write_sessions(sessions)

    # ── Nights ───────────────────────────────────────────────────────────
    def load_nights(self) -> pd.DataFrame:
        if not self.nights_path.exists():
            return _empty_nights_frame()
        df = pq.read_table(self.nights_path).to_pandas()
        for col in NIGHTS_COLUMNS:
            if col not in df.columns:
                df[col] = _empty_nights_frame()[col]
        return df[NIGHTS_COLUMNS]

    def write_nights(self, nights_df: pd.DataFrame) -> int:
        schema = _empty_nights_frame()
        df = nights_df.copy()
        for col in NIGHTS_COLUMNS:
            if col not in df.columns:
                df[col] = schema[col]
        for col, dtype in schema.dtypes.items():
            if col in df.columns and df[col].dtype != dtype:
                try:
                    df[col] = df[col].astype(dtype)
                except (TypeError, ValueError):
                    pass
        df = df[NIGHTS_COLUMNS]
        table = pa.Table.from_pandas(df, preserve_index=False)
        pq.write_table(table, self.nights_path)
        return len(df)

    def rebuild_nights(self, settings: NightSettings) -> int:
        sessions = self.load_sessions()
        nights = build_nights(sessions, settings)
        return self.write_nights(nights)

    # ── Run log ──────────────────────────────────────────────────────────
    def append_run_log(self, entry: dict) -> None:
        """Append one row to run_log.parquet (audit trail of every invocation)."""
        new = pd.DataFrame.from_records([entry])
        if self.run_log_path.exists():
            existing = pq.read_table(self.run_log_path).to_pandas()
            merged = pd.concat([existing, new], ignore_index=True)
        else:
            merged = new
        table = pa.Table.from_pandas(merged, preserve_index=False)
        pq.write_table(table, self.run_log_path)

    def load_run_log(self) -> pd.DataFrame:
        if not self.run_log_path.exists():
            return pd.DataFrame()
        return pq.read_table(self.run_log_path).to_pandas()

    # ── Targeted invalidation ────────────────────────────────────────────
    def clear_patient(self, patient_id: int) -> int:
        """Remove cached rows for one patient. Derived tables rebuild on next run.

        Returns the number of files removed from files.parquet.
        """
        existing = self.load_files()
        if existing.empty:
            return 0
        before = len(existing)
        keep = existing[existing["patient_id"] != patient_id]
        removed = before - len(keep)
        if removed == 0:
            return 0
        table = pa.Table.from_pandas(keep[FILES_COLUMNS], preserve_index=False)
        pq.write_table(table, self.files_path)
        # Sessions/nights will be regenerated from the trimmed files table on next run.
        return removed
