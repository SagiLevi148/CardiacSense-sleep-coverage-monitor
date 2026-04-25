"""Incremental S3 listing for sleep_flow.

We need ETag for cache invalidation, which the existing tool's ``list_patient_files``
doesn't expose. Rather than modify the existing project, this module re-implements
the same tight-prefix + ``StartAfter`` pattern and keeps ETag + LastModified.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime
from typing import Iterator

from core.time_utils import epoch_ms_to_datetime, extract_filename_epoch  # type: ignore[import-not-found]

logger = logging.getLogger(__name__)

# sleep_flow is the only scoped flow in Phase 1; constants match config.json:flows.sleep_flow.
_SLEEP_FLOW_PREFIX = "rearrangement/sleep_flow/"


@dataclass(frozen=True)
class DiscoveredFile:
    """One S3 object discovered during listing. Enriched later by probing."""

    s3_key: str
    patient_id: int
    size_bytes: int
    etag: str
    last_modified_utc: datetime
    filename_epoch_ms: int
    filename_upload_utc: datetime


def _patient_prefix(patient_id: int) -> str:
    return f"{_SLEEP_FLOW_PREFIX}sleep_flow_{patient_id}_"


def list_patient_files(
    s3_client,
    bucket: str,
    patient_id: int,
    *,
    start_after_epoch_ms: int | None = None,
) -> list[DiscoveredFile]:
    """List all sleep_flow CSVs for a patient, optionally skipping files at or before
    ``start_after_epoch_ms``.

    Using ``StartAfter`` means an incremental rerun sees only keys uploaded *after*
    the last one we've cached — the whole point of the incremental design.
    """
    prefix = _patient_prefix(patient_id)
    kwargs: dict = {"Bucket": bucket, "Prefix": prefix, "MaxKeys": 1000}
    if start_after_epoch_ms is not None:
        # StartAfter is lexicographic on the key — include .csv so the exact
        # boundary file is excluded, not just its numeric-prefix variant.
        kwargs["StartAfter"] = f"{prefix}{start_after_epoch_ms}.csv"

    results: list[DiscoveredFile] = []
    continuation: str | None = None

    while True:
        call_kwargs = dict(kwargs)
        if continuation:
            call_kwargs["ContinuationToken"] = continuation
        resp = s3_client.list_objects_v2(**call_kwargs)

        for obj in resp.get("Contents", []):
            key: str = obj["Key"]
            if not key.endswith(".csv"):
                continue
            try:
                epoch_ms = extract_filename_epoch(key)
            except ValueError:
                logger.warning("skipping unrecognized filename: %s", key)
                continue
            results.append(
                DiscoveredFile(
                    s3_key=key,
                    patient_id=patient_id,
                    size_bytes=int(obj["Size"]),
                    # ETag comes quoted from S3 — strip the quotes for comparability.
                    etag=str(obj["ETag"]).strip('"'),
                    last_modified_utc=obj["LastModified"],
                    filename_epoch_ms=epoch_ms,
                    filename_upload_utc=epoch_ms_to_datetime(epoch_ms),
                )
            )

        if resp.get("IsTruncated"):
            continuation = resp["NextContinuationToken"]
        else:
            break

    # Sort by upload epoch ascending so callers can reason about "newest" trivially.
    results.sort(key=lambda f: f.filename_epoch_ms)
    return results


def iter_cohort_listings(
    s3_client,
    bucket: str,
    patient_ids: list[int],
    *,
    last_known_epoch_per_patient: dict[int, int] | None = None,
) -> Iterator[tuple[int, list[DiscoveredFile]]]:
    """Yield ``(patient_id, discovered_files)`` for each patient in order.

    ``last_known_epoch_per_patient`` lets callers drive incrementality: for each
    patient we pass the previously-max filename_epoch_ms as ``StartAfter`` so the
    S3 response contains only genuinely new keys.
    """
    last_known = last_known_epoch_per_patient or {}
    for pid in patient_ids:
        yield pid, list_patient_files(
            s3_client, bucket, pid, start_after_epoch_ms=last_known.get(pid)
        )
