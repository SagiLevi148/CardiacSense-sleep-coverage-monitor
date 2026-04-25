"""Concurrent timestamp probing using the existing tool's ``probe_time_range``.

We call ``probe_time_range`` directly (rather than the existing ``parallel_probe``)
because we need to keep failures in the result set — the cache needs a row marked
``probe_success=False`` so we don't re-probe a broken file on every rerun.
"""
from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime

from core.probe import probe_time_range  # type: ignore[import-not-found]

from .s3_index import DiscoveredFile

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ProbedFile:
    discovered: DiscoveredFile
    probed_min_ts_utc: datetime | None
    probed_max_ts_utc: datetime | None
    probe_success: bool
    probe_error: str | None


def _probe_one(
    s3_client,
    bucket: str,
    discovered: DiscoveredFile,
    probe_bytes: int,
    retry_on_failure: int,
) -> ProbedFile:
    last_err: Exception | None = None
    for attempt in range(retry_on_failure + 1):
        try:
            min_ts, max_ts = probe_time_range(s3_client, bucket, discovered.s3_key, probe_bytes)
            return ProbedFile(
                discovered=discovered,
                probed_min_ts_utc=min_ts,
                probed_max_ts_utc=max_ts,
                probe_success=True,
                probe_error=None,
            )
        except Exception as exc:  # noqa: BLE001 — probe errors are heterogeneous (network, parse)
            last_err = exc
            if attempt < retry_on_failure:
                logger.debug("probe retry %d/%d for %s: %s", attempt + 1, retry_on_failure, discovered.s3_key, exc)
    logger.warning("probe failed for %s: %s", discovered.s3_key, last_err)
    return ProbedFile(
        discovered=discovered,
        probed_min_ts_utc=None,
        probed_max_ts_utc=None,
        probe_success=False,
        probe_error=str(last_err),
    )


def probe_many(
    s3_client,
    bucket: str,
    files: list[DiscoveredFile],
    *,
    max_workers: int = 16,
    probe_bytes: int = 8192,
    retry_on_failure: int = 1,
    progress_callback=None,
) -> list[ProbedFile]:
    """Probe each file in parallel. Returns a list of ``ProbedFile`` (success and failure).

    If ``progress_callback`` is given, it's invoked as ``cb(done, total)`` after each.
    """
    if not files:
        return []

    results: list[ProbedFile] = []
    total = len(files)
    done = 0

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {
            pool.submit(_probe_one, s3_client, bucket, f, probe_bytes, retry_on_failure): f
            for f in files
        }
        for fut in as_completed(futures):
            results.append(fut.result())
            done += 1
            if progress_callback is not None:
                try:
                    progress_callback(done, total)
                except Exception:
                    logger.exception("progress_callback failed")

    return results
