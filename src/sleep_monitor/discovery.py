"""Orchestrates the discover -> decide -> probe -> upsert loop for a cohort."""
from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import date, datetime, timezone

from core.s3_client import create_s3_client  # type: ignore[import-not-found]

from ._bridge import build_app_config
from .config import Settings
from .metadata_store import MetadataStore
from .probe_pool import ProbedFile, probe_many
from .s3_index import DiscoveredFile, iter_cohort_listings

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class DiscoveryReport:
    files_discovered: int
    files_probed: int
    files_cached: int
    probe_failures: int
    per_patient: dict[int, dict[str, int]]  # pid -> {"discovered", "probed", "cached", "failed"}


def discover_and_cache(
    settings: Settings,
    store: MetadataStore,
    *,
    force_reprobe: bool = False,
    patients: list[int] | None = None,
    since: date | None = None,
) -> DiscoveryReport:
    """For each tracked patient, list S3, probe new/changed files, upsert into cache.

    ``since`` is a lower-bound calendar date (UTC) on the filename-upload epoch.
    It only applies on the listing side — the cache is never dropped retroactively.
    It's an approximation (filename_epoch is upload time, not recording time), but
    upload lag is typically ~30 min so it's a solid coarse filter.
    """
    cohort = [p.id for p in settings.patients]
    if patients is not None:
        cohort = [pid for pid in cohort if pid in patients]

    app_config = build_app_config(settings)
    flow_config = app_config.get_flow(settings.aws.flow)
    s3_client = create_s3_client(app_config, flow_config)
    bucket = settings.aws.bucket

    last_known = {} if force_reprobe else store.last_known_epoch_per_patient()
    if since is not None:
        since_ms = int(datetime(
            since.year, since.month, since.day, tzinfo=timezone.utc,
        ).timestamp() * 1000)
        # Raise each patient's floor to max(cached_high_watermark, since).
        for pid in cohort:
            last_known[pid] = max(last_known.get(pid, 0), since_ms)
    cached_df = store.load_files()

    per_patient: dict[int, dict[str, int]] = {}
    total_discovered = total_probed = total_cached = total_failed = 0

    for pid, discovered in iter_cohort_listings(
        s3_client, bucket, cohort, last_known_epoch_per_patient=last_known,
    ):
        to_probe: list[DiscoveredFile] = []
        cached_count = 0
        for f in discovered:
            if force_reprobe:
                to_probe.append(f)
                continue
            decision = store.decide(f.s3_key, f.etag, cached=cached_df)
            if decision.needs_probe:
                to_probe.append(f)
            else:
                cached_count += 1

        logger.info(
            "patient %d: %d discovered, %d need probing, %d cached",
            pid, len(discovered), len(to_probe), cached_count,
        )

        probed: list[ProbedFile] = probe_many(
            s3_client, bucket, to_probe,
            max_workers=settings.probe.max_workers,
            probe_bytes=settings.probe.probe_bytes,
            retry_on_failure=settings.probe.retry_on_failure,
        )
        if probed:
            store.upsert_probed(bucket, probed)
            cached_df = store.load_files()  # refresh snapshot so the next patient sees fresh state

        failed = sum(1 for p in probed if not p.probe_success)
        per_patient[pid] = {
            "discovered": len(discovered),
            "probed": len(probed),
            "cached": cached_count,
            "failed": failed,
        }
        total_discovered += len(discovered)
        total_probed += len(probed)
        total_cached += cached_count
        total_failed += failed

    return DiscoveryReport(
        files_discovered=total_discovered,
        files_probed=total_probed,
        files_cached=total_cached,
        probe_failures=total_failed,
        per_patient=per_patient,
    )
