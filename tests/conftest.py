"""Shared fixtures for sleep-monitor tests.

No real AWS. All S3 interactions go through moto[s3].
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import boto3
import pytest
import yaml
from moto import mock_aws


# ── Config-loader fixtures (Phase 0) ────────────────────────────────────────

@pytest.fixture
def fake_existing_config(tmp_path: Path) -> Path:
    path = tmp_path / "downloader_config.json"
    path.write_text(
        json.dumps(
            {
                "environment": "prod",
                "environments": {
                    "prod": {
                        "aws_access_key_id": "AKIA_TEST_KEY",
                        "aws_secret_access_key": "TEST_SECRET",
                        "aws_region": "eu-central-1",
                        "account_id": "123456789012",
                    },
                    "staging": {
                        "aws_access_key_id": "AKIA_STAGING",
                        "aws_secret_access_key": "STAGING_SECRET",
                        "aws_region": "eu-central-1",
                        "account_id": "999999999999",
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    return path


@pytest.fixture
def project_with_configs(tmp_path: Path, fake_existing_config: Path) -> Path:
    (tmp_path / "conf").mkdir()
    settings = {
        "aws": {
            "existing_config_path": str(fake_existing_config),
            "environment": "prod",
            "flow": "sleep_flow",
        },
        "paths": {"cache_dir": "data/cache", "runs_dir": "data/runs"},
        "probe": {"probe_bytes": 8192, "max_workers": 4, "retry_on_failure": 1},
        "session": {"gap_threshold_min": 15},
        "night": {
            "timezone": "Asia/Jerusalem",
            "window_start_local": "22:00",
            "window_end_local": "08:00",
            "full_night_min_coverage_ratio": 0.80,
            "full_night_max_largest_gap_min": 30,
            "partial_night_min_coverage_ratio": 0.25,
            "day_recording_min_duration_min": 20,
        },
        "quality_flags": {
            "upload_lag_outlier_min": 120,
            "silent_dropout_days": 3,
            "tiny_file_max_duration_s": 10,
            "future_ts_tolerance_min": 5,
            "earliest_plausible_year": 2020,
        },
    }
    patients = {"patients": [
        {"id": 3489, "display_name": "P-3489", "cohort": "initial"},
        {"id": 3525, "display_name": "P-3525", "cohort": "initial"},
    ]}
    (tmp_path / "conf" / "settings.yaml").write_text(yaml.safe_dump(settings), encoding="utf-8")
    (tmp_path / "conf" / "patients.yaml").write_text(yaml.safe_dump(patients), encoding="utf-8")
    return tmp_path


# ── moto S3 fixtures (Phase 1) ──────────────────────────────────────────────

BUCKET = "123456789012-app-events"


def _csv_bytes(start: datetime, rows: int = 50, interval_ms: int = 1000) -> bytes:
    """Minimal CSV with sampling_time in epoch-ms format (matches existing probe)."""
    lines = ["sampling_time,value"]
    ts_ms = int(start.timestamp() * 1000)
    for i in range(rows):
        lines.append(f"{ts_ms + i * interval_ms},{i}")
    return "\n".join(lines).encode("utf-8")


def _sleep_flow_key(patient_id: int, upload_epoch_ms: int) -> str:
    return f"rearrangement/sleep_flow/sleep_flow_{patient_id}_{upload_epoch_ms}.csv"


@pytest.fixture
def s3_mock():
    """Start moto S3 and yield a boto3 client with an empty `BUCKET` created."""
    with mock_aws():
        client = boto3.client("s3", region_name="eu-central-1")
        client.create_bucket(
            Bucket=BUCKET,
            CreateBucketConfiguration={"LocationConstraint": "eu-central-1"},
        )
        yield client


@pytest.fixture
def upload_csv(s3_mock) -> Callable[..., str]:
    """Helper: upload a well-formed sleep_flow CSV and return its S3 key.

    `recording_start_utc` controls the CSV's first sampling_time.
    `upload_lag_s` is the difference between filename epoch and recording end.
    """
    def _upload(
        patient_id: int,
        recording_start_utc: datetime,
        duration_s: int = 1500,
        upload_lag_s: int = 1800,
        rows: int | None = None,
    ) -> str:
        interval_ms = 1000
        if rows is None:
            rows = max(2, duration_s)  # 1-second samples
        body = _csv_bytes(recording_start_utc, rows=rows, interval_ms=interval_ms)
        recording_end_utc = datetime.fromtimestamp(
            recording_start_utc.timestamp() + (rows - 1) * interval_ms / 1000,
            tz=timezone.utc,
        )
        filename_epoch_ms = int((recording_end_utc.timestamp() + upload_lag_s) * 1000)
        key = _sleep_flow_key(patient_id, filename_epoch_ms)
        s3_mock.put_object(Bucket=BUCKET, Key=key, Body=body)
        return key

    return _upload
