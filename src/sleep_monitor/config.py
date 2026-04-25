"""Load and validate sleep-monitor configuration.

Two config files:
- `config/settings.yaml` — global thresholds + pointer to existing project's config.json
- `config/patients.yaml` — cohort to track

PROD AWS credentials are never stored in this project. They are read from the existing
downloader tool's config.json (pointed to by settings.aws.existing_config_path), which
already holds STAGING and PROD environments.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import time
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class Patient:
    id: int
    display_name: str
    cohort: str = "default"


@dataclass(frozen=True)
class AwsSettings:
    existing_config_path: Path
    environment: str            # "prod" or "staging"
    flow: str                   # "sleep_flow"

    aws_access_key_id: str
    aws_secret_access_key: str
    aws_region: str
    account_id: str

    @property
    def bucket(self) -> str:
        return f"{self.account_id}-app-events"


@dataclass(frozen=True)
class PathSettings:
    cache_dir: Path
    runs_dir: Path


@dataclass(frozen=True)
class ProbeSettings:
    probe_bytes: int
    max_workers: int
    retry_on_failure: int


@dataclass(frozen=True)
class SessionSettings:
    gap_threshold_min: int

    @property
    def gap_threshold_s(self) -> int:
        return self.gap_threshold_min * 60


@dataclass(frozen=True)
class NightSettings:
    timezone: str
    window_start_local: time
    window_end_local: time
    full_night_min_coverage_ratio: float
    full_night_max_largest_gap_min: int
    partial_night_min_coverage_ratio: float
    day_recording_min_duration_min: int


@dataclass(frozen=True)
class QualityFlagSettings:
    upload_lag_outlier_min: int
    silent_dropout_days: int
    tiny_file_max_duration_s: int
    future_ts_tolerance_min: int
    earliest_plausible_year: int


@dataclass(frozen=True)
class Settings:
    aws: AwsSettings
    paths: PathSettings
    probe: ProbeSettings
    session: SessionSettings
    night: NightSettings
    quality_flags: QualityFlagSettings
    patients: list[Patient] = field(default_factory=list)


def _parse_hhmm(value: str) -> time:
    h, m = value.split(":")
    return time(int(h), int(m))


def _load_prod_creds(path: Path, environment: str) -> dict[str, str]:
    """Pull credentials for `environment` from the existing project's config.json.

    We intentionally read the file directly rather than importing AppConfig, to avoid
    coupling to the existing project's loader semantics (default-environment fallback,
    legacy migration, etc.). We only want the credentials block for the requested env.
    """
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    envs = data.get("environments", {})
    if environment not in envs:
        raise ValueError(
            f"environment '{environment}' not found in {path}. "
            f"Available: {sorted(envs.keys())}"
        )
    env = envs[environment]
    required = ("aws_access_key_id", "aws_secret_access_key", "aws_region", "account_id")
    missing = [k for k in required if not env.get(k)]
    if missing:
        raise ValueError(f"env '{environment}' missing required keys: {missing}")
    return env


def load_settings(settings_path: Path, patients_path: Path, project_root: Path) -> Settings:
    """Load and validate the combined settings + patient list.

    `project_root` is used to resolve relative paths in the YAML (cache_dir, existing
    downloader's config.json, etc.) — normally the sleep-coverage-monitor repo root.
    """
    with settings_path.open("r", encoding="utf-8") as f:
        s = yaml.safe_load(f)
    with patients_path.open("r", encoding="utf-8") as f:
        p = yaml.safe_load(f)

    existing_cfg_path = (project_root / s["aws"]["existing_config_path"]).resolve()
    creds = _load_prod_creds(existing_cfg_path, s["aws"]["environment"])

    aws = AwsSettings(
        existing_config_path=existing_cfg_path,
        environment=s["aws"]["environment"],
        flow=s["aws"]["flow"],
        aws_access_key_id=creds["aws_access_key_id"],
        aws_secret_access_key=creds["aws_secret_access_key"],
        aws_region=creds["aws_region"],
        account_id=str(creds["account_id"]),
    )

    paths = PathSettings(
        cache_dir=(project_root / s["paths"]["cache_dir"]).resolve(),
        runs_dir=(project_root / s["paths"]["runs_dir"]).resolve(),
    )

    probe = ProbeSettings(**s["probe"])
    session = SessionSettings(**s["session"])

    night_raw: dict[str, Any] = dict(s["night"])
    night = NightSettings(
        timezone=night_raw["timezone"],
        window_start_local=_parse_hhmm(night_raw["window_start_local"]),
        window_end_local=_parse_hhmm(night_raw["window_end_local"]),
        full_night_min_coverage_ratio=float(night_raw["full_night_min_coverage_ratio"]),
        full_night_max_largest_gap_min=int(night_raw["full_night_max_largest_gap_min"]),
        partial_night_min_coverage_ratio=float(night_raw["partial_night_min_coverage_ratio"]),
        day_recording_min_duration_min=int(night_raw["day_recording_min_duration_min"]),
    )

    qf = QualityFlagSettings(**s["quality_flags"])
    patients = [Patient(**entry) for entry in p["patients"]]

    return Settings(
        aws=aws, paths=paths, probe=probe, session=session,
        night=night, quality_flags=qf, patients=patients,
    )
