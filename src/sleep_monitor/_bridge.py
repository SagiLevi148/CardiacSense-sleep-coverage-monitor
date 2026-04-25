"""Adapter: construct the existing downloader tool's ``AppConfig`` from our ``Settings``.

Kept separate from ``config.py`` so that a stubbed/mock ``Settings`` in tests doesn't
pull in ``config.AppConfig`` and its defaults. The bridge is the only module in this
project that imports from the existing tool at the config-level.
"""
from __future__ import annotations

from config import AppConfig, EnvCredentials, GeneralConfig, _default_flows  # type: ignore[import-not-found]

from .config import Settings


def build_app_config(settings: Settings) -> AppConfig:
    """Construct an ``AppConfig`` whose active environment holds our loaded creds.

    Only the ``environment`` we are actually using is populated; other environments
    are left as default empty credentials so any accidental switch fails loudly
    rather than silently using stale values.
    """
    env = settings.aws.environment
    envs: dict[str, EnvCredentials] = {
        env: EnvCredentials(
            aws_access_key_id=settings.aws.aws_access_key_id,
            aws_secret_access_key=settings.aws.aws_secret_access_key,
            aws_region=settings.aws.aws_region,
            account_id=settings.aws.account_id,
        ),
    }
    return AppConfig(
        environment=env,
        environments=envs,
        flows=_default_flows(),
        general=GeneralConfig(probe_bytes=settings.probe.probe_bytes),
    )
