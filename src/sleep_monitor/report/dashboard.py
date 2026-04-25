"""Render the single-file HTML dashboard + summary.json for a run.

Composition: metrics & quality flags are computed from the cache, Plotly
figures are rendered per patient, and Jinja2 stitches everything into one
self-contained HTML file. The Plotly runtime is inlined once at the top of
the document so the file opens offline.
"""
from __future__ import annotations

import json
import logging
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
from plotly.offline import get_plotlyjs
from jinja2 import Environment, FileSystemLoader, select_autoescape

from ..config import Settings
from ..metadata_store import MetadataStore
from ..metrics import CohortMetrics, compute_cohort_metrics
from ..quality_flags import QualityFlag, detect_all
from . import charts

logger = logging.getLogger(__name__)

_TEMPLATE_DIR = Path(__file__).parent / "templates"


def _settings_snapshot(settings: Settings) -> dict[str, Any]:
    ns = settings.night
    return {
        "session_gap_min": settings.session.gap_threshold_min,
        "night_window": f"{ns.window_start_local.strftime('%H:%M')}–{ns.window_end_local.strftime('%H:%M')}",
        "timezone": ns.timezone,
        "full_ratio": ns.full_night_min_coverage_ratio,
        "full_max_gap_min": ns.full_night_max_largest_gap_min,
    }


def _per_patient_charts(
    patient_ids: list[int],
    sessions_df: pd.DataFrame,
    nights_df: pd.DataFrame,
) -> dict[int, dict[str, str]]:
    """Render per-patient Plotly HTML once, indexed by patient id."""
    out: dict[int, dict[str, str]] = {}
    for pid in patient_ids:
        p_sessions = sessions_df[sessions_df["patient_id"] == pid] if not sessions_df.empty else sessions_df
        p_nights = nights_df[nights_df["patient_id"] == pid] if not nights_df.empty else nights_df
        out[pid] = {
            "nightly": charts.patient_night_bars(p_nights),
            "gantt": charts.patient_session_gantt(p_sessions),
            "histogram": charts.patient_coverage_histogram(p_nights),
        }
    return out


def _group_flags_by_patient(flags: list[QualityFlag]) -> dict[int | None, list[dict]]:
    grouped: dict[int | None, list[dict]] = {}
    for f in flags:
        grouped.setdefault(f.patient_id, []).append(asdict(f))
    return grouped


def render_dashboard(
    settings: Settings,
    store: MetadataStore,
    output_dir: Path | None = None,
    *,
    run_id: str | None = None,
) -> Path:
    """Build metrics + flags from the cache and write report.html + summary.json.

    Returns the path to the HTML file.
    """
    files_df = store.load_files()
    sessions_df = store.load_sessions()
    nights_df = store.load_nights()

    cohort: CohortMetrics = compute_cohort_metrics(
        settings.patients, files_df, sessions_df, nights_df,
    )
    flags = detect_all(
        files_df, settings.quality_flags,
        patient_ids=[p.id for p in settings.patients],
    )
    flags_by_patient = _group_flags_by_patient(flags)

    # Figure HTML snippets.
    cohort_heatmap_html = charts.cohort_calendar_heatmap(nights_df)
    patient_charts = _per_patient_charts(
        [p.id for p in settings.patients], sessions_df, nights_df,
    )

    env = Environment(
        loader=FileSystemLoader(_TEMPLATE_DIR),
        autoescape=select_autoescape(["html"]),
    )
    template = env.get_template("base.html.j2")
    html = template.render(
        cohort=cohort,
        flag_count=len(flags),
        flags_by_patient=flags_by_patient,
        cohort_heatmap_html=cohort_heatmap_html,
        patient_charts=patient_charts,
        settings_snapshot=_settings_snapshot(settings),
        plotlyjs=get_plotlyjs(),
    )

    run_id = run_id or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = (output_dir or settings.paths.runs_dir) / run_id
    out.mkdir(parents=True, exist_ok=True)

    html_path = out / "report.html"
    html_path.write_text(html, encoding="utf-8")

    summary = {
        "cohort": cohort.to_dict(),
        "flag_count": len(flags),
        "flags": [asdict(f) for f in flags],
        "settings": _settings_snapshot(settings),
    }
    (out / "summary.json").write_text(
        json.dumps(summary, indent=2, default=str), encoding="utf-8",
    )

    logger.info("dashboard written to %s", html_path)
    return html_path
