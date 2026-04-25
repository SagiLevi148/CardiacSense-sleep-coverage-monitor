"""Phase 5 smoke test: render the dashboard end-to-end on synthetic data."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

from sleep_monitor.config import load_settings
from sleep_monitor.discovery import discover_and_cache
from sleep_monitor.metadata_store import MetadataStore
from sleep_monitor.report.dashboard import render_dashboard


def _load(root: Path):
    return load_settings(
        settings_path=root / "conf" / "settings.yaml",
        patients_path=root / "conf" / "patients.yaml",
        project_root=root,
    )


def test_render_dashboard_produces_html_and_summary(
    project_with_configs: Path, s3_mock, upload_csv, tmp_path: Path,
) -> None:
    t0 = datetime(2026, 4, 20, 22, 0, tzinfo=timezone.utc)
    upload_csv(3489, t0, duration_s=1800)
    upload_csv(3489, t0 + timedelta(hours=1), duration_s=1800)
    upload_csv(3525, t0 + timedelta(hours=2), duration_s=1500)

    settings = _load(project_with_configs)
    with patch("sleep_monitor.discovery.create_s3_client", return_value=s3_mock):
        store = MetadataStore(settings.paths.cache_dir)
        discover_and_cache(settings, store)

    store.rebuild_sessions(gap_threshold_s=settings.session.gap_threshold_s)
    store.rebuild_nights(settings.night)

    out_dir = tmp_path / "runs"
    html_path = render_dashboard(settings, store, output_dir=out_dir, run_id="test-run")
    assert html_path.exists()
    html = html_path.read_text(encoding="utf-8")
    assert "Sleep Coverage Monitor" in html
    # Patient IDs from the cohort must appear as section anchors.
    assert 'id="patient-3489"' in html
    assert 'id="patient-3525"' in html
    # Plotly JS is inlined for offline viewing.
    assert "plotly" in html.lower()
    # Summary.json written alongside.
    summary_path = html_path.parent / "summary.json"
    assert summary_path.exists()
