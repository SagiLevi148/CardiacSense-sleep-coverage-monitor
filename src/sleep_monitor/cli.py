"""CLI entry point for sleep-monitor.

Top-level commands: ``run`` (discover + derive + render), ``report`` (render
from cache without hitting AWS), ``config show``, ``cache info``, ``cache
clear --patient``. Every invocation that writes a report appends one row to
``run_log.parquet`` for audit.
"""
from __future__ import annotations

import sys
from datetime import date, datetime, timezone
from pathlib import Path

import click

from . import __version__
from .config import Settings, load_settings


def _default_project_root() -> Path:
    # Project root = two levels above this file (src/sleep_monitor/cli.py → repo/)
    return Path(__file__).resolve().parents[2]


def _load(ctx_root: Path) -> Settings:
    return load_settings(
        settings_path=ctx_root / "conf" / "settings.yaml",
        patients_path=ctx_root / "conf" / "patients.yaml",
        project_root=ctx_root,
    )


@click.group()
@click.version_option(__version__, prog_name="sleep-monitor")
@click.option(
    "--project-root",
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    default=None,
    help="Override the project root (defaults to the repo containing this CLI).",
)
@click.pass_context
def main(ctx: click.Context, project_root: Path | None) -> None:
    """Sleep-study coverage monitor."""
    ctx.ensure_object(dict)
    ctx.obj["root"] = project_root or _default_project_root()


@main.group()
def config() -> None:
    """Inspect configuration."""


@config.command("show")
@click.pass_context
def config_show(ctx: click.Context) -> None:
    """Validate config loads and print a redacted summary."""
    root: Path = ctx.obj["root"]
    try:
        settings = _load(root)
    except Exception as exc:  # surface any load/validation error cleanly
        click.echo(f"config load failed: {exc}", err=True)
        sys.exit(1)

    click.echo(f"project_root: {root}")
    click.echo(f"env:          {settings.aws.environment}")
    click.echo(f"region:       {settings.aws.aws_region}")
    click.echo(f"account_id:   {settings.aws.account_id}")
    click.echo(f"bucket:       {settings.aws.bucket}")
    click.echo(f"flow:         {settings.aws.flow}")
    click.echo(f"cache_dir:    {settings.paths.cache_dir}")
    click.echo(f"runs_dir:     {settings.paths.runs_dir}")
    click.echo(f"patients:     {len(settings.patients)} -> {[p.id for p in settings.patients]}")
    click.echo(f"night window: {settings.night.window_start_local}-{settings.night.window_end_local} {settings.night.timezone}")
    click.echo(f"session gap:  <= {settings.session.gap_threshold_min} min")


@main.command()
@click.option("--patients", "patients_opt", help="Comma-separated patient ids to restrict to.")
@click.option("--since", help="Earliest date (YYYY-MM-DD) to consider.")
@click.option("--force-reprobe", is_flag=True, help="Re-probe all files, ignoring cache.")
@click.option("--verbose", "-v", is_flag=True, help="Enable DEBUG logging.")
@click.pass_context
def run(
    ctx: click.Context,
    patients_opt: str | None,
    since: str | None,
    force_reprobe: bool,
    verbose: bool,
) -> None:
    """Discover new files, update cache, rebuild sessions/nights, render report."""
    import logging as _logging

    from .discovery import discover_and_cache
    from .metadata_store import MetadataStore

    _logging.basicConfig(
        level=_logging.DEBUG if verbose else _logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    root: Path = ctx.obj["root"]
    settings = _load(root)

    restrict: list[int] | None = None
    if patients_opt:
        restrict = [int(x) for x in patients_opt.split(",") if x.strip()]

    since_date: date | None = None
    if since:
        try:
            since_date = date.fromisoformat(since)
        except ValueError as exc:
            click.echo(f"invalid --since value: {exc}", err=True)
            sys.exit(2)

    started_at = datetime.now(timezone.utc)
    store = MetadataStore(settings.paths.cache_dir)
    report = discover_and_cache(
        settings, store,
        force_reprobe=force_reprobe, patients=restrict, since=since_date,
    )

    click.echo(
        f"discovery: {report.files_discovered} total | "
        f"{report.files_probed} probed | {report.files_cached} cached | "
        f"{report.probe_failures} failed"
    )
    for pid, pr in report.per_patient.items():
        click.echo(
            f"  patient {pid}: discovered={pr['discovered']:>5} "
            f"probed={pr['probed']:>5} cached={pr['cached']:>5} failed={pr['failed']:>3}"
        )

    n_sessions = store.rebuild_sessions(gap_threshold_s=settings.session.gap_threshold_s)
    click.echo(f"sessions: {n_sessions} built (gap threshold {settings.session.gap_threshold_min} min)")

    n_nights = store.rebuild_nights(settings.night)
    click.echo(f"nights:   {n_nights} classified ({settings.night.timezone})")

    from .report.dashboard import render_dashboard
    html_path = render_dashboard(settings, store)
    click.echo(f"report:   {html_path}")

    store.append_run_log({
        "run_id": html_path.parent.name,
        "started_at": started_at,
        "finished_at": datetime.now(timezone.utc),
        "patient_ids": ",".join(str(pid) for pid in (restrict or [p.id for p in settings.patients])),
        "files_discovered": report.files_discovered,
        "files_probed": report.files_probed,
        "files_cached": report.files_cached,
        "probe_failures": report.probe_failures,
        "report_path": str(html_path),
        "since": since_date.isoformat() if since_date else None,
        "force_reprobe": force_reprobe,
    })


@main.command("report")
@click.pass_context
def report_cmd(ctx: click.Context) -> None:
    """Rebuild derived tables + render dashboard from the existing cache (no AWS)."""
    from .report.dashboard import render_dashboard

    started_at = datetime.now(timezone.utc)
    root: Path = ctx.obj["root"]
    settings = _load(root)
    store = MetadataStore(settings.paths.cache_dir)
    store.rebuild_sessions(gap_threshold_s=settings.session.gap_threshold_s)
    store.rebuild_nights(settings.night)
    html_path = render_dashboard(settings, store)
    click.echo(f"report: {html_path}")

    store.append_run_log({
        "run_id": html_path.parent.name,
        "started_at": started_at,
        "finished_at": datetime.now(timezone.utc),
        "patient_ids": ",".join(str(p.id) for p in settings.patients),
        "files_discovered": 0,
        "files_probed": 0,
        "files_cached": 0,
        "probe_failures": 0,
        "report_path": str(html_path),
        "since": None,
        "force_reprobe": False,
    })


@main.group()
def cache() -> None:
    """Inspect or invalidate the local metadata cache."""


@cache.command("info")
@click.pass_context
def cache_info(ctx: click.Context) -> None:
    """Show row counts and patient summary from the local cache."""
    from .metadata_store import MetadataStore

    root: Path = ctx.obj["root"]
    settings = _load(root)
    store = MetadataStore(settings.paths.cache_dir)
    df = store.load_files()
    click.echo(f"cache_dir: {store.cache_dir}")
    click.echo(f"files.parquet exists: {store.files_path.exists()}")
    click.echo(f"total rows: {len(df)}")
    if not df.empty:
        click.echo(f"patients: {sorted(df['patient_id'].unique().tolist())}")
        click.echo(f"probe_success=True:  {int((df['probe_success'] == True).sum())}")
        click.echo(f"probe_success=False: {int((df['probe_success'] == False).sum())}")
        last = df["last_probed_at"].max()
        click.echo(f"last_probed_at: {last}")


@cache.command("clear")
@click.option("--patient", type=int, required=True, help="Patient id to invalidate.")
@click.pass_context
def cache_clear(ctx: click.Context, patient: int) -> None:
    """Remove cached rows for one patient. Derived tables rebuild on next run."""
    from .metadata_store import MetadataStore

    root: Path = ctx.obj["root"]
    settings = _load(root)
    store = MetadataStore(settings.paths.cache_dir)
    removed = store.clear_patient(patient)
    click.echo(f"removed {removed} cached rows for patient {patient}")


if __name__ == "__main__":
    main()
