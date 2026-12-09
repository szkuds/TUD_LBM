r"""Model against simulation: the reduced force balance on the chemical-step sweeps.

Builds figure ``fig:model_vs_sim`` and its tables from runs that already exist.
Nothing is written into a run directory; every output goes into *out_dir*, and an
existing output file is never overwritten.

Usage::

    from src.simulation_io.analysis.model_comparison import ModelOptions, run_model_comparison

    result = run_model_comparison(
        {"var_inc": inc_dirs, "var_tau": tau_dirs, "var_r": r_dirs},
        reference=ref_dir,
        out_dir=out_dir,
        options=ModelOptions(),
        data_root=Path("/Volumes/.../TUD_LBM_data"),
        regime_csv=regime_map_csv,
    )
    print("\n".join(result.comparison.report))
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import TYPE_CHECKING
from src.simulation_io.analysis.model_comparison._analysis import ModelComparison
from src.simulation_io.analysis.model_comparison._analysis import ModelOptions
from src.simulation_io.analysis.model_comparison._analysis import compare_models
from src.simulation_io.analysis.model_comparison._report import build_report
from src.simulation_io.analysis.model_comparison._runs import load_run
from src.simulation_io.analysis.model_comparison._runs import load_sweeps
from src.simulation_io.analysis.model_comparison._runs import reroot
from src.simulation_io.analysis.model_comparison._tables import summary_table
from src.simulation_io.analysis.model_comparison._tables import table_paths
from src.simulation_io.analysis.model_comparison._tables import write_tables

if TYPE_CHECKING:
    from pathlib import Path


@dataclass(frozen=True)
class ModelComparisonResult:
    """The comparison and the files written."""

    comparison: ModelComparison
    written: list[Path]


def run_model_comparison(
    sweep_runs: dict[str, list[Path]],
    *,
    reference: Path,
    out_dir: Path,
    options: ModelOptions,
    data_root: Path | None = None,
    lambda_star: float | None = None,
    regime_csv: Path | None = None,
    draft_notes: bool = True,
    command_options: dict[str, object] | None = None,
) -> ModelComparisonResult:
    """Analyse the sweeps, then write the tables, the figure and the diagnostics into *out_dir*.

    Raises:
        FileExistsError: An output file already exists; nothing has been written.
    """
    from src.simulation_io.plotting.model_comparison_figure import diagnostic_paths
    from src.simulation_io.plotting.model_comparison_figure import figure_paths
    from src.simulation_io.plotting.model_comparison_figure import render_diagnostics
    from src.simulation_io.plotting.model_comparison_figure import render_model_vs_simulation

    records = load_sweeps(sweep_runs, data_root)
    ref_path = reroot(reference, data_root)
    ref_record = next((r for r in records if r.path.resolve() == ref_path.resolve()), None)
    if ref_record is None:
        ref_record = load_run(ref_path, (), data_root)
    comparison = compare_models(records, ref_record, options, lambda_star=lambda_star, regime_csv=regime_csv)
    comparison.report = build_report(comparison)

    targets = [
        *table_paths(comparison, out_dir),
        *figure_paths(out_dir, draft_notes=draft_notes),
        *diagnostic_paths(comparison, out_dir),
    ]
    if existing := [p for p in targets if p.exists()]:
        msg = "Refusing to overwrite: " + ", ".join(str(p) for p in existing)
        raise FileExistsError(msg)
    out_dir.mkdir(parents=True, exist_ok=True)
    written = write_tables(comparison, out_dir, command_options or {})
    written += render_model_vs_simulation(comparison, out_dir, draft_notes=draft_notes)
    written += render_diagnostics(comparison, out_dir)
    return ModelComparisonResult(comparison, written)


__all__ = ["ModelComparison", "ModelComparisonResult", "ModelOptions", "run_model_comparison", "summary_table"]
