"""The model-comparison tables: ``model_comparison.csv``, ``l_table.csv``, ``curves/<run>.csv``."""

from __future__ import annotations
import math
from typing import TYPE_CHECKING
import numpy as np
import pandas as pd
from src.simulation_io.analysis.model_comparison._force_balance import stepwise_h

if TYPE_CHECKING:
    from pathlib import Path
    from src.simulation_io.analysis.model_comparison._analysis import ModelComparison
    from src.simulation_io.analysis.model_comparison._analysis import RunAnalysis

MODEL_COMPARISON_CSV = "model_comparison.csv"
L_TABLE_CSV = "l_table.csv"
CURVES_DIRNAME = "curves"

#: The columns of ``model_comparison.csv``, in order; appended diagnostics follow.
COLUMNS = [
    "run",
    "sweep",
    "Bo",
    "Oh",
    "R0",
    "alpha",
    "pinned",
    "i0",
    "it_LJ",
    "it_TJ",
    "X_LJ",
    "X_TJ",
    "l_pre",
    "l_LJ",
    "l_LJ_fit",
    "l_inf",
    "l_inf_post",
    "Lambda_shape",
    "Lambda_shape_err",
    "R2_l",
    "Lambda_shape_63",
    "no_plateau",
    "shape_def_mismatch",
    "Lambda",
    "Lambda_sim",
    "Lambda_sim_fit",
    "Lambda_meas_model",
    "Pi",
    "dr_over_R0",
    "Ca_inf_A",
    "Ca_inf_C",
    "Ca_inf_E",
    "beta_A",
    "beta_C",
    "beta_E",
    "l_A",
    "l_C",
    "l_E",
    "no_plateau_A",
    "no_plateau_E",
    "overshoot_pct",
    "overshoot",
    "os_pct_step",
    "os_pct_meas",
    "os_pct_meas_fixed_l",
    "rms_step",
    "rms_meas",
]
EXTRA_COLUMNS = [
    "kind",
    "duplicate_of",
    "tj_reached",
    "dX_CM",
    "Lambda_shape_post",
    "beta_meas_A",
    "beta_meas_C",
    "beta_meas_E",
    "Ca_peak",
    "Ca_plateau",
    "os_pct_meas_X",
    "rms_step_stage",
    "rms_meas_fixed_l",
    "rms_meas_X_vs_T",
    "os_pct_meas_closure",
    "rms_meas_closure",
    "Ca_A_step_pre",
    "Ca_C_step_pre",
    "Ca_E_step_pre",
    "Ca_A_step_stage",
    "Ca_C_step_stage",
    "Ca_E_step_stage",
    "l0_cap_dev_LU",
]
L_TABLE_COLUMNS = [
    "run",
    "sweep",
    "l_pre_over_R0",
    "l_LJ_over_R0",
    "l_inf_over_R0",
    "l_inf_post_over_R0",
    "Lambda_shape",
    "Lambda_shape_err",
    "R2_l",
]


def _row(a: RunAnalysis) -> dict[str, object]:
    r = a.record
    row: dict[str, object] = {
        "run": r.name,
        "sweep": ";".join(r.sweeps),
        "Bo": r.bo,
        "Oh": r.oh,
        "R0": r.r0,
        "alpha": r.alpha,
        "pinned": a.pinned,
        "kind": a.kind,
        "duplicate_of": a.duplicate_of or "",
    }
    for key in (*COLUMNS, *EXTRA_COLUMNS):
        row.setdefault(key, a.scalars.get(key, math.nan))
    return row


def summary_table(result: ModelComparison) -> pd.DataFrame:
    """One row per run: the plan's columns, then the appended diagnostics."""
    return pd.DataFrame([_row(a) for a in result.analyses], columns=[*COLUMNS, *EXTRA_COLUMNS])


def length_table(result: ModelComparison) -> pd.DataFrame:
    """Contact lengths per moving run (manuscript Table I)."""
    rows = []
    for a in result.analyses:
        if not a.moving:
            continue
        s = a.scalars
        rows.append(
            {
                "run": a.record.name,
                "sweep": ";".join(a.record.sweeps),
                "l_pre_over_R0": s["l_pre"],
                "l_LJ_over_R0": s["l_LJ"],
                "l_inf_over_R0": s.get("l_inf", math.nan),
                "l_inf_post_over_R0": s.get("l_inf_post", math.nan),
                "Lambda_shape": s.get("Lambda_shape", math.nan),
                "Lambda_shape_err": s.get("Lambda_shape_err", math.nan),
                "R2_l": s.get("R2_l", math.nan),
            }
        )
    return pd.DataFrame(rows, columns=L_TABLE_COLUMNS)


def curve_table(a: RunAnalysis) -> pd.DataFrame:
    """The simulation and both main-figure models on the frame grid."""
    f = a.record.frames
    x = f["X"].to_numpy()
    l_fit = np.full(x.size, np.nan)
    for fit, upper in ((a.crossing_fit, a.scalars.get("X_TJ", math.nan)), (a.post_fit, math.inf)):
        if fit is None:
            continue
        inside = (x >= fit.x0) & (x < float(upper))
        l_fit[inside] = fit.y_inf - (fit.y_inf - fit.y0) * np.exp(-(x[inside] - fit.x0) / fit.length)
    step, meas = a.curves["step"], a.curves["meas"]
    h_model = stepwise_h(step.X, a.h, float(a.scalars["X_LJ"]), float(a.scalars["X_TJ"]))
    return pd.DataFrame(
        {
            "T": f["T"],
            "X_sim": x,
            "Ca_sim": f["Ca"],
            "H_sim": f["H"],
            "l_sim": f["l"],
            "l_fit": l_fit,
            "X_step": step.X,
            "Ca_step": step.Ca,
            "H_step_model": np.where(np.isfinite(step.X), h_model, np.nan),
            "X_meas": meas.X,
            "Ca_meas": meas.Ca,
        }
    )


def header_lines(result: ModelComparison, command_options: dict[str, object]) -> list[str]:
    """The ``#`` header block of ``model_comparison.csv``."""
    h = result.reference.h
    lines = [
        f"lambda_star_global = {result.lambda_star:.6g} ({result.lambda_source})",
        f"lambda_star_ss = {result.lambda_star_ss:.6g}",
        f"Pi_c = {result.pi_c:.6g} ({result.pi_verdict})",
        f"H_pre = {h.pre:.6g}",
        f"H_step = {h.step:.6g}",
        f"H_post = {h.post:.6g}",
        f"OVERSHOOT_THRESHOLD = {result.options.overshoot_threshold} %",
        f"PIN_THRESHOLD = {result.options.pin_threshold}",
        "H of the measured-angle model: 3-frame moving median before interpolation",
        *(f"option {key} = {value}" for key, value in command_options.items()),
    ]
    return [f"# {line}\n" for line in lines]


def table_paths(result: ModelComparison, out_dir: Path) -> list[Path]:
    """Every table file :func:`write_tables` writes."""
    curves = out_dir / CURVES_DIRNAME
    return [
        out_dir / MODEL_COMPARISON_CSV,
        out_dir / L_TABLE_CSV,
        *(curves / f"{a.record.name}.csv" for a in result.analyses if a.moving),
    ]


def write_tables(result: ModelComparison, out_dir: Path, command_options: dict[str, object]) -> list[Path]:
    """Write the three tables; the caller has checked that none exists."""
    (out_dir / CURVES_DIRNAME).mkdir(parents=True, exist_ok=True)
    summary = out_dir / MODEL_COMPARISON_CSV
    with summary.open("w", encoding="utf-8") as fh:
        fh.writelines(header_lines(result, command_options))
        summary_table(result).to_csv(fh, index=False)
    length_table(result).to_csv(out_dir / L_TABLE_CSV, index=False)
    for a in result.analyses:
        if a.moving:
            curve_table(a).to_csv(out_dir / CURVES_DIRNAME / f"{a.record.name}.csv", index=False)
    return table_paths(result, out_dir)
