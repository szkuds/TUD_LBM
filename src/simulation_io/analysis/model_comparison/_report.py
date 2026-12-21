"""The checks and open decisions of the model comparison, as printable lines."""

from __future__ import annotations
import math
import numpy as np
from src.simulation_io.analysis.model_comparison._analysis import STAGES
from src.simulation_io.analysis.model_comparison._analysis import ModelComparison
from src.simulation_io.analysis.model_comparison._analysis import RunAnalysis

#: Fewest points a log-correlation is computed from.
MIN_CORRELATION_POINTS = 3


def _v(a: RunAnalysis, key: str) -> float:
    return float(a.scalars.get(key, math.nan))


def _log_correlation(x: np.ndarray, y: np.ndarray) -> float:
    ok = np.isfinite(x) & np.isfinite(y) & (x > 0) & (y > 0)
    return float(np.corrcoef(np.log(x[ok]), np.log(y[ok]))[0, 1]) if ok.sum() > MIN_CORRELATION_POINTS else math.nan


def _ratio_summary(values: np.ndarray) -> str:
    ok = values[np.isfinite(values)]
    if not ok.size:
        return "none"
    return f"median {np.median(ok):.3f}, range {ok.min():.3f}-{ok.max():.3f}, CV {ok.std() / ok.mean():.1%}"


def _lambda_lines(plotted: list[RunAnalysis]) -> list[str]:
    lam = np.array([_v(a, "Lambda") for a in plotted])
    shape = np.array([_v(a, "Lambda_shape") for a in plotted])
    lines = [f"Lambda_shape: {np.nanmin(shape):.3f}-{np.nanmax(shape):.3f}"]
    for key in ("Lambda_sim", "Lambda_sim_fit", "Lambda_meas_model"):
        obs = np.array([_v(a, key) for a in plotted])
        correlation = _log_correlation(lam, obs)
        lines.append(f"{key} / Lambda: {_ratio_summary(obs / lam)}; log-correlation with Lambda {correlation:+.3f}")
    return lines


def _plateau_lines(plotted: list[RunAnalysis], lam: float) -> list[str]:
    lines = []
    for k in STAGES:
        sim = np.array([_v(a, f"Ca_inf_{k}") for a in plotted])
        for variant in ("step_pre", "step_stage"):
            model = np.array([_v(a, f"Ca_{k}_{variant}") for a in plotted])
            lines.append(f"  window {k}, stepwise {variant:10s}: model/sim plateau {_ratio_summary(model / sim)}")
    analytic = np.array(
        [(a.record.bo - a.h.pre) / (lam * _v(a, "l_pre")) / _v(a, "Ca_inf_A") for a in plotted],
    )
    lines.append(f"  window A, analytic Ca_inf^pre / sim: {_ratio_summary(analytic)}")
    return lines


def build_report(result: ModelComparison) -> list[str]:
    """Every check of the plan's Step 6 and the material for its open decisions."""
    analyses, ref = result.analyses, result.reference
    plotted = [a for a in analyses if a.plotted]
    h = ref.h
    lines = [
        f"Runs: {len(analyses)} ({len(plotted)} plotted on panels d-f)",
        f"H_pre, H_step, H_post = {h.pre:.3f}, {h.step:.3f}, {h.post:.3f}",
        f"lambda*_global = {result.lambda_star:.4f} ({result.lambda_source})",
        f"lambda*_ss = {result.lambda_star_ss:.4f}  (ratio {result.lambda_star_ss / result.lambda_star:.3f})",
        f"Pi_c: {result.pi_verdict}",
        (
            f"Reference {ref.record.name}: X_LJ = {_v(ref, 'X_LJ'):.3f}, X_TJ = {_v(ref, 'X_TJ'):.3f}, "
            f"Bo = {ref.record.bo:.2f}, Oh = {ref.record.oh:.2f}, R0 = {ref.record.r0:.2f}"
        ),
    ]
    dev = np.array([_v(a, "l0_cap_dev_LU") for a in analyses])
    lines.append(
        f"First-frame l against a circular cap of area R0^2: deviation {dev.min():+.2f} to {dev.max():+.2f} LU"
    )
    pinned = sorted(a.record.name for a in analyses if a.pinned)
    lines.append(f"Pinned: {', '.join(pinned) or 'none'}")
    if result.regime is not None and "pinned" in result.regime:
        names = {a.record.name for a in analyses}
        regime_pinned = sorted(
            str(n) for n, p in zip(result.regime["run"], result.regime["pinned"], strict=True) if bool(p) and n in names
        )
        same = "same" if regime_pinned == pinned else f"DIFFERENT: {', '.join(regime_pinned)}"
        lines.append(f"  regime_map.csv pinned set: {same}")
    for flag in ("no_plateau", "no_plateau_A", "no_plateau_E", "shape_def_mismatch"):
        flagged = [a.record.name for a in analyses if a.moving and a.scalars.get(flag)]
        lines.append(f"{flag}: {', '.join(flagged) or 'none'}")
    duplicates = [f"{a.record.name} = {a.duplicate_of}" for a in analyses if a.duplicate_of]
    lines.append(f"Duplicates (plotted once): {', '.join(duplicates) or 'none'}")
    lines.append("Relative RMS residual of Ca, median per sweep (stepwise / measured-angle):")
    for kind in sorted({a.kind for a in plotted}):
        members = [a for a in plotted if a.kind == kind]
        step = np.nanmedian([_v(a, "rms_step") for a in members])
        meas = np.nanmedian([_v(a, "rms_meas") for a in members])
        lines.append(f"  {kind:3s} n={len(members)}: {step:.3f} / {meas:.3f}")
    lines.append(
        "Overshoot % by Oh, Oh sweep (sim / measured-angle / closure lambda* l(t) / closure, fixed l / stepwise):"
    )
    oh_sweep = sorted((a for a in analyses if a.kind == "Oh" and a.moving), key=lambda a: a.record.oh)
    lines.extend(
        f"  Oh {a.record.oh:.2f}: {_v(a, 'overshoot_pct'):5.2f} / {_v(a, 'os_pct_meas'):5.2f} / "
        f"{_v(a, 'os_pct_meas_closure'):5.2f} / "
        f"{_v(a, 'os_pct_meas_fixed_l'):5.2f} / {_v(a, 'os_pct_step'):5.2f}"
        for a in oh_sweep
    )
    lines += _lambda_lines(plotted)
    lines.append("Steady plateaus, stepwise model against simulation:")
    lines += _plateau_lines(plotted, result.lambda_star)
    x_vs_t = np.array([_v(a, "rms_meas_X_vs_T") for a in plotted])
    lines.append(f"Measured-angle model, inputs in X against T: relative RMS difference {_ratio_summary(x_vs_t)}")
    return lines
