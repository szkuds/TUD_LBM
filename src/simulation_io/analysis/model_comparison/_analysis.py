"""Per-run analysis and the cross-run quantities of the model comparison."""

from __future__ import annotations
import math
from dataclasses import dataclass
from dataclasses import field
from typing import TYPE_CHECKING
from typing import NamedTuple
import numpy as np
import pandas as pd
from src.config.analysis_options import InputVariable
from src.config.analysis_options import MeasuredFriction
from src.config.analysis_options import StepwiseBeta
from src.simulation_io.analysis.model_comparison._derived import cap_base_length
from src.simulation_io.analysis.model_comparison._derived import mean3
from src.simulation_io.analysis.model_comparison._derived import median3
from src.simulation_io.analysis.model_comparison._derived import origin_slope
from src.simulation_io.analysis.model_comparison._derived import pi_threshold
from src.simulation_io.analysis.model_comparison._derived import predicted_lambda
from src.simulation_io.analysis.model_comparison._derived import rise_distance
from src.simulation_io.analysis.model_comparison._force_balance import Balance
from src.simulation_io.analysis.model_comparison._force_balance import CalibrationSeries
from src.simulation_io.analysis.model_comparison._force_balance import StageH
from src.simulation_io.analysis.model_comparison._force_balance import Trajectory
from src.simulation_io.analysis.model_comparison._force_balance import calibrate_lambda_star
from src.simulation_io.analysis.model_comparison._force_balance import measured_trajectory
from src.simulation_io.analysis.model_comparison._force_balance import quasi_steady_beta
from src.simulation_io.analysis.model_comparison._force_balance import relative_rms
from src.simulation_io.analysis.model_comparison._force_balance import smoothed_h
from src.simulation_io.analysis.model_comparison._force_balance import stage_values
from src.simulation_io.analysis.model_comparison._force_balance import stepwise_trajectory
from src.simulation_io.analysis.model_comparison._length_fit import ExpFit
from src.simulation_io.analysis.model_comparison._length_fit import fit_exponential
from src.simulation_io.analysis.model_comparison._windows import MIN_WINDOW_FRAMES
from src.simulation_io.analysis.model_comparison._windows import CrossingWindow
from src.simulation_io.analysis.model_comparison._windows import crossing_window
from src.simulation_io.analysis.model_comparison._windows import depin_index
from src.simulation_io.analysis.model_comparison._windows import drifts
from src.simulation_io.analysis.model_comparison._windows import first_crossing
from src.simulation_io.analysis.model_comparison._windows import overshoot
from src.simulation_io.analysis.model_comparison._windows import plateau_slice
from src.simulation_io.analysis.model_comparison._windows import steady_windows

if TYPE_CHECKING:
    from pathlib import Path
    from src.simulation_io.analysis.model_comparison._runs import RunRecord

#: ``|X_end - X_start|`` below which a run is pinned (the regime map's threshold).
PIN_THRESHOLD = 0.2
#: Percent of ``Ca_peak`` above ``Ca_plateau`` that counts as an overshoot.
OVERSHOOT_THRESHOLD = 1.0
#: ``Lambda_shape`` beyond this fraction of the crossing, or ``R^2`` below the next, is no plateau.
NO_PLATEAU_SPAN = 0.5
NO_PLATEAU_R2 = 0.95
#: ``Lambda_shape`` and ``Lambda_shape_63`` differing by more than this is a definition mismatch.
SHAPE_MISMATCH = 0.20
SHAPE_LEVEL = 0.63
#: A sweep whose ``R0`` (else ``Oh``) varies by more than this is an ``R0`` (else ``Oh``) sweep.
SWEEP_SPREAD = 0.02
#: The sweep a run is plotted under when it is in several.
KIND_PRIORITY = ("Oh", "Bo", "R0")
STAGES = ("A", "C", "E")


@dataclass(frozen=True)
class ModelOptions:
    """The choices of the main figure; every alternative is computed regardless."""

    stepwise_beta: StepwiseBeta = StepwiseBeta.PRE
    input_var: InputVariable = InputVariable.T
    meas_beta: MeasuredFriction = MeasuredFriction.QUASI_STEADY
    pin_threshold: float = PIN_THRESHOLD
    overshoot_threshold: float = OVERSHOOT_THRESHOLD


@dataclass
class RunAnalysis:
    """Everything the tables and the figure read of one run."""

    record: RunRecord
    h: StageH
    pinned: bool
    i0: int | None = None
    window: CrossingWindow | None = None
    windows: dict[str, slice | None] = field(default_factory=dict)
    crossing_fit: ExpFit | None = None
    post_fit: ExpFit | None = None
    #: Model curves over all frames (NaN before ``i0``): ``step_pre``, ``step_stage``,
    #: ``meas_qs`` (quasi-steady beta), ``meas_T``, ``meas_X``, ``meas_fixed`` (the closure
    #: lambda* l), and the main-figure ``step`` and ``meas``.
    curves: dict[str, Trajectory] = field(default_factory=dict)
    scalars: dict[str, float | bool | str] = field(default_factory=dict)
    duplicate_of: str | None = None
    kind: str = ""

    @property
    def moving(self) -> bool:
        """Not pinned, and the crossing has length scales."""
        return not self.pinned and math.isfinite(float(self.scalars.get("Pi", math.nan)))

    @property
    def plotted(self) -> bool:
        """On panels (d)-(f): moving and not a duplicate of an earlier run."""
        return self.moving and self.duplicate_of is None


@dataclass
class ModelComparison:
    """The analysed runs and the quantities across them."""

    analyses: list[RunAnalysis]
    reference: RunAnalysis
    lambda_star: float
    lambda_source: str
    lambda_star_ss: float
    pi_c: float
    pi_verdict: str
    options: ModelOptions
    regime: pd.DataFrame | None = None
    report: list[str] = field(default_factory=list)


def _pad(traj: Trajectory, i0: int, n: int) -> Trajectory:
    """*traj* (from frame *i0*) on all *n* frames, NaN before *i0*."""
    t, x, ca = (np.full(n, np.nan) for _ in range(3))
    t[i0:], x[i0:], ca[i0:] = traj.T, traj.X, traj.Ca
    return Trajectory(t, x, ca)


def _finite_or(value: float, fallback: float) -> float:
    return value if math.isfinite(value) else fallback


def _median(values: np.ndarray, sl: slice | None) -> float:
    return float(np.median(values[sl])) if sl is not None else math.nan


def _window_median(values: np.ndarray, sl: slice | None) -> float:
    if sl is None:
        return math.nan
    part = values[sl]
    part = part[np.isfinite(part)]
    return float(np.median(part)) if part.size else math.nan


def _lambda_shape_63(x: np.ndarray, length: np.ndarray, window: CrossingWindow) -> float:
    """The regime map's 63% crossing of ``l`` towards its plateau median (a check on the fit)."""
    lj, tj = window.i_lj, window.i_tj
    rise = float(np.median(length[plateau_slice(lj, tj)])) - float(length[lj])
    if rise <= 0.0:
        return math.nan
    seg = slice(lj, tj + 1)
    return first_crossing(x[seg], length[seg] - length[lj], SHAPE_LEVEL * rise) - float(x[lj])


def _model_overshoot(ca: np.ndarray, window: CrossingWindow) -> tuple[float, float, int]:
    seg = ca[window.i_lj : window.i_tj + 1]
    if seg.size < MIN_WINDOW_FRAMES or not np.all(np.isfinite(seg)):
        return math.nan, math.nan, -1
    result = overshoot(ca, window.i_lj, window.i_tj)
    return result.pct, result.peak, result.i_peak


def calibration_series(record: RunRecord) -> CalibrationSeries:
    """The run from its depinning frame on, for :func:`calibrate_lambda_star`."""
    f = record.frames
    i0 = depin_index(f["lead"].to_numpy(), f["trail"].to_numpy())
    return CalibrationSeries(
        record.bo,
        record.oh,
        f["T"].to_numpy()[i0:],
        f["H"].to_numpy()[i0:],
        f["l"].to_numpy()[i0:],
        f["Ca"].to_numpy()[i0:],
    )


def is_pinned(record: RunRecord, threshold: float) -> bool:
    """``|X_end - X_start| < threshold``."""
    x = record.frames["X"].to_numpy()
    return abs(float(x[-1] - x[0])) < threshold


def _fit_lengths(result: RunAnalysis, x: np.ndarray, length: np.ndarray, window: CrossingWindow) -> float:
    """Step 1: exponential fits of the contact length; returns ``Lambda_shape`` (NaN without a fit)."""
    s = result.scalars
    x_lj, x_tj = float(x[window.i_lj]), float(x[window.i_tj])
    fit = fit_exponential(x, length, x_lj, x_tj)
    post = fit_exponential(x, length, x_tj) if window.tj_reached else None
    result.crossing_fit, result.post_fit = fit, post
    s["Lambda_shape_63"] = _lambda_shape_63(x, length, window)
    s["l_inf_post"] = post.y_inf if post is not None else math.nan
    s["Lambda_shape_post"] = post.length if post is not None else math.nan
    if fit is None:
        s["no_plateau"] = True
        s["shape_def_mismatch"] = False
        return math.nan
    s |= {
        "l_LJ_fit": fit.y0,
        "l_inf": fit.y_inf,
        "Lambda_shape": fit.length,
        "Lambda_shape_err": fit.length_err,
        "R2_l": fit.r2,
        "dr_over_R0": 0.5 * (fit.y_inf - fit.y0),
        "no_plateau": fit.length > NO_PLATEAU_SPAN * (x_tj - x_lj) or fit.r2 < NO_PLATEAU_R2,
        "shape_def_mismatch": bool(abs(fit.length / float(s["Lambda_shape_63"]) - 1.0) > SHAPE_MISMATCH),
    }
    return fit.length


class _Start(NamedTuple):
    """Where both models start, and what they are integrated over."""

    i0: int
    ca0: float
    x0: float
    l_pre: float
    lengths_stage: tuple[float, float, float]
    x_lj: float
    x_tj: float


def _models(record: RunRecord, lam: float, options: ModelOptions, start: _Start) -> dict[str, Trajectory]:
    """Step 2: both models, every variant, on all frames (NaN before ``i0``)."""
    f = record.frames
    t, x, length = (f[k].to_numpy() for k in ("T", "X", "l"))
    n, i0 = t.size, start.i0
    h = stage_values(record.angles)
    balance = Balance(record.bo, record.oh, lam)
    t_eval = t[i0:]
    h_smooth = smoothed_h(f["H"].to_numpy())
    curves: dict[str, Trajectory] = {}
    for key, lengths in (("step_pre", (start.l_pre, start.l_pre, start.l_pre)), ("step_stage", start.lengths_stage)):
        traj, _ = stepwise_trajectory(
            balance, h, lengths, x_lj=start.x_lj, x_tj=start.x_tj, ca0=start.ca0, x0=start.x0, t_eval=t_eval
        )
        curves[key] = _pad(traj, i0, n)
    beta_qs = quasi_steady_beta(record.bo, f["H"].to_numpy(), f["Ca"].to_numpy())
    for key, var, beta in (
        ("meas_qs", options.input_var, beta_qs),
        ("meas_T", InputVariable.T, lam * length),
        ("meas_X", InputVariable.X, lam * length),
        ("meas_fixed", options.input_var, np.full(n, lam * start.l_pre)),
    ):
        traj = measured_trajectory(
            balance, t, x, h_smooth, beta, ca0=start.ca0, x0=start.x0, t_eval=t_eval, input_var=var
        )
        curves[key] = _pad(traj, i0, n)
    curves["step"] = curves["step_pre" if options.stepwise_beta == StepwiseBeta.PRE else "step_stage"]
    closure_key = "meas_T" if options.input_var == InputVariable.T else "meas_X"
    curves["meas"] = curves[
        {MeasuredFriction.QUASI_STEADY: "meas_qs", MeasuredFriction.FIXED: "meas_fixed"}.get(
            options.meas_beta, closure_key
        )
    ]
    return curves


def _model_scalars(result: RunAnalysis, window: CrossingWindow) -> None:
    """Overshoot and residual of each model, and the 63% distance on the measured-angle curve."""
    s, curves = result.scalars, result.curves
    ca = result.record.frames["Ca"].to_numpy()
    os_values = {key: _model_overshoot(c.Ca, window) for key, c in curves.items()}
    s |= {
        "os_pct_step": os_values["step"][0],
        "os_pct_meas": os_values["meas"][0],
        "os_pct_meas_fixed_l": os_values["meas_fixed"][0],
        "os_pct_meas_X": os_values["meas_X"][0],
        "os_pct_meas_closure": os_values["meas_T"][0],
        "rms_meas_closure": relative_rms(curves["meas_T"].Ca, ca),
        "rms_step": relative_rms(curves["step"].Ca, ca),
        "rms_meas": relative_rms(curves["meas"].Ca, ca),
        "rms_step_stage": relative_rms(curves["step_stage"].Ca, ca),
        "rms_meas_fixed_l": relative_rms(curves["meas_fixed"].Ca, ca),
        "rms_meas_X_vs_T": relative_rms(curves["meas_X"].Ca, curves["meas_T"].Ca),
    }
    meas = curves["meas"]
    _, peak, i_peak = os_values["meas"]
    lj = window.i_lj
    s["Lambda_meas_model"] = (
        rise_distance(meas.X, meas.Ca, lj, i_peak, mean3(meas.Ca, lj), peak) if i_peak >= 0 else math.nan
    )


def _steady_states(result: RunAnalysis, l_stage: dict[str, float]) -> None:
    """Step 3a: ``Ca_inf``, ``l`` and ``beta_f`` in windows A, C and E, and both stepwise plateaus there."""
    s, windows, record = result.scalars, result.windows, result.record
    ca, h_meas = record.frames["Ca"].to_numpy(), record.frames["H"].to_numpy()
    for k, hk in zip(STAGES, result.h, strict=True):
        sl = windows[k]
        ca_inf = _median(ca, sl)
        valid = ca_inf > 0.0
        s[f"Ca_inf_{k}"] = ca_inf
        s[f"l_{k}"] = l_stage[k]
        s[f"beta_{k}"] = (record.bo - hk) / ca_inf if valid else math.nan
        s[f"beta_meas_{k}"] = (record.bo - _median(h_meas, sl)) / ca_inf if valid else math.nan
        s[f"Ca_{k}_step_pre"] = _window_median(result.curves["step_pre"].Ca, sl)
        s[f"Ca_{k}_step_stage"] = _window_median(result.curves["step_stage"].Ca, sl)
    s["no_plateau_A"] = windows["A"] is None or drifts(ca[windows["A"]])
    s["no_plateau_E"] = windows["E"] is None or drifts(ca[windows["E"]])


def analyse_run(record: RunRecord, lam: float, options: ModelOptions) -> RunAnalysis:
    """Windows, fits, both models and the derived quantities of one run."""
    f = record.frames
    x, ca, length = (f[k].to_numpy() for k in ("X", "Ca", "l"))
    theta0 = 0.5 * float(f["theta_lead"].iloc[0] + f["theta_trail"].iloc[0])
    s: dict[str, float | bool | str] = {
        "dX_CM": abs(float(x[-1] - x[0])),
        "l0_cap_dev_LU": (float(length[0]) - cap_base_length(1.0, theta0)) * record.r0,
    }
    h = stage_values(record.angles)
    result = RunAnalysis(record=record, h=h, pinned=is_pinned(record, options.pin_threshold), scalars=s)
    if result.pinned:
        return result
    i0 = depin_index(f["lead"].to_numpy(), f["trail"].to_numpy())
    window = crossing_window(
        f["lead"].to_numpy(),
        f["trail"].to_numpy(),
        step_x=record.step_x,
        edge_width=record.edge_width,
        travel=record.travel,
    )
    result.i0, result.window = i0, window
    s["i0"] = i0
    if window is None or window.i_tj - window.i_lj < MIN_WINDOW_FRAMES:
        return result
    lj, tj = window.i_lj, window.i_tj
    result.windows = steady_windows(x.size, i0, window)
    l_stage = {k: _median(length, result.windows[k]) for k in STAGES}
    l_pre = _finite_or(l_stage["A"], float(length[i0]))
    s |= {
        "it_LJ": int(f["t"].iloc[lj]),
        "it_TJ": int(f["t"].iloc[tj]),
        "tj_reached": window.tj_reached,
        "X_LJ": float(x[lj]),
        "X_TJ": float(x[tj]),
        "l_pre": l_pre,
        "l_LJ": median3(length, lj),
    }
    shape = _fit_lengths(result, x, length, window)
    os_sim = overshoot(ca, lj, tj)
    s |= {
        "Ca_peak": os_sim.peak,
        "Ca_plateau": os_sim.plateau,
        "overshoot_pct": os_sim.pct,
        "overshoot": os_sim.pct > options.overshoot_threshold,
    }
    stage_lengths = (_finite_or(l_stage["A"], l_pre), _finite_or(l_stage["C"], l_pre), _finite_or(l_stage["E"], l_pre))
    start = _Start(i0, mean3(ca, i0), float(x[i0]), l_pre, stage_lengths, float(x[lj]), float(x[tj]))
    result.curves = _models(record, lam, options, start)
    _model_scalars(result, window)
    _steady_states(result, l_stage)
    s["Lambda"] = predicted_lambda(record.bo, record.oh, h.step, lam, float(s["l_LJ"]))
    s["Lambda_sim"] = rise_distance(x, ca, lj, os_sim.i_peak, mean3(ca, lj), os_sim.peak)
    ca_fit = fit_exponential(x, ca, float(x[lj]), float(x[os_sim.i_peak]) + 1e-9)
    s["Lambda_sim_fit"] = ca_fit.length if ca_fit is not None else math.nan
    s["Pi"] = float(s["Lambda"]) / shape if shape > 0.0 else math.nan
    return result


def sweep_kind(records: list[RunRecord]) -> str:
    """``R0`` if R0 varies across the sweep, else ``Oh`` if Oh varies, else ``Bo``."""

    def spread(values: list[float]) -> float:
        arr = np.asarray(values)
        return float((arr.max() - arr.min()) / abs(arr.mean())) if arr.size > 1 else 0.0

    if spread([r.r0 for r in records]) > SWEEP_SPREAD:
        return "R0"
    if spread([r.oh for r in records]) > SWEEP_SPREAD:
        return "Oh"
    return "Bo"


def mark_duplicates(analyses: list[RunAnalysis]) -> None:
    """A run whose ``X`` and ``Ca`` series equal an earlier run's is that run's duplicate."""
    for i, later in enumerate(analyses):
        fl = later.record.frames
        for earlier in analyses[:i]:
            fe = earlier.record.frames
            if earlier.duplicate_of is None and len(fe) == len(fl) and np.array_equal(fe[["X", "Ca"]], fl[["X", "Ca"]]):
                later.duplicate_of = earlier.record.name
                break


def assign_kinds(analyses: list[RunAnalysis]) -> dict[str, str]:
    """Each sweep's kind; each run plotted under the first of :data:`KIND_PRIORITY` it belongs to."""
    sweeps: dict[str, list[RunRecord]] = {}
    for a in analyses:
        for sweep in a.record.sweeps:
            sweeps.setdefault(sweep, []).append(a.record)
    kinds = {sweep: sweep_kind(members) for sweep, members in sweeps.items()}
    for a in analyses:
        own = {kinds[s] for s in a.record.sweeps}
        a.kind = next((k for k in KIND_PRIORITY if k in own), "")
    return kinds


def read_regime_csv(path: Path) -> tuple[float | None, pd.DataFrame]:
    """``lambda_star_global`` from the header of a ``regime_map.csv``, and its table."""
    lam = None
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if not line.startswith("#"):
                break
            key, _, value = line[1:].partition("=")
            if key.strip() == "lambda_star_global":
                lam = float(value.split()[0])
    return lam, pd.read_csv(path, comment="#")


def compare_models(
    records: list[RunRecord],
    reference: RunRecord,
    options: ModelOptions,
    *,
    lambda_star: float | None = None,
    regime_csv: Path | None = None,
) -> ModelComparison:
    """Analyse every run against the force balance with one ``lambda*``.

    ``lambda*`` is, in order: *lambda_star*; ``lambda_star_global`` of *regime_csv*;
    calibrated over the moving runs as the regime map does.
    """
    regime = None
    source = "given"
    if lambda_star is None and regime_csv is not None:
        lambda_star, regime = read_regime_csv(regime_csv)
        source = f"regime map ({regime_csv})"
    elif regime_csv is not None:
        _, regime = read_regime_csv(regime_csv)
    if lambda_star is None:
        moving = [r for r in records if not is_pinned(r, options.pin_threshold)]
        lambda_star = calibrate_lambda_star([calibration_series(r) for r in moving])
        source = f"calibrated over {len(moving)} moving runs"
    analyses = [analyse_run(r, lambda_star, options) for r in records]
    mark_duplicates(analyses)
    assign_kinds(analyses)
    ref = next((a for a in analyses if a.record.path.resolve() == reference.path.resolve()), None)
    if ref is None:
        ref = analyse_run(reference, lambda_star, options)
    plotted = [a for a in analyses if a.plotted]
    points = [
        (float(a.scalars[f"l_{k}"]), float(a.scalars[f"beta_{k}"]))
        for a in plotted
        for k in STAGES
        if not a.scalars.get(f"no_plateau_{k}", False)
    ]
    lam_ss = origin_slope(np.array([p[0] for p in points]), np.array([p[1] for p in points])) if points else math.nan
    pi = np.array([float(a.scalars["Pi"]) for a in plotted])
    flags = np.array([bool(a.scalars["overshoot"]) for a in plotted])
    threshold = pi_threshold(pi, flags)
    return ModelComparison(
        analyses=analyses,
        reference=ref,
        lambda_star=lambda_star,
        lambda_source=source,
        lambda_star_ss=lam_ss,
        pi_c=threshold.value,
        pi_verdict=threshold.verdict,
        options=options,
        regime=regime,
    )
