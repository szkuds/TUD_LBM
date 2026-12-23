"""The reduced force balance, manuscript Eq. (force_non_dim), and its two closures.

    dCa/dT = Oh^2 [Bo_par - H - beta_f Ca],   dX/dT = Ca,   beta_f = lambda* l / R0.

* **stepwise**: ``H`` takes ``H_pre``, ``H_step``, ``H_post`` from the imposed angles and
  switches when the model's own ``X`` passes ``X_LJ`` and ``X_TJ``; the switches are
  terminal events and the integration restarts from each.
* **measured-angle**: ``H`` (3-frame moving median) is the simulation's, linearly
  interpolated in ``T`` or in the model's own ``X``, and so is ``beta_f``: either the
  closure with the measured ``l``, or the quasi-steady friction ``(Bo_par - H)/Ca`` of
  each frame (:func:`quasi_steady_beta`), which needs neither ``lambda*`` nor ``l``.
"""

from __future__ import annotations
import math
from typing import TYPE_CHECKING
from typing import NamedTuple
import numpy as np
from scipy.integrate import solve_ivp
from scipy.ndimage import median_filter
from scipy.optimize import least_squares
from src.config.analysis_options import InputVariable

if TYPE_CHECKING:
    from collections.abc import Callable
    from src.simulation_io.analysis.model_comparison._runs import StageAngles

RTOL = 1e-8
ATOL = 1e-10
#: Relative tolerance of the stepwise monotonicity check.
MONOTONIC_TOL = 1e-9
#: Index of the post-step stage; fewest points a stage needs for the monotonicity check.
LAST_STAGE = 2
MIN_MONOTONIC_POINTS = 3


class StageH(NamedTuple):
    """The capillary term of each stage, from the imposed angles."""

    pre: float
    step: float
    post: float


class Trajectory(NamedTuple):
    """A model curve at the requested times."""

    T: np.ndarray
    X: np.ndarray
    Ca: np.ndarray


class Balance(NamedTuple):
    """The dimensionless coefficients of one run."""

    bo: float
    oh: float
    lam: float


def _cos(deg: float) -> float:
    return math.cos(math.radians(deg))


def stage_values(angles: StageAngles) -> StageH:
    """``H_pre = cos th_R^phob - cos th_A^phob``, ``H_step = cos th_R^phob - cos th_A^phil``, ``H_post``."""
    return StageH(
        _cos(angles.receding_pre) - _cos(angles.advancing_pre),
        _cos(angles.receding_pre) - _cos(angles.advancing_post),
        _cos(angles.receding_post) - _cos(angles.advancing_post),
    )


def max_step(t_eval: np.ndarray) -> float:
    """Half the smallest frame spacing in ``T``."""
    return 0.5 * float(np.min(np.diff(t_eval))) if t_eval.size > 1 else np.inf


class _StageRhs:
    """Right-hand side of the force balance at a constant ``H`` and ``l``."""

    def __init__(self, balance: Balance, h: float, length: float) -> None:
        self.balance, self.h, self.length = balance, h, length

    def __call__(self, _t: float, y: np.ndarray) -> list[float]:
        b = self.balance
        return [b.oh**2 * (b.bo - self.h - b.lam * self.length * y[0]), y[0]]


class _Crossing:
    """Terminal ``solve_ivp`` event: the model's ``X`` passes *boundary* moving forward."""

    terminal = True
    direction = 1.0

    def __init__(self, boundary: float) -> None:
        self.boundary = boundary

    def __call__(self, _t: float, y: np.ndarray) -> float:
        return float(y[1] - self.boundary)


def stepwise_trajectory(
    balance: Balance,
    h: StageH,
    lengths: tuple[float, float, float],
    *,
    x_lj: float,
    x_tj: float,
    ca0: float,
    x0: float,
    t_eval: np.ndarray,
) -> tuple[Trajectory, np.ndarray]:
    """The stepwise model at *t_eval*, and the stage index (0, 1, 2) of each point.

    *lengths* is ``l/R0`` in each stage; all three equal gives the constant-friction
    baseline. A stage whose ``Ca`` is not monotonic raises: that is an integration or
    event bug, not physics (each stage is linear with constant coefficients).
    """
    stages_h = (h.pre, h.step, h.post)
    bounds = (x_lj, x_tj)
    stage = int(np.searchsorted(bounds, x0, side="right"))
    state = np.array([ca0, x0])
    t_cur = float(t_eval[0])
    ca_out, x_out = np.full(t_eval.size, np.nan), np.full(t_eval.size, np.nan)
    stage_out = np.full(t_eval.size, -1)
    step_size = max_step(t_eval)
    while True:
        rhs = _StageRhs(balance, stages_h[stage], lengths[stage])
        events = []
        if stage < LAST_STAGE:
            events.append(_Crossing(bounds[stage]))
        sol = solve_ivp(
            rhs,
            (t_cur, float(t_eval[-1])),
            state,
            method="RK45",
            rtol=RTOL,
            atol=ATOL,
            max_step=step_size,
            events=events or None,
            dense_output=True,
        )
        t_end = float(sol.t[-1])
        inside = (t_eval >= t_cur) & (t_eval <= t_end) & (stage_out < 0)
        if inside.any():
            values = sol.sol(t_eval[inside])
            ca_out[inside], x_out[inside] = values[0], values[1]
            stage_out[inside] = stage
        if sol.status != 1:  # finished without an event
            break
        state = sol.y_events[0][0]
        state[1] = bounds[stage]  # land exactly on the boundary
        t_cur = float(sol.t_events[0][0])
        stage += 1
    _check_monotonic(ca_out, stage_out)
    return Trajectory(t_eval, x_out, ca_out), stage_out


def _check_monotonic(ca: np.ndarray, stage: np.ndarray) -> None:
    for k in range(LAST_STAGE + 1):
        values = ca[stage == k]
        if values.size < MIN_MONOTONIC_POINTS:
            continue
        diff = np.diff(values)
        tol = MONOTONIC_TOL * max(float(np.max(np.abs(values))), 1e-12)
        if not (np.all(diff >= -tol) or np.all(diff <= tol)):
            msg = f"stepwise model: Ca is not monotonic in stage {k} (integration or event bug)"
            raise RuntimeError(msg)


def stepwise_h(x: np.ndarray, h: StageH, x_lj: float, x_tj: float) -> np.ndarray:
    """The stepwise ``H`` at positions *x*."""
    return np.where(x < x_lj, h.pre, np.where(x < x_tj, h.step, h.post))


def smoothed_h(h: np.ndarray) -> np.ndarray:
    """3-frame moving median of the measured ``H``: removes frame-to-frame angle noise."""
    return median_filter(h, size=3, mode="nearest")


def quasi_steady_beta(bo: float, h: np.ndarray, ca: np.ndarray) -> np.ndarray:
    """``(Bo - H)/Ca`` per frame, on 3-frame medians of ``H`` and ``Ca``.

    A frame with ``Ca <= 0`` (before depinning) has no friction of its own; it takes the
    value interpolated from the frames that have one.
    """
    ca_smooth = median_filter(ca, size=3, mode="nearest")
    moving = ca_smooth > 0.0
    beta = np.full(ca.size, np.nan)
    beta[moving] = (bo - smoothed_h(h)[moving]) / ca_smooth[moving]
    if moving.any() and not moving.all():
        index = np.arange(ca.size)
        beta[~moving] = np.interp(index[~moving], index[moving], beta[moving])
    return beta


def _interpolant(knots: np.ndarray, values: np.ndarray) -> Callable[[float], float]:
    def at(v: float) -> float:
        return float(np.interp(v, knots, values))

    return at


def measured_trajectory(
    balance: Balance,
    frames_t: np.ndarray,
    frames_x: np.ndarray,
    h: np.ndarray,
    beta: np.ndarray,
    *,
    ca0: float,
    x0: float,
    t_eval: np.ndarray,
    input_var: InputVariable,
) -> Trajectory:
    """The measured-angle model at *t_eval*; *h* and *beta* are per frame (*h* already smoothed).

    Only ``bo`` and ``oh`` of *balance* are used: *beta* is the friction itself.

    With ``input_var = X`` the inputs are read at the model's own position, on the
    forward-moving frames only.
    """
    if input_var == InputVariable.T:
        knots, h_values, b_values = frames_t, h, beta
    else:
        forward = np.ones(frames_x.size, dtype=bool)
        forward[1:] = frames_x[1:] > np.maximum.accumulate(frames_x)[:-1]
        knots, h_values, b_values = frames_x[forward], h[forward], beta[forward]
    h_at, beta_at = _interpolant(knots, h_values), _interpolant(knots, b_values)
    column = 0 if input_var == InputVariable.T else 1

    def rhs(t: float, y: np.ndarray) -> list[float]:
        where = t if column == 0 else y[1]
        return [balance.oh**2 * (balance.bo - h_at(where) - beta_at(where) * y[0]), y[0]]

    sol = solve_ivp(
        rhs,
        (float(t_eval[0]), float(t_eval[-1])),
        [ca0, x0],
        method="RK45",
        t_eval=t_eval,
        rtol=RTOL,
        atol=ATOL,
        max_step=max_step(t_eval),
    )
    ca, x = np.full(t_eval.size, np.nan), np.full(t_eval.size, np.nan)
    ca[: sol.y.shape[1]], x[: sol.y.shape[1]] = sol.y[0], sol.y[1]
    return Trajectory(t_eval, x, ca)


def exponential_integrator_ca(
    balance: Balance, t: np.ndarray, h: np.ndarray, length: np.ndarray, ca0: float
) -> np.ndarray:
    """``Ca(T)`` with measured ``H(T)`` and ``l(T)``, exact per frame interval at midpoint coefficients.

    The regime map's calibration integrator: stable for any ``lambda*``.
    """
    a = balance.oh**2 * (balance.bo - 0.5 * (h[1:] + h[:-1]))
    b = balance.oh**2 * balance.lam * 0.5 * (length[1:] + length[:-1])
    ca = np.empty(t.size)
    ca[0] = ca0
    decay = np.exp(-b * np.diff(t))
    target = a / b
    for i in range(t.size - 1):
        ca[i + 1] = target[i] + (ca[i] - target[i]) * decay[i]
    return ca


class CalibrationSeries(NamedTuple):
    """What the ``lambda*`` calibration reads of one run, from its depinning frame on."""

    bo: float
    oh: float
    t: np.ndarray
    h: np.ndarray
    length: np.ndarray
    ca: np.ndarray


def calibrate_lambda_star(series: list[CalibrationSeries]) -> float:
    """The one ``lambda*`` that fits every run's measured ``Ca`` with measured ``H`` and ``l``."""

    def residual(p: np.ndarray) -> np.ndarray:
        parts = []
        for s in series:
            model = exponential_integrator_ca(Balance(s.bo, s.oh, float(p[0])), s.t, s.h, s.length, float(s.ca[0]))
            parts.append((model - s.ca) / np.sqrt(np.mean(s.ca**2)))
        return np.concatenate(parts)

    return float(least_squares(residual, x0=[2.0], bounds=(1e-6, np.inf)).x[0])


def relative_rms(model: np.ndarray, measured: np.ndarray) -> float:
    """RMS of ``model - measured`` over the RMS of ``measured`` (finite points only)."""
    ok = np.isfinite(model) & np.isfinite(measured)
    if not ok.any():
        return math.nan
    scale = float(np.sqrt(np.mean(measured[ok] ** 2)))
    return float(np.sqrt(np.mean((model[ok] - measured[ok]) ** 2))) / scale if scale > 0.0 else math.nan
