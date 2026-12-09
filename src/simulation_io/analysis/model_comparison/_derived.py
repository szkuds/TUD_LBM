"""Quantities derived from a run's frames and windows (figure panels d-f)."""

from __future__ import annotations
import math
from typing import NamedTuple
import numpy as np
from src.simulation_io.analysis.model_comparison._windows import first_crossing

#: Fraction of the rise that defines the 63% distance (``1 - 1/e``).
RISE_FRACTION = 0.632


class PiThreshold(NamedTuple):
    """``Pi_c`` (NaN when the groups overlap) and why."""

    value: float
    verdict: str


def predicted_lambda(bo: float, oh: float, h_step: float, lam: float, l_lj: float) -> float:
    """Eq. (Lambda): ``(Bo - H_step) / (Oh^2 beta_f,LJ^2)`` with ``beta_f,LJ = lambda* l_LJ``."""
    beta = lam * l_lj
    return (bo - h_step) / (oh**2 * beta**2) if beta > 0.0 and oh > 0.0 else math.nan


def rise_distance(x: np.ndarray, ca: np.ndarray, i_start: int, i_peak: int, ca_start: float, ca_peak: float) -> float:
    """Distance after ``x[i_start]`` over which ``ca`` completes 63% of its rise to *ca_peak*."""
    if i_peak <= i_start or ca_peak <= ca_start:
        return math.nan
    level = ca_start + RISE_FRACTION * (ca_peak - ca_start)
    seg = slice(i_start, i_peak + 1)
    return first_crossing(x[seg], ca[seg], level) - float(x[i_start])


def mean3(values: np.ndarray, i: int) -> float:
    """Mean of the three frames centred on *i* (clipped at the ends)."""
    return float(np.mean(values[max(i - 1, 0) : i + 2]))


def median3(values: np.ndarray, i: int) -> float:
    """Median of the three frames centred on *i* (clipped at the ends)."""
    return float(np.median(values[max(i - 1, 0) : i + 2]))


def origin_slope(x: np.ndarray, y: np.ndarray) -> float:
    """Least-squares slope of a line through the origin."""
    ok = np.isfinite(x) & np.isfinite(y)
    denominator = float(np.sum(x[ok] ** 2))
    return float(np.sum(x[ok] * y[ok])) / denominator if denominator > 0.0 else math.nan


def pi_threshold(pi: np.ndarray, overshoot: np.ndarray) -> PiThreshold:
    """Geometric mean of the largest overshoot ``Pi`` and the smallest no-overshoot ``Pi``, if separable."""
    ok = np.isfinite(pi) & (pi > 0.0)
    yes, no = pi[ok & overshoot], pi[ok & ~overshoot]
    if not yes.size or not no.size:
        return PiThreshold(math.nan, f"only one group (overshoot {yes.size}, none {no.size})")
    if yes.max() < no.min():
        return PiThreshold(float(np.sqrt(yes.max() * no.min())), "separable: overshoot below Pi_c")
    inside = int(np.sum(yes > no.min()) + np.sum(no < yes.max()))
    return PiThreshold(
        math.nan,
        f"not separable: overshoot Pi {yes.min():.3g}-{yes.max():.3g}, "
        f"no overshoot Pi {no.min():.3g}-{no.max():.3g} ({inside} runs inside the overlap)",
    )


def cap_base_length(area: float, theta_deg: float) -> float:
    """Base length of a circular cap of *area* with contact angle *theta_deg* (2D)."""
    theta = math.radians(theta_deg)
    shape = theta - math.sin(theta) * math.cos(theta)
    return 2.0 * math.sin(theta) * math.sqrt(area / shape) if shape > 0.0 else math.nan
