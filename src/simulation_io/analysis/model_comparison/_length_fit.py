"""Exponential fit of a length curve (manuscript Eq. l_fit), in the centre-of-mass position.

``y(X) = y_inf - (y_inf - y_0) exp(-(X - X_0) / Lambda)`` with ``X_0`` fixed. The same
form fits the contact length over the crossing (``Lambda_shape``) and after it, and
``Ca`` over its rise to the crossing peak (``Lambda_sim_fit``).
"""

from __future__ import annotations
import math
from typing import NamedTuple
import numpy as np
from scipy.optimize import curve_fit

#: Fewest frames an exponential is fitted to (three parameters and a residual).
MIN_FIT_FRAMES = 4
#: ``Lambda`` is bounded to this many window lengths.
LENGTH_BOUND_FACTOR = 5.0
#: Initial ``Lambda``, as a fraction of the window length.
LENGTH_GUESS_FRACTION = 0.3
#: Initial ``y_inf``: the median over the last 30% of the window.
TAIL_FRACTION = 0.30


class ExpFit(NamedTuple):
    """Fitted parameters, their 1-sigma errors, ``R^2``, and the fixed origin ``x0``."""

    y_inf: float
    y0: float
    length: float
    y_inf_err: float
    y0_err: float
    length_err: float
    r2: float
    x0: float
    span: float


def exp_rise(x: np.ndarray, y_inf: float, y0: float, length: float, x0: float) -> np.ndarray:
    """``y_inf - (y_inf - y0) exp(-(x - x0) / length)``."""
    return y_inf - (y_inf - y0) * np.exp(-(x - x0) / length)


def monotonic_mask(x: np.ndarray) -> np.ndarray:
    """Frames whose ``x`` exceeds every earlier ``x``: the inclusion moving forward."""
    running = np.maximum.accumulate(x)
    keep = np.ones(x.size, dtype=bool)
    keep[1:] = x[1:] > running[:-1]
    return keep


def fit_exponential(x: np.ndarray, y: np.ndarray, x0: float, x1: float = math.inf) -> ExpFit | None:
    """Fit over ``x0 <= x < x1`` (forward-moving frames only); ``None`` if it cannot be fitted."""
    keep = monotonic_mask(x) & (x >= x0) & (x < x1)
    xs, ys = x[keep], y[keep]
    if xs.size < MIN_FIT_FRAMES:
        return None
    span = float((x1 if math.isfinite(x1) else xs.max()) - x0)
    if span <= 0.0:
        return None
    tail = ys[int((1 - TAIL_FRACTION) * ys.size) :]
    p0 = (float(np.median(tail)), float(ys[0]), LENGTH_GUESS_FRACTION * span)
    bounds = ((-np.inf, -np.inf, 1e-9 * span), (np.inf, np.inf, LENGTH_BOUND_FACTOR * span))

    def model(xv: np.ndarray, y_inf: float, y0: float, length: float) -> np.ndarray:
        return exp_rise(xv, y_inf, y0, length, x0)

    try:
        params, cov = curve_fit(model, xs, ys, p0=p0, bounds=bounds, maxfev=20000)
    except (RuntimeError, ValueError):
        return None
    errors = np.sqrt(np.clip(np.diag(cov), 0.0, np.inf))
    residual = ys - model(xs, *params)
    total = float(np.sum((ys - ys.mean()) ** 2))
    r2 = 1.0 - float(np.sum(residual**2)) / total if total > 0.0 else math.nan
    return ExpFit(
        y_inf=float(params[0]),
        y0=float(params[1]),
        length=float(params[2]),
        y_inf_err=float(errors[0]),
        y0_err=float(errors[1]),
        length_err=float(errors[2]),
        r2=r2,
        x0=x0,
        span=span,
    )
