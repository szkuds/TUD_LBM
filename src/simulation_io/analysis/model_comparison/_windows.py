"""Frame windows of a chemical-step crossing: depinning, the crossing, the steady states.

The definitions are those of the regime map (``regime_map_overshoot.py``):

* depinning ``i0``: the first frame at which both contact lines have moved more
  than :data:`DEPIN_LU` from their start;
* ``i_LJ``: the first frame with the leading line at or past the step;
* ``i_TJ``: the first frame after it with the trailing line at or past
  ``step_x - edge_width - HOLD_TOL``. The solver holds a trailing line on the
  pre-step region at the step minus the edge width, so this *is* "at the step";
* the overshoot: the maximum of the 3-point smoothed ``Ca`` over ``[i_LJ, i_TJ]``
  against the plateau, the median over the last 30% of that window without its
  final 5%.
"""

from __future__ import annotations
import math
from typing import NamedTuple
import numpy as np

DEPIN_LU = 0.5
HOLD_TOL = 0.05
PLATEAU_FRACTION = 0.30
PLATEAU_END_EXCLUDE = 0.05
#: Window A: the last 40% of the frames between depinning and ``i_LJ``.
WINDOW_A_FRACTION = 0.40
#: Window E: the last 20% of the run.
WINDOW_E_FRACTION = 0.20
#: A window whose linear fit of ``Ca`` changes by more than this fraction of its mean has no plateau.
PLATEAU_DRIFT_LIMIT = 0.02
#: Fewest frames a window needs to be a window.
MIN_WINDOW_FRAMES = 3


class CrossingWindow(NamedTuple):
    """Frame indices of the crossing; ``tj_reached`` is false when ``i_TJ`` is the last frame."""

    i_lj: int
    i_tj: int
    tj_reached: bool


class Overshoot(NamedTuple):
    """``Ca_peak`` (its frame) and ``Ca_plateau`` over the crossing, and the percentage between."""

    peak: float
    i_peak: int
    plateau: float
    pct: float


def depin_index(lead: np.ndarray, trail: np.ndarray) -> int:
    """First frame at which both contact lines have moved; ``0`` if they never do."""
    moved = (np.abs(lead - lead[0]) > DEPIN_LU) & (np.abs(trail - trail[0]) > DEPIN_LU)
    return int(np.argmax(moved)) if moved.any() else 0


def crossing_window(
    lead: np.ndarray, trail: np.ndarray, *, step_x: float, edge_width: float, travel: float
) -> CrossingWindow | None:
    """The crossing window, or ``None`` when the leading line never reaches the step."""
    lead_at = np.flatnonzero(travel * (lead - step_x) >= 0.0)
    if not lead_at.size:
        return None
    i_lj = int(lead_at[0])
    hold = step_x - travel * (edge_width + HOLD_TOL)
    trail_at = np.flatnonzero(travel * (trail[i_lj:] - hold) >= 0.0)
    if trail_at.size:
        return CrossingWindow(i_lj, i_lj + int(trail_at[0]), True)
    return CrossingWindow(i_lj, len(lead) - 1, False)


def plateau_slice(i_lj: int, i_tj: int) -> slice:
    """The ``Ca_plateau`` frames: the last 30% of ``[i_LJ, i_TJ]`` without its final 5%."""
    n = i_tj - i_lj + 1
    return slice(i_lj + int((1 - PLATEAU_FRACTION) * n), i_lj + int((1 - PLATEAU_END_EXCLUDE) * n))


def smooth3(values: np.ndarray) -> np.ndarray:
    """3-point moving mean, end points kept."""
    out = np.convolve(values, np.ones(3) / 3, mode="same")
    out[0], out[-1] = values[0], values[-1]
    return out


def overshoot(ca: np.ndarray, i_lj: int, i_tj: int) -> Overshoot:
    """Peak and plateau of ``Ca`` over the crossing window (indices into *ca*)."""
    window = ca[i_lj : i_tj + 1]
    smooth = smooth3(window)
    i_peak = int(np.argmax(smooth))
    plateau = float(np.median(ca[plateau_slice(i_lj, i_tj)]))
    peak = float(smooth[i_peak])
    pct = 100.0 * (peak / plateau - 1.0) if plateau > 0.0 else math.nan
    return Overshoot(peak, i_lj + i_peak, plateau, pct)


def steady_windows(n_frames: int, i0: int, window: CrossingWindow) -> dict[str, slice | None]:
    """Frame slices of the steady states A, C and E; ``None`` where a stage has no window.

    E is ``None`` when the last 20% of the run starts before ``i_TJ`` (or ``i_TJ`` was never reached).
    """
    a_start = i0 + int((1 - WINDOW_A_FRACTION) * (window.i_lj - i0))
    e_start = n_frames - max(int(WINDOW_E_FRACTION * n_frames), MIN_WINDOW_FRAMES)
    c = plateau_slice(window.i_lj, window.i_tj)
    return {
        "A": slice(a_start, window.i_lj) if window.i_lj - a_start >= MIN_WINDOW_FRAMES else None,
        "C": c if c.stop - c.start >= MIN_WINDOW_FRAMES else None,
        "E": slice(e_start, n_frames) if window.tj_reached and e_start >= window.i_tj else None,
    }


def drifts(values: np.ndarray) -> bool:
    """True when a linear fit over *values* changes by more than 2% of their mean across them."""
    if values.size < MIN_WINDOW_FRAMES:
        return True
    index = np.arange(values.size, dtype=float)
    slope = np.polyfit(index, values, 1)[0]
    mean = abs(float(np.mean(values)))
    return mean <= 0.0 or abs(slope) * (values.size - 1) > PLATEAU_DRIFT_LIMIT * mean


def first_crossing(x: np.ndarray, y: np.ndarray, level: float) -> float:
    """``x`` where *y* first reaches *level*, linearly interpolated (NaN if never)."""
    above = np.flatnonzero(y >= level)
    if not above.size:
        return math.nan
    i = int(above[0])
    if i == 0:
        return float(x[0])
    return float(x[i - 1] + (level - y[i - 1]) / (y[i] - y[i - 1]) * (x[i] - x[i - 1]))
