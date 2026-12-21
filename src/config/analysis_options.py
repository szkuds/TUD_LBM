"""Values of the post-processing options the CLI offers: one definition each.

These are not :class:`~src.config.simulation_config.SimulationConfig` fields; a
run never reads them. They live here so the click choices and the functions
that take them cannot list different values.
"""

from __future__ import annotations
from enum import StrEnum


class Smoothing(StrEnum):
    """How the acceleration series is smoothed before the regime fit."""

    RAW = "raw"
    SAVGOL = "savgol"


class AxisScale(StrEnum):
    """Scale of a regime-map axis; the values are matplotlib's scale names."""

    LINEAR = "linear"
    LOG = "log"


class StepwiseBeta(StrEnum):
    """Friction factor of the stepwise model: the pre-step value, or one per stage."""

    PRE = "pre"
    STAGE = "stage"


class InputVariable(StrEnum):
    """What the measured-angle model interpolates its measured inputs in."""

    T = "T"
    X = "X"


class MeasuredFriction(StrEnum):
    """Friction of the measured-angle model.

    ``quasi-steady``: ``beta(t) = (Bo - H(t))/Ca(t)`` from each frame of the simulation;
    ``measured``: the closure ``lambda* l(t)/R0`` with the measured contact length;
    ``fixed``: the closure with ``l`` fixed at its pre-step value.
    """

    QUASI_STEADY = "quasi-steady"
    MEASURED = "measured"
    FIXED = "fixed"


class RegimeAxis(StrEnum):
    """y axis of the regime-extension panel: the change in base radius, or R0."""

    DR = "dr"
    R0 = "R0"
