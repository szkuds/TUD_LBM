"""Which phase the inclusion is, and which way along ``x`` it travels.

The droplet metrics were written for a droplet that slides toward ``+x``. A
bubble in the same configuration goes the other way: both gravity forces put
``+force_g*sin(angle)`` on the dense phase, so the light inclusion rises toward
``-sin(angle)``. Two answers make the analysis serve both:

- :func:`resolve_dispersed_phase` — the phase of the inclusion. The configured
  ``[initialisation] dispersed`` (through :func:`~src.config.initialisation.dispersed_phase`)
  when the config says; else the field's mean density against the threshold. A
  field whose mean lies above the midpoint of the two phases is mostly liquid, so
  its inclusion is vapour; below the midpoint it is liquid.
- :func:`travel_sign` — ``+1`` when the inclusion travels toward ``+x``, ``-1``
  toward ``-x``. Every speed and capillary number of
  :class:`~src.simulation_io.analysis.droplet_metrics.series.DropletSeries` is
  multiplied by it, so positive means forward for a droplet and a bubble alike.

Both are analysis-only. The solver's own choice (the chemical-step knobs) still
reads :func:`~src.config.initialisation.dispersed_phase` and nothing else.
"""

from __future__ import annotations
import math
from typing import TYPE_CHECKING
import numpy as np
from src.config.initialisation import DispersedPhase
from src.config.initialisation import dispersed_phase
from src.config.wetting import chemical_step_regions

if TYPE_CHECKING:
    from src.config import SimulationConfig


def phase_from_mean_density(rho_2d: np.ndarray, rho_mean: float) -> DispersedPhase:
    """The inclusion's phase from the field's mean density against *rho_mean*.

    Mass is conserved, so every snapshot of a run gives the same answer. An exact
    tie falls back to the phase with fewer cells.
    """
    mean = float(np.mean(rho_2d))
    if mean > rho_mean:
        return DispersedPhase.VAPOUR
    if mean < rho_mean:
        return DispersedPhase.LIQUID
    liquid_cells = np.count_nonzero(rho_2d > rho_mean)
    vapour_cells = np.count_nonzero(rho_2d < rho_mean)
    return DispersedPhase.LIQUID if liquid_cells <= vapour_cells else DispersedPhase.VAPOUR


def resolve_dispersed_phase(config: SimulationConfig, rho_2d: np.ndarray | None, rho_mean: float) -> DispersedPhase:
    """The inclusion's phase: the configured one, else the mean-density rule on *rho_2d*.

    Args:
        config: The run's configuration.
        rho_2d: Any snapshot's density in the z=0 plane, read only when the config
            does not name the phase. ``None`` when no field is available.
        rho_mean: The threshold between the phases, as the caller's masks use it.

    Returns:
        The configured phase, the measured one, or ``LIQUID`` (the droplet the
        analysis was written for) when neither is available.
    """
    configured = dispersed_phase(config)
    if configured is not None:
        return configured
    if rho_2d is None:
        return DispersedPhase.LIQUID
    return phase_from_mean_density(rho_2d, rho_mean)


def _gravity_travel(config: SimulationConfig, phase: DispersedPhase) -> float | None:
    """``±1`` from the gravity force along ``x``, or ``None`` when it has no ``x`` component."""
    from src.simulation_io.analysis.physical_parameters.physical_parameters import _gravity_section

    section = _gravity_section(config)
    if section is None:
        return None
    # Both gravity forces put +force_g*sin(angle) along x on the dense phase.
    drive = float(section["force_g"]) * math.sin(math.radians(float(section["inclination_angle_deg"])))
    if drive > 0.0:
        dense_sign = 1.0
    elif drive < 0.0:
        dense_sign = -1.0
    else:
        return None
    return dense_sign if phase == DispersedPhase.LIQUID else -dense_sign


def travel_sign(config: SimulationConfig, phase: DispersedPhase, cm_x: np.ndarray | None = None) -> float:
    """``+1`` when the inclusion travels toward ``+x``, ``-1`` toward ``-x``.

    In order:

    1. a chemical step: its destination side (:attr:`ChemicalStepRegions.travel`);
    2. a gravity force with an ``x`` component: the dense phase follows it, the
       light phase goes the other way;
    3. the measured net displacement ``cm_x[-1] - cm_x[0]``.

    ``+1`` when none of them decides.
    """
    step = chemical_step_regions(config)
    if step is not None:
        return step.travel
    gravity = _gravity_travel(config, phase)
    if gravity is not None:
        return gravity
    if cm_x is not None and np.size(cm_x) > 1 and float(cm_x[-1] - cm_x[0]) < 0.0:
        return -1.0
    return 1.0
