"""Config-derived scalar quantities used to normalise droplet metrics.

This module owns the single closed-form surface-tension formula. Policy about
*which* surface tension to prefer (measured vs analytical) lives with the
consumer; see
:func:`src.simulation_io.analysis.physical_parameters.physical_parameters._resolve_surface_tension`.
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import TYPE_CHECKING
from typing import NamedTuple
from src.config.init_field import load_init_field
from src.config.multiphase import multiphase_params
from src.simulation_io.analysis.droplet_metrics._inclusion import resolve_dispersed_phase
from src.simulation_io.analysis.droplet_metrics._snapshot import contact_angles_from_rho
from src.simulation_io.analysis.droplet_metrics._snapshot import extract_rho_2d
from src.simulation_io.analysis.droplet_metrics._snapshot import touches_edge

if TYPE_CHECKING:
    import numpy as np
    from src.config import SimulationConfig
    from src.config.boundary import Edge
    from src.config.initialisation import DispersedPhase

_WIDTH_EPS = 1e-15

#: Radius used when neither a setup contact line nor configured radii resolve.
_DEFAULT_R_ZERO = 27.0


class RZero(NamedTuple):
    """Resolved R₀ plus whether the nominal-radius fallback was used."""

    value: float
    used_fallback: bool


def analytical_sigma_lg(config: SimulationConfig) -> float | None:
    """Closed-form liquid-gas surface tension ``gamma = (2/3)(kappa/W)*drho**2``.

    Returns ``None`` when any required parameter is missing or the interface
    width is effectively zero. This is the *formula* only — it makes no
    judgement about whether a measured value should be preferred.
    """
    params = multiphase_params(config)
    if params is None:
        return None
    kappa, width, rho_l, rho_v = params.kappa, params.interface_width, params.rho_l, params.rho_v
    if abs(float(width)) < _WIDTH_EPS:
        return None
    drho = float(rho_l) - float(rho_v)
    return (2.0 / 3.0) * (float(kappa) / float(width)) * drho**2


def measured_sigma_lg(config: SimulationConfig) -> float | None:
    """Calibrated surface tension of the run's fluid, when one has been measured.

    Resolved by :func:`~src.simulation_io.analysis.surface_tension.cached_surface_tension`:
    a run's ``config.toml`` does not store it, so it is looked up in the
    calibration cache by the fluid's parameters. Absent for a fluid that was
    never calibrated.
    """
    from src.simulation_io.analysis.surface_tension import cached_surface_tension

    return cached_surface_tension(config)


def resolve_r_zero(config: SimulationConfig) -> RZero:
    """Initial droplet radius in lattice units.

    Derived from half of the setup contact-line length when the init file is
    readable. Otherwise falls back to ``initialisation.radii[0] * min(nx, ny)``
    (or 27.0 when no radii are given) and flags ``used_fallback=True``.
    """
    from src.simulation_io.analysis.physical_parameters.physical_parameters import _get_setup_contact_line_length

    length = _get_setup_contact_line_length(config)
    if length is not None:
        return RZero(length / 2.0, used_fallback=False)

    init = config.initialisation
    radii = init.get("radii", []) if isinstance(init, dict) else []
    if radii:
        nominal = float(radii[0]) * float(min(config.grid_shape[0], config.grid_shape[1]))
        return RZero(nominal, used_fallback=True)
    return RZero(_DEFAULT_R_ZERO, used_fallback=True)


def initial_contact_angle(config: SimulationConfig) -> float | None:
    """The contact angle of the init field in degrees, averaged over both contact lines.

    Read off the field the run starts from, not off its first snapshot: the first
    steps can already move an angle to a bound of its hysteresis window. ``None``
    without an init file, or when its inclusion does not touch the wetting edge.
    """
    from src.simulation_io.analysis.physical_parameters.physical_parameters import resolve_wetting_edge

    field = load_init_field(config)
    if field is None:
        return None
    rho_2d = extract_rho_2d(field.rho)
    edge = resolve_wetting_edge(config)
    if not touches_edge(rho_2d, field.rho_mean, edge):
        return None
    left, right = contact_angles_from_rho(rho_2d, field.rho_mean, edge)
    return 0.5 * (left + right)


def resolve_step_x(config: SimulationConfig) -> float | None:
    """Chemical step location in lattice units, or ``None`` for a run without a chemical step.

    The config requires ``chemical_step_location`` in every ``[chemical_step]``.
    """
    chem = config.chemical_step
    if not chem:
        return None
    return float(chem["chemical_step_location"]) * float(config.grid_shape[0])


def inclination_angle_deg(config: SimulationConfig) -> float:
    """Gravity inclination angle in degrees, or ``0.0`` when not configured.

    Delegates so that ``[gravity_masked_force]`` counts too. Reading only
    ``[gravity_force]`` left every masked-force run at ``0.0``, which
    silently turned ``Ca_norm`` back into plain ``Ca``.
    """
    from src.simulation_io.analysis.physical_parameters.physical_parameters import _resolve_gravity_inclination

    return _resolve_gravity_inclination(config)


@dataclass(frozen=True)
class MetricScales:
    """Scalar quantities that normalise a run's droplet metrics."""

    rho_mean: float
    rho_l: float
    sigma_measured: float | None
    sigma_analytical: float | None
    nu: float
    r_zero: float
    r_zero_is_fallback: bool
    offset_x: float
    incl_deg: float
    save_interval: int
    wall_edge: Edge
    #: Initial droplet area Omega_D = L_eff**2, the square of the length the
    #: dimensionless numbers are built from (so not a second area measurement).
    omega: float
    #: The inclusion's phase (:func:`resolve_dispersed_phase`): every mask uses it.
    dispersed: DispersedPhase

    @property
    def sigma_primary(self) -> float | None:
        """The surface tension to normalise with: measured when calibrated.

        Note that ``sigma_analytical`` is the closed-form double-well value. It
        is not valid for ``carnahan-starling``, where only a measured value is
        physically meaningful — hence the preference order.
        """
        return self.sigma_measured if self.sigma_measured is not None else self.sigma_analytical

    @property
    def sigma_source(self) -> str:
        """``"measured"`` or ``"analytical"`` — which value ``sigma_primary`` returned."""
        return "measured" if self.sigma_measured is not None else "analytical"


def resolve_scales(config: SimulationConfig, rho_2d: np.ndarray | None = None) -> MetricScales | None:
    """Resolve every scaling quantity for *config*.

    *rho_2d* is any snapshot's density, read only when the config does not name
    the dispersed phase (see :func:`resolve_dispersed_phase`).

    Returns ``None`` when the config lacks the multiphase parameters required
    to define a liquid-gas interface — neither a measured nor a closed-form
    surface tension is obtainable. That is a capability failure rather than an
    error: callers skip the run.
    """
    # ``physical_parameters`` owns the wetting-wall definition -- it needs the
    # same answer to pick the wall row for the setup contact-line measurement --
    # and imports back into this module, so it is reached lazily, as
    # :func:`resolve_r_zero` does.
    from src.simulation_io.analysis.physical_parameters.physical_parameters import (
        _resolve_length_for_dimensionless_numbers,
    )
    from src.simulation_io.analysis.physical_parameters.physical_parameters import resolve_wetting_edge

    params = multiphase_params(config)
    if params is None:
        return None
    sigma_measured = measured_sigma_lg(config)
    sigma_analytical = analytical_sigma_lg(config)
    if sigma_measured is None and sigma_analytical is None:
        return None

    r_zero = resolve_r_zero(config)
    step_x = resolve_step_x(config)
    rho_mean = (float(params.rho_l) + float(params.rho_v)) / 2.0
    return MetricScales(
        rho_mean=rho_mean,
        rho_l=float(params.rho_l),
        sigma_measured=sigma_measured,
        sigma_analytical=sigma_analytical,
        nu=(float(config.tau) - 0.5) / 3.0,
        r_zero=r_zero.value,
        r_zero_is_fallback=r_zero.used_fallback,
        offset_x=step_x if step_x is not None else float(config.grid_shape[0] // 2),
        incl_deg=inclination_angle_deg(config),
        save_interval=max(config.save_interval, 1),
        wall_edge=resolve_wetting_edge(config),
        omega=_resolve_length_for_dimensionless_numbers(config)[0] ** 2,
        dispersed=resolve_dispersed_phase(config, rho_2d, rho_mean),
    )
