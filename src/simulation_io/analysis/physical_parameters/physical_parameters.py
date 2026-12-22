"""Write a human-readable physical parameter overview to disk.

Generates ``physical_parameters.txt`` in the run directory whenever a
:class:`~src.simulation_io.SimulationIO` is created with a config.  Unlike the
saved TOML (machine-readable, round-trippable), this file is intended to
be read directly by a human and includes derived quantities such as
kinematic viscosity.

Public API::

    from src.simulation_io.analysis.physical_parameters import write_physical_parameters
    write_physical_parameters(config, "/path/to/run/physical_parameters.txt")
"""

from __future__ import annotations
import math
from dataclasses import dataclass
from dataclasses import field
from datetime import UTC
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING
from typing import Any
import numpy as np
from src.config.boundary import Edge
from src.config.init_field import load_init_field
from src.config.initialisation import DispersedPhase
from src.config.initialisation import dispersed_phase
from src.config.multiphase import is_multiphase
from src.config.multiphase import multiphase_params
from src.operators.macroscopic.eos import analytical_surface_tension
from src.operators.macroscopic.eos import build_pressure_fn
from src.operators.macroscopic.eos import coexistence_densities
from src.operators.macroscopic.eos import curved_coexistence_densities
from src.operators.macroscopic.eos import has_analytical_surface_tension
from src.operators.wetting._canonical_view import to_canonical
from src.registry import get_operator_names
from src.registry import get_operators
from src.simulation_io.analysis.physical_parameters import (
    numbers as _numbers,  # noqa: F401  (registers the dimensionless operators)
)
from src.simulation_io.analysis.physical_parameters._inputs import DimensionlessInputs

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Mapping
    from src.config.simulation_config import SimulationConfig
    from src.protocols import DimensionlessNumberOperator
    from src.registry import OperatorEntry

_CS2 = 1.0 / 3.0  # Speed of sound squared for D2Q9/D3Q19


def _nu(tau: float) -> float:
    """Kinematic viscosity from relaxation time: nu = cs2 * (tau - 0.5)."""
    return _CS2 * (tau - 0.5)


def _section(title: str) -> str:
    return f"\n{title}\n" + "-" * len(title)


def _row(label: str, value: object, indent: int = 2) -> str:
    pad = " " * indent
    return f"{pad}{label:<26}{value}"


def _add_simulation_section(lines: list[str], config: SimulationConfig) -> None:
    lines.append(_section("Simulation"))
    if config.simulation_name:
        lines.append(_row("Name:", config.simulation_name))
    lines.append(_row("Type:", "multiphase" if is_multiphase(config) else "single_phase"))
    lines.append(_row("Lattice:", config.lattice_type))


def _add_grid_section(lines: list[str], config: SimulationConfig) -> None:
    lines.append(_section("Grid"))
    shape = config.grid_shape
    display_shape = shape[:2] if shape[2] == 1 else shape
    lines.extend(
        [
            _row("Shape:", " x ".join(str(n) for n in display_shape)),
            _row("Timesteps:", config.nt),
            _row("Save interval:", config.save_interval),
        ]
    )


def _add_collision_section(lines: list[str], config: SimulationConfig) -> None:
    lines.append(_section("Collision"))
    tau = config.tau
    lines.extend(
        [
            _row("Collision scheme:", config.collision_scheme),
            _row("tau:", tau),
            _row("nu (kinematic viscosity):", f"{_nu(tau):.6g}  [cs2*(tau-0.5)]"),
        ]
    )


def _get_setup_contact_line_length(config: SimulationConfig) -> float | None:
    """Calculate the distance between the two contact lines at setup."""
    if config.init_type == "init_from_file":
        return _get_contact_line_length_from_file(config)

    init = config.initialisation
    if not init or not isinstance(init, dict):
        return None
    try:
        centres = init.get("centres", [])
        radii = init.get("radii", [])
        if not centres or not radii:
            return None

        nx = float(config.grid_shape[0])
        ny = float(config.grid_shape[1])
        min_dim = min(nx, ny)

        fx, fy = float(centres[0][0]), float(centres[0][1])
        r = float(radii[0])

        _r = r * min_dim
        # Compute distance to the closest bounding wall (0, nx) or (0, ny)
        dist_x = min(fx * nx, (1.0 - fx) * nx)
        dist_y = min(fy * ny, (1.0 - fy) * ny)
        wall_dist = min(dist_x, dist_y)

        val = _r**2 - wall_dist**2
        if val > 0:
            return 2.0 * (val**0.5)
    except (IndexError, ValueError, TypeError):
        pass
    return None


#: A wall row must cross ``rho_mean`` at least twice to bracket a contact line.
_MIN_CROSSINGS = 2

#: Smallest single-cell density step across which the ``rho_mean`` crossing is
#: interpolated. A flatter step makes the interpolation below explode, so the
#: row yields no usable length. An explicit absolute tolerance is required:
#: ``math.isclose(x, 0.0)`` defaults to ``abs_tol=0.0`` and so reduces to
#: ``x == 0.0``, which is the one case that never needed guarding.
_MIN_CROSSING_SLOPE = 1e-9


def resolve_wetting_edge(config: SimulationConfig) -> Edge:
    """The wall the solver measures contact angles at, else :attr:`Edge.BOTTOM`.

    The wall is :func:`~src.operators.wetting._edge_config.first_wetting_edge`,
    so the wall reported here is the one the solver actually measured at.
    Non-wetting runs fall back to the bottom wall, for which the canonical
    transform is the identity.

    Defined here rather than in :mod:`..droplet_metrics._scales` so that this
    module — which ``_scales`` already imports from lazily — does not have to
    import back into ``droplet_metrics``.
    """
    from src.operators.wetting._edge_config import first_wetting_edge

    return first_wetting_edge(config.boundary_conditions) or Edge.BOTTOM


def _contact_line_length_from_rho(rho: np.ndarray, rho_mean: float, wall_edge: Edge = Edge.BOTTOM) -> float | None:
    """Return setup contact-line spacing from a rho field using wall-row transitions.

    *wall_edge* names the wetting edge. The row is taken from the wall-aligned
    canonical view for that edge, so a droplet or bubble on ``"top"``,
    ``"left"`` or ``"right"`` is measured at its own wall. Slicing ``y = 0``
    unconditionally sampled the far wall for those runs, found no crossings,
    and silently pushed ``resolve_r_zero`` onto its nominal-radius fallback —
    which then propagated into ``L_eff`` and every dimensionless number.
    """
    try:
        plane = np.asarray(rho[:, :, 0, 0, 0], dtype=float)
        row = np.asarray(to_canonical(plane, wall_edge)[:, 0], dtype=float)

        mask = (row < float(rho_mean)).astype(np.int32)
        diff = np.diff(mask)
        # Positional outermost crossings, so a bubble (whose density steps the
        # other way) yields a positive spacing rather than being discarded.
        hits = np.nonzero(np.abs(diff) == 1)[0]
        if hits.size < _MIN_CROSSINGS:
            return None

        idx_left = int(hits[0])
        idx_right = int(hits[-1])
        if idx_left + 1 >= row.size or idx_right + 1 >= row.size:
            return None

        denom_left = row[idx_left + 1] - row[idx_left]
        denom_right = row[idx_right + 1] - row[idx_right]
        if abs(denom_left) <= _MIN_CROSSING_SLOPE or abs(denom_right) <= _MIN_CROSSING_SLOPE:
            return None

        x_left = idx_left + ((rho_mean - row[idx_left]) / denom_left)
        x_right = idx_right + ((rho_mean - row[idx_right]) / denom_right)
        length = float(x_right - x_left)
        if length > 0.0:
            return length
        return None  # noqa: TRY300
    except (IndexError, TypeError, ValueError):
        return None


def _get_contact_line_length_from_file(config: SimulationConfig) -> float | None:
    """Load rho from NPZ and estimate setup contact-line spacing for init_from_file."""
    field = load_init_field(config)
    if field is None:
        return None
    return _contact_line_length_from_rho(field.rho, field.rho_mean, resolve_wetting_edge(config))


def _get_setup_droplet_area(config: SimulationConfig) -> float | None:
    """Analytic droplet area from init geometry: circle clipped by the nearest wall."""
    init = config.initialisation
    if not init or not isinstance(init, dict):
        return None
    try:
        centres = init.get("centres", [])
        radii = init.get("radii", [])
        if not centres or not radii:
            return None

        nx = float(config.grid_shape[0])
        ny = float(config.grid_shape[1])

        fx, fy = float(centres[0][0]), float(centres[0][1])
        r = float(radii[0]) * min(nx, ny)

        dist_x = min(fx * nx, (1.0 - fx) * nx)
        dist_y = min(fy * ny, (1.0 - fy) * ny)
        wall_dist = min(dist_x, dist_y)

        area = math.pi * r**2
        if wall_dist < r:
            # Subtract the circular segment cut off by the nearest wall.
            area -= r**2 * math.acos(wall_dist / r) - wall_dist * math.sqrt(r**2 - wall_dist**2)
        if area > 0.0:
            return area
    except (IndexError, ValueError, TypeError):
        pass
    return None


def inclusion_mask_from_rho(
    rho: np.ndarray,
    rho_mean: float,
    config: SimulationConfig | None = None,
) -> np.ndarray | None:
    """Boolean ``(nx, ny)`` mask of the inclusion in the z=0 plane.

    The 5-D adapter over
    :func:`~src.simulation_io.analysis.droplet_metrics._snapshot.inclusion_mask_2d`,
    which owns the rule itself: this layer only slices the plane, resolves the
    phase when *config* is given
    (:func:`~src.simulation_io.analysis.droplet_metrics._inclusion.resolve_dispersed_phase`:
    the configured phase, else the plane's mean density against *rho_mean*), and
    turns "no inclusion" into ``None``. Without *config* the minority phase is used. Deliberately not a second copy of
    the rule — a run whose ``L_eff`` is measured one way and whose per-snapshot
    metrics are measured the other is exactly the bubble-run bug this selects
    against.

    Returns ``None`` when the field cannot be sliced or neither phase is
    present. The import is deferred because ``droplet_metrics._scales`` imports
    back into this module, so neither may reach the other at module load.
    """
    from src.simulation_io.analysis.droplet_metrics._inclusion import resolve_dispersed_phase
    from src.simulation_io.analysis.droplet_metrics._snapshot import inclusion_mask_2d

    try:
        plane = np.asarray(rho[:, :, 0, 0, 0], dtype=float)
    except (IndexError, TypeError, ValueError):
        return None
    phase = None if config is None else resolve_dispersed_phase(config, plane, rho_mean)
    mask = inclusion_mask_2d(plane, rho_mean, phase)
    return mask if np.any(mask) else None


def _inclusion_area_from_rho(
    rho: np.ndarray,
    rho_mean: float,
    config: SimulationConfig | None = None,
) -> float | None:
    """Inclusion area in the z=0 plane, as the cell count of :func:`inclusion_mask_from_rho`."""
    mask = inclusion_mask_from_rho(rho, rho_mean, config)
    return None if mask is None else float(np.count_nonzero(mask))


def init_field_missing(config: SimulationConfig) -> bool:
    """Whether the run starts from an init field that cannot be read here.

    Typically a run copied off the cluster, whose ``init_dir`` names a ``/scratch``
    path. Its inclusion area is then unknown, and the box width is no stand-in for it.
    """
    return config.init_type == "init_from_file" and load_init_field(config) is None


def _get_droplet_area(config: SimulationConfig) -> tuple[float, str] | None:
    """Return ``(area, source)`` for the setup droplet, or None when unavailable."""
    if config.init_type == "init_from_file":
        field = load_init_field(config)
        area = _inclusion_area_from_rho(field.rho, field.rho_mean, config) if field is not None else None
        return (area, "init_from_file") if area is not None else None

    area = _get_setup_droplet_area(config)
    return (area, "init geometry") if area is not None else None


#: Halvings of the contact-angle bracket in :func:`_cap_radius`; far below float resolution.
_CAP_BISECTIONS = 80


def _cap_radius(area: float, base: float) -> float:
    """Radius of the circular cap with *area* standing on a chord of length *base*.

    A cap of radius ``R`` and contact angle ``theta`` (through the cap) has area
    ``R^2 (theta - sin(theta) cos(theta))`` and base ``2 R sin(theta)``, so
    ``area / base^2`` rises monotonically with ``theta`` from 0 to infinity and
    fixes it.
    """
    target = area / base**2
    low, high = 0.0, math.pi
    for _ in range(_CAP_BISECTIONS):
        theta = 0.5 * (low + high)
        ratio = (theta - math.sin(theta) * math.cos(theta)) / (4.0 * math.sin(theta) ** 2)
        low, high = (theta, high) if ratio < target else (low, theta)
    return base / (2.0 * math.sin(0.5 * (low + high)))


def _resolve_curvature_radius(config: SimulationConfig) -> float | None:
    """Signed radius of curvature of the inclusion's interface, or ``None``.

    From the inclusion's area and, when it sits on a wall, the distance between
    its contact lines: a circular cap through both (:func:`_cap_radius`). A free
    inclusion is the circle of its area. The same area and contact lines the
    Bond number and the critical inclination are built from.

    Signed as the Kelvin equation is usually written: positive for a convex
    liquid surface (a droplet), negative for a concave one (a bubble). ``None``
    without an inclusion or when the phase is unknown: the config does not name it
    and there is no init field to measure it on (:func:`_dispersed_phase_or_measured`).
    """
    resolved = _get_droplet_area(config)
    phase = _dispersed_phase_or_measured(config)
    if resolved is None or phase is None:
        return None
    area, _source = resolved
    base = _get_setup_contact_line_length(config)
    radius = math.sqrt(area / math.pi) if base is None or base <= 0.0 else _cap_radius(area, base)
    return radius if phase == DispersedPhase.LIQUID else -radius


def _dispersed_phase_or_measured(config: SimulationConfig) -> DispersedPhase | None:
    """The configured dispersed phase, else the init field's mean-density verdict, else ``None``."""
    phase = dispersed_phase(config)
    if phase is not None or config.init_type != "init_from_file":
        return phase
    field = load_init_field(config)
    if field is None:
        return None
    from src.simulation_io.analysis.droplet_metrics._inclusion import phase_from_mean_density

    return phase_from_mean_density(np.asarray(field.rho[:, :, 0, 0, 0], dtype=float), field.rho_mean)


def _resolve_coexistence(config: SimulationConfig) -> tuple[float, float] | None:
    """The coexistence pair ``(rho_v, rho_l)`` of the run's fluid, or ``None`` for a single phase.

    The Maxwell pair when the EOS has a coexistence solver, else the configured
    densities, which are then the EOS's own (the double-well's wells).
    """
    params = multiphase_params(config)
    if params is None:
        return None
    return coexistence_densities(params.eos, params._asdict()) or (float(params.rho_v), float(params.rho_l))


def _gravity_section(config: SimulationConfig) -> dict[str, Any] | None:
    """The run's gravity force section; ``SimulationConfig`` allows at most one."""
    return next((params for name, params in config.forces.items() if name.startswith("gravity")), None)


def _resolve_gravity_value(config: SimulationConfig) -> float | None:
    """Resolve gravity from config.g or known force dictionaries."""
    params = multiphase_params(config)
    if params is not None and params.g is not None:
        return float(params.g)
    section = _gravity_section(config)
    return None if section is None else float(section["force_g"])


def _resolve_gravity_inclination(config: SimulationConfig) -> float:
    """Return inclination_angle_deg from the active force config, or 0.0."""
    section = _gravity_section(config)
    return 0.0 if section is None else float(section["inclination_angle_deg"])


def _derive_multiphase_parameters(config: SimulationConfig) -> tuple[float, float] | None:
    """Return ``(delta_rho_phases, gamma)`` from the EOS's own closed-form surface tension.

    ``gamma`` comes from the ``"surface_tension"`` registry kind, so an EOS
    that has no closed form returns ``None`` here simply by not being
    registered — that absence is what used to be spelled out as a list of EOS
    names in this module. ``None`` likewise for a non-multiphase run, or when
    the interface width cannot define an interface.
    """
    params = multiphase_params(config)
    if params is None:
        return None

    gamma = analytical_surface_tension(params)
    if gamma is None:
        return None
    return float(params.rho_l) - float(params.rho_v), gamma


def _resolve_surface_tension(config: SimulationConfig) -> tuple[float, float, str] | None:
    """Return ``(drho, gamma, source)`` preferring a measured value.

    ``source`` is "measured" or "analytical". Returns ``None`` when no value is
    available (e.g. a calibration-only EOS that has not been measured yet).

    The ``drho`` returned here is the *prescribed* contrast, and belongs only
    to the EOS's closed form (for the double well, ``gamma = 2/3 (kappa/W)
    drho^2``). The buoyancy contrast in Bo/Ar/Re comes from
    :func:`_resolve_buoyancy_delta_rho` instead.
    """
    params = multiphase_params(config)
    if params is None:
        return None
    drho = float(params.rho_l) - float(params.rho_v)

    from src.simulation_io.analysis.surface_tension import cached_surface_tension

    measured = cached_surface_tension(config)
    if measured is not None:
        return drho, measured, "measured"
    derived = _derive_multiphase_parameters(config)
    if derived is None:
        return None
    return derived[0], derived[1], "analytical"


def _resolve_buoyancy_delta_rho(config: SimulationConfig) -> tuple[float, str] | None:
    """Return ``(drho, source)`` for buoyancy, measured off the init field when there is one.

    Deliberately separate from the ``drho`` :func:`_resolve_surface_tension`
    returns. That one feeds the closed form ``gamma = 2/3 (kappa/W) drho^2``,
    which is derived for the *prescribed* double-well and is computed from the
    same prescribed densities in ``droplet_metrics/_scales.py``; measuring it
    there would diverge the two. The buoyancy contrast in Bo/Ar/Re is a property
    of the field, so it is measured wherever a field exists.
    """
    if config.init_type == "init_from_file":
        field = load_init_field(config)
        if field is not None:
            return field.drho, "measured"
    params = multiphase_params(config)
    return None if params is None else (float(params.rho_l) - float(params.rho_v), "config")


def _resolve_bulk_pressure(config: SimulationConfig) -> Callable[[np.ndarray], np.ndarray] | None:
    """The EOS bulk pressure ``p_0(rho)``, or ``None`` when this EOS has none.

    Membership of the ``"pressure"`` registry kind *is* the capability check,
    rather than a hand-kept list of EOS names. It is the same ``p_0`` the
    multiphase macroscopic operator reports as a run's ``pressure`` field. Importing
    :func:`build_pressure_fn` above performs the registration side-effect import
    that query needs.
    """
    params = multiphase_params(config)
    if params is None or params.eos not in get_operator_names("pressure"):
        return None
    import jax
    import jax.numpy as jnp

    pressure_fn = build_pressure_fn(params)

    def bulk_pressure(rho: np.ndarray) -> np.ndarray:
        # The hydrostatic-load number differentiates p_0 numerically, so the
        # sample must stay float64 whatever the process-wide x64 setting.
        with jax.enable_x64(True):
            return np.asarray(pressure_fn(jnp.asarray(rho)))

    return bulk_pressure


def _resolve_length_for_dimensionless_numbers(config: SimulationConfig) -> tuple[float, str]:
    """Resolve shared length scale and annotation for Oh/Bo rows.

    Uses the dispersed phase length scale L_eff = sqrt(Area) from the setup
    dispersed phase area, falling back to grid_x when no dispersed area can be resolved.
    A caller that reports a number from it checks :func:`init_field_missing` first.
    """
    dispersed_phase_resolved = _get_droplet_area(config)
    if dispersed_phase_resolved is not None:
        area, source = dispersed_phase_resolved
        l_eff = math.sqrt(area)
        return l_eff, f"L_eff={l_eff:.4g} (sqrt(A), {source})"

    length = float(config.grid_shape[0])
    return length, f"L={length} (grid_x)"


# ---------------------------------------------------------------------------
# Dimensionless numbers
# ---------------------------------------------------------------------------
#
# The numbers themselves live one-per-file under ``numbers/`` and self-register
# under registry kind ``dimensionless``. Nothing below names a specific number:
# this section resolves the inputs they share, evaluates whatever is registered,
# and renders the results. Adding a number is adding a file.


def _resolve_electric(config: SimulationConfig) -> tuple[float | None, float | None]:
    """The plate voltage difference and the permittivity of the continuous phase, or ``None``s.

    ``None`` without an ``[electric_force]`` section. The config fills both plate voltages and,
    in a multiphase run, requires both permittivities. A liquid inclusion sits in vapour; any
    other (a bubble, or an unknown phase) sits in liquid.
    """
    section = config.forces.get("electric_force")
    if section is None:
        return None, None
    delta_voltage = abs(float(section["voltage_top"]) - float(section["voltage_bottom"]))
    outer = "permittivity_vapour" if dispersed_phase(config) is DispersedPhase.LIQUID else "permittivity_liquid"
    return delta_voltage, float(section[outer])


def resolve_dimensionless_inputs(config: SimulationConfig) -> DimensionlessInputs | None:
    """Resolve everything the registered dimensionless numbers are built from."""
    resolved = _resolve_surface_tension(config)
    if resolved is None:
        return None
    _drho_config, gamma, gamma_source = resolved

    buoyancy = _resolve_buoyancy_delta_rho(config)
    params = multiphase_params(config)
    if buoyancy is None or params is None:
        return None
    drho, drho_source = buoyancy

    length, length_label = _resolve_length_for_dimensionless_numbers(config)
    g_val = _resolve_gravity_value(config)

    delta_voltage, epsilon_ext = _resolve_electric(config)

    return DimensionlessInputs(
        gamma=gamma,
        gamma_source=gamma_source,
        drho=drho,
        drho_source=drho_source,
        length=length,
        length_label=length_label,
        nu=_nu(float(config.tau)),
        rho_l=float(params.rho_l),
        g=g_val,
        angle_deg=None if g_val is None else _resolve_gravity_inclination(config),
        domain=(float(config.grid_shape[0]), float(config.grid_shape[1])),
        pressure=_resolve_bulk_pressure(config),
        curvature_radius=_resolve_curvature_radius(config),
        coexistence=_resolve_coexistence(config),
        delta_voltage=delta_voltage,
        epsilon_ext=epsilon_ext,
        length_resolved=not init_field_missing(config),
    )


def _dimensionless_entries() -> list[OperatorEntry]:
    """Registered dimensionless numbers, in display order.

    Sorted by the ``order`` metadata, not by registration order: the latter is
    module import order, which would silently reshuffle ``physical_parameters.txt``
    the moment a file is added to ``numbers/``.
    """
    entries = get_operators("dimensionless").values()
    return sorted(entries, key=lambda entry: (_meta_of(entry).get("order", 0), entry.name))


def _meta_of(entry: OperatorEntry) -> dict[str, object]:
    """The entry's metadata, never ``None``."""
    return entry.metadata or {}


def dimensionless_keys() -> tuple[str, ...]:
    """Every registered dimensionless number's key, in display order."""
    return tuple(entry.name for entry in _dimensionless_entries())


def dimensionless_label(key: str) -> str:
    r"""The mathtext label for *key*, e.g. ``r"$\mathrm{Oh}$"``.

    Falls back to the key itself, so a number registered without a label still
    plots rather than crashing an axis.
    """
    entry = get_operators("dimensionless").get(key)
    if entry is None:
        msg = f"unknown dimensionless number: {key!r}"
        raise KeyError(msg)
    return str(_meta_of(entry).get("label", key))


def _number_operator(entry: OperatorEntry) -> DimensionlessNumberOperator:
    """The registered number of *entry*, typed by its contract."""
    return entry.target


def _evaluate_dimensionless(inputs: DimensionlessInputs) -> dict[str, float | None]:
    """Call every registered number, recording a failure as an unresolved value.

    A number that raises must not take down the overview file that is written at
    the start of every run, so the whole set is best-effort. Without a resolved
    length, only the numbers that declare ``annotates_scale=False`` are evaluated.
    """
    values: dict[str, float | None] = {}
    for entry in _dimensionless_entries():
        if not inputs.length_resolved and _meta_of(entry).get("annotates_scale", True):
            values[entry.name] = None
            continue
        operator = _number_operator(entry)
        try:
            values[entry.name] = operator(inputs)
        except (ArithmeticError, TypeError, ValueError):
            values[entry.name] = None
    return values


@dataclass(frozen=True)
class DimensionlessNumbers:
    """Every registered dimensionless number for one config, keyed by name.

    Registry-shaped rather than one field per number: adding a file under
    ``numbers/`` adds a key here, and every consumer -- legend labels, regime-map
    axes, the overview file -- reads by key. An unresolvable number is present
    with value ``None`` rather than absent.

    ``inclination_deg`` is not itself dimensionless; it rides along because it is
    what decides whether ``bo`` or ``bo_parallel`` is the Bond number worth
    reporting for a run, and re-deriving it from the config would duplicate the
    force-dict precedence in :func:`_resolve_gravity_inclination`.
    """

    values: Mapping[str, float | None] = field(default_factory=dict)
    inclination_deg: float | None = None

    def get(self, key: str) -> float | None:
        """The value of *key*, or ``None`` when unregistered or unresolvable."""
        return self.values.get(key)


def compute_dimensionless_numbers(config: SimulationConfig) -> DimensionlessNumbers:
    """Every registered dimensionless number for one config; never raises.

    Returns an empty set of values when the shared inputs cannot be resolved at
    all (see :func:`resolve_dimensionless_inputs`).
    """
    inputs = resolve_dimensionless_inputs(config)
    return DimensionlessNumbers() if inputs is None else dimensionless_for_inputs(inputs)


def dimensionless_for_inputs(inputs: DimensionlessInputs) -> DimensionlessNumbers:
    """Every registered number for inputs that are already resolved.

    The seam for callers that need a number over a *varied* input -- the
    length-scale figure recomputes Bo per panel from that panel's own area and
    density contrast. Going through the registry here rather than calling a
    number's formula directly is what keeps such a figure honest: it reports the
    same quantity, resolved the same way, as ``physical_parameters.txt``.
    """
    return DimensionlessNumbers(values=_evaluate_dimensionless(inputs), inclination_deg=inputs.angle_deg)


def _dimensionless_rows(config: SimulationConfig) -> list[str]:
    """One overview row per resolvable dimensionless number, in display order."""
    inputs = resolve_dimensionless_inputs(config)
    if inputs is None:
        return []
    values = _evaluate_dimensionless(inputs)
    rows: list[str] = []
    for entry in _dimensionless_entries():
        value = values.get(entry.name)
        if value is None:
            continue
        meta = _meta_of(entry)
        # Only the gravity-driven numbers use the buoyancy contrast, so only
        # they annotate its provenance -- and a number built from neither the
        # inclusion length nor the contrast declares ``annotates_scale=False``
        # rather than claim a provenance it never read.
        note = str(meta.get("formula", ""))
        if meta.get("annotates_scale", True):
            scale_label = (
                f"{inputs.length_label}, Δρ {inputs.drho_source}" if meta.get("needs_gravity") else inputs.length_label
            )
            note = f"{note}, {scale_label}"
        rows.append(_row(str(meta.get("row_label", entry.name)), f"{value:.6g}  [{note}]"))
    return rows


#: The smallest Kelvin vapour-pressure shift, in magnitude, at which a run has been
#: lost: R070 of the 2026-10-17 set (-0.34 to -0.36 over its run; every smaller
#: bubble is further out), whose vapour went to a two-cell mode once the bubble
#: moved. Provisional: the Phase 0 pilots near -0.2
#: (``.claude/plan/261105_bubble_fix_db``) decide where the limit is.
_KELVIN_SHIFT_WARNING = 0.34


def _curved_coexistence_rows(config: SimulationConfig) -> list[str]:
    """The coexistence densities of the curved interface, and a warning when they are far off.

    The first-order shift is the ``kelvin_shift`` number. This row is the same
    equilibrium without its approximations: equal chemical potential with the
    Laplace pressure across the interface, solved on the run's own EOS. Printed
    for an EOS with a coexistence solver, a resolved surface tension and a signed
    radius of curvature. It is what a closed run relaxes to, beside the Maxwell
    pair it was configured near.
    """
    inputs = resolve_dimensionless_inputs(config)
    params = multiphase_params(config)
    if inputs is None or params is None or inputs.curvature_radius is None:
        return []
    radius = inputs.curvature_radius
    phase = DispersedPhase.LIQUID if radius > 0.0 else DispersedPhase.VAPOUR
    pair = curved_coexistence_densities(
        params.eos, params._asdict(), sigma=inputs.gamma, radius=abs(radius), dispersed=phase
    )
    if pair is None:
        return []
    rho_v, rho_l = pair
    surface = "convex: droplet" if radius > 0.0 else "concave: bubble"
    rows = [
        _row(
            "Coexistence (curved):",
            f"rho_v = {rho_v:.6g}, rho_l = {rho_l:.6g}, rho_l/rho_v = {rho_l / rho_v:.4g}"
            f"  [r = {radius:.4g}, {surface}]",
        )
    ]
    shift = _evaluate_dimensionless(inputs).get("kelvin_shift")
    if shift is not None and abs(shift) >= _KELVIN_SHIFT_WARNING:
        rows.append(
            _row(
                "",
                f"WARNING: the vapour pressure is shifted by {shift:+.2f} of saturation "
                f"(|shift| >= {_KELVIN_SHIFT_WARNING}); moving bubbles this far from saturation lost their "
                "vapour to a two-cell mode. A larger radius or a higher T_r reduces it.",
            )
        )
    return rows


_CRITICAL_ANGLE_LABEL = "Critical Inclination Angle: "  # wider than _row's 26-column pad


def _format_critical_inclination_angle_row(config: SimulationConfig, gamma: float) -> str:
    """The inclination at which the pre-step hysteresis window can no longer hold the inclusion.

    In 2D per unit depth the static balance ``drho*g*A*sin(alpha) = gamma*H``, with
    ``H = cos(ca_rec) - cos(ca_adv)``, is exact, so onset is ``Bo_parallel = H``.
    ``A`` and ``drho`` are resolved exactly as the Bond number resolves them, so
    this row and the ``Bo_parallel`` row describe the same inclusion. The drive is
    the *net* buoyancy, hence the density contrast rather than ``rho_l`` —
    identical for a bubble and a droplet.
    """
    g_val = _resolve_gravity_value(config)
    if config.chemical_step is None or g_val is None:
        msg = "[chemical_step] and a gravity force must be set"
        raise RuntimeError(msg)
    ca_adv = math.radians(float(config.chemical_step["ca_advancing_pre_step"]))
    ca_rec = math.radians(float(config.chemical_step["ca_receding_pre_step"]))
    hysteresis = math.cos(ca_rec) - math.cos(ca_adv)

    area_resolved = _get_droplet_area(config)
    drho_resolved = _resolve_buoyancy_delta_rho(config)
    if area_resolved is None or drho_resolved is None:
        return _row(_CRITICAL_ANGLE_LABEL, f"unresolved (no inclusion area or density contrast)  [H={hysteresis:.4g}]")
    area, area_source = area_resolved
    drho, drho_source = drho_resolved

    provenance = f"H={hysteresis:.4g}, A={area:.6g} ({area_source}), Δρ {drho_source}"
    sina = hysteresis * gamma / (g_val * area * drho)
    if not -1.0 <= sina <= 1.0:
        return _row(_CRITICAL_ANGLE_LABEL, f"none, pinned at any inclination  [{provenance}]")
    alpha_deg = math.degrees(math.asin(sina))
    return _row(_CRITICAL_ANGLE_LABEL, f"{alpha_deg:.6g} deg  [arcsin(H*gamma/(Δρ*g*A)), {provenance}]")


def _add_measured_density_rows(lines: list[str], config: SimulationConfig) -> None:
    """Report the densities measured off the init field, when there is one.

    Makes the thresholds the length scale and the buoyancy contrast are built
    from auditable in the file itself, rather than inferred from the config.
    """
    if config.init_type != "init_from_file":
        return
    field = load_init_field(config)
    if field is None:
        return
    lines.append(_row("rho_min / rho_max:", f"{field.rho_min:.6g} / {field.rho_max:.6g}  [measured, init NPZ]"))
    lines.append(_row("rho_mean (threshold):", f"{field.rho_mean:.6g}  [(rho_max+rho_min)/2]"))


def _add_buoyancy_delta_rho_row(lines: list[str], config: SimulationConfig) -> None:
    """Append the Δρ row, making the contrast the buoyancy numbers use auditable.

    Printed whenever it resolves, gravity or not: it is a property of the field,
    and reporting it is what lets a reader check the Bond number against the
    density the run actually has.
    """
    buoyancy = _resolve_buoyancy_delta_rho(config)
    if buoyancy is None:
        return
    drho, drho_source = buoyancy
    note = "measured, rho_max-rho_min" if drho_source == "measured" else "config, rho_l-rho_v"
    lines.append(_row("Δρ (buoyancy contrast):", f"{drho:.6g}  [{note}]"))


def _missing_init_field_rows(config: SimulationConfig) -> list[str]:
    """A warning in place of the numbers a missing init field leaves out."""
    if not init_field_missing(config):
        return []
    return [
        _row(
            "",
            f"WARNING: cannot read the init field {config.init_dir}, so the inclusion area is unknown and "
            "every number built from L = sqrt(A) is left out. If the runs have moved, use "
            "`tud-lbm calibration refresh --data-root DIR RUN_DIR`.",
        )
    ]


def _add_multiphase_section(lines: list[str], config: SimulationConfig) -> None:
    params = multiphase_params(config)
    if params is None:
        return
    lines.extend(
        [
            _section("Multiphase"),
            _row("EOS:", params.eos),
            _row("kappa:", params.kappa),
            _row("rho_liquid:", params.rho_l),
            _row("rho_vapour:", params.rho_v),
        ]
    )
    # The pair the EOS predicts for itself, beside the configured one, so a gap shows.
    if (pair := coexistence_densities(params.eos, params._asdict())) is not None:
        rho_v, rho_l = pair
        lines.append(_row("Maxwell coexistence:", f"rho_v = {rho_v:.6g}, rho_l = {rho_l:.6g}"))
    lines.append(_row("Interface width:", params.interface_width))
    _add_measured_density_rows(lines, config)
    if params.g is not None:
        lines.append(_row("g (gravity):", params.g))

    resolved = _resolve_surface_tension(config)
    if resolved is None:
        if not has_analytical_surface_tension(params.eos):
            lines.append(_row("gamma (surface tension):", "requires Young–Laplace calibration"))
        return
    _drho_config, gamma, source = resolved
    note = "measured, Young–Laplace" if source == "measured" else "2/3(κ/W)(Δρ)²"
    lines.append(_row("gamma (surface tension):", f"{gamma:.6g}  [{note}]"))

    _add_buoyancy_delta_rho_row(lines, config)
    lines.extend(_missing_init_field_rows(config))
    lines.extend(_dimensionless_rows(config))
    lines.extend(_curved_coexistence_rows(config))
    if config.chemical_step is not None and _resolve_gravity_value(config) is not None:
        lines.append(_format_critical_inclination_angle_row(config, gamma))


def _add_key_value_section(lines: list[str], title: str, values: dict | None) -> None:
    if not values:
        return
    lines.append(_section(title))
    for k, v in values.items():
        lines.append(_row(f"{k}:", v))


def _add_forces_section(lines: list[str], config: SimulationConfig) -> None:
    if not config.forces:
        return
    lines.append(_section("Forces"))
    for fname in ("gravity_force", "electric_force", "gravity_masked_force"):
        if fname not in config.forces:
            continue
        lines.append(f"  {fname}:")
        for k, v in config.forces[fname].items():
            lines.append(_row(f"{k}:", v, indent=4))


def build_overview(config: SimulationConfig) -> str:
    """Return the full physical parameter overview as a string."""
    lines: list[str] = []
    sep = "=" * 72

    lines += [
        sep,
        "PHYSICAL PARAMETER OVERVIEW",
        f"Generated : {datetime.now(UTC).strftime('%Y-%m-%d %H:%M:%S UTC')}",
        sep,
    ]

    _add_simulation_section(lines, config)
    _add_grid_section(lines, config)
    _add_collision_section(lines, config)
    _add_multiphase_section(lines, config)
    _add_key_value_section(lines, "Boundary Conditions", config.boundary_conditions)
    _add_key_value_section(lines, "Wetting", config.wetting)
    _add_key_value_section(lines, "Hysteresis", config.hysteresis)
    _add_key_value_section(lines, "Chemical Step", config.chemical_step)
    _add_forces_section(lines, config)

    lines.append("\n" + sep)
    return "\n".join(lines) + "\n"


def write_physical_parameters(config: SimulationConfig, path: str | Path) -> None:
    """Write ``physical_parameters.txt`` to *path*.

    Args:
        config: Validated :class:`~src.config.simulation_config.SimulationConfig`.
        path:   Destination file path (typically ``<run_dir>/physical_parameters.txt``).
    """
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(build_overview(config), encoding="utf-8")
