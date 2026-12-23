"""Per-run droplet metric time series.

``compute_droplet_series`` is the only place in the codebase that reads
``.npz`` snapshots for droplet metrics. Every consumer — the CSV export, the
Ca/theta plots, the contact-angle and contact-line-speed plots, and the regime
map — derives from the :class:`DropletSeries` it returns.
"""

from __future__ import annotations
import math
from collections import OrderedDict
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING
from typing import NamedTuple
import numpy as np
from src.config.initialisation import dispersed_phase
from src.config.multiphase import multiphase_params
from src.config.run_config import DATA_DIRNAME
from src.config.run_config import SNAPSHOT_GLOB
from src.simulation_io.analysis.droplet_metrics._inclusion import travel_sign
from src.simulation_io.analysis.droplet_metrics._scales import MetricScales
from src.simulation_io.analysis.droplet_metrics._scales import inclination_angle_deg
from src.simulation_io.analysis.droplet_metrics._scales import measured_sigma_lg
from src.simulation_io.analysis.droplet_metrics._scales import resolve_scales
from src.simulation_io.analysis.droplet_metrics._snapshot import avg_x_location
from src.simulation_io.analysis.droplet_metrics._snapshot import center_of_mass
from src.simulation_io.analysis.droplet_metrics._snapshot import contact_angles_from_rho
from src.simulation_io.analysis.droplet_metrics._snapshot import contact_lines_from_rho
from src.simulation_io.analysis.droplet_metrics._snapshot import extract_rho_2d
from src.simulation_io.analysis.droplet_metrics._snapshot import extract_velocity_components_2d
from src.simulation_io.analysis.droplet_metrics._snapshot import mean_velocity_in_inclusion
from src.simulation_io.analysis.droplet_metrics._snapshot import optional_contact_metrics
from src.simulation_io.analysis.droplet_metrics._snapshot import parse_timestep
from src.simulation_io.analysis.droplet_metrics._snapshot import parse_timestep_from_path

if TYPE_CHECKING:
    from collections.abc import Sequence
    import pandas as pd
    from src.config import SimulationConfig

#: Column order of ``simulation_data.csv``. Downstream consumers select by
#: name, but the order is pinned so the file stays diffable across runs.
CSV_COLUMNS: tuple[str, ...] = (
    "iteration",
    "normalised_iteration",
    "avg_x_location",
    "avg_x_location_norm",
    "avg_u_x",
    "avg_u_y",
    "cll_left",
    "cll_right",
    "v_left",
    "v_right",
    "v_cm",
    "ca_left",
    "ca_right",
    "cm_x",
    "cm_y",
    "Ca",
    "Ca_cll_left",
    "Ca_cll_right",
    "Ca_cm",
    "Ca_norm",
    "Re",
    # Appended after the historical 21. Consumers select by name, so appending
    # is safe; reordering would not be.
    "sigma_lg",
    "sigma_lg_source",
    "Ca_analytical",
    "We",
    "L",
    "L_over_Omega",
    # Appended for bubbles: the inclusion's phase, its travel direction along x
    # (+1 / -1), and the contact lines relabelled by that direction.
    "dispersed_phase",
    "travel_direction",
    "avg_x_travel_norm",
    "Ca_cll_leading",
    "Ca_cll_trailing",
    "ca_leading",
    "ca_trailing",
    # The inclusion's speed from its area centroid, for a bubble whose interior
    # fluid does not move with it (see :func:`motion_ca_column`).
    "Ca_kinematic",
    # The time axis of the comparison plots.
    "viscous_capillary_time",
    # The paper's position axis: travel-frame centroid over R_0 = sqrt(Omega_D).
    "avg_x_travel_area_norm",
)

#: Contact angles at or beyond these bounds (degrees) are a detached line, not a measurement.
_THETA_VALID = (0.5, 179.5)
#: The wall's first and last cell faces sit half a cell outside its first and last cell centres.
_HALF_CELL = 0.5


def motion_ca_column(frame: pd.DataFrame) -> str:
    """The CSV column whose capillary number is the inclusion's speed.

    ``Ca`` is built on the mean fluid velocity inside the inclusion. For a droplet
    that is its speed (within 3% on ``var_inc_inc_40``). For a bubble it is not:
    the vapour inside does not move with the bubble, and on
    ``2026-11-24/var_tau/04-26-04_s2b_b0_baseline`` it was 5.7x below the speed
    of the area centroid. A vapour inclusion therefore uses ``Ca_kinematic``; a
    liquid one, and a CSV written before that column, ``Ca``.
    """
    if "Ca_kinematic" in frame.columns and "dispersed_phase" in frame.columns:
        phases = set(frame["dispersed_phase"].dropna().astype(str))
        if phases == {"vapour"}:
            return "Ca_kinematic"
    return "Ca"


def backward_diff(values: np.ndarray, iterations: np.ndarray, fallback_interval: int) -> np.ndarray:
    """Backward difference of *values* with respect to *iterations*.

    Divides by the **actual** gap between consecutive samples rather than the
    nominal save interval. The two differ whenever a run was resumed, used a
    ``skip_interval``, or had snapshots pruned — in which case a fixed-interval
    difference over-reports the rate by the ratio of the gaps.

    The leading element is 0.0 (no earlier sample), as are any samples sharing
    an iteration with their predecessor.
    """
    vals = np.asarray(values, dtype=float)
    iters = np.asarray(iterations, dtype=float)
    if vals.size == 0:
        return np.zeros_like(vals)

    deltas = np.diff(vals, prepend=vals[0])
    gaps = np.diff(iters, prepend=iters[0] - max(fallback_interval, 1))
    return np.divide(deltas, gaps, out=np.zeros_like(deltas), where=gaps > 0)


@dataclass(frozen=True)
class DropletSeries:
    """Per-snapshot droplet metrics for one run, ordered by timestep.

    Naming: ``theta_*`` are contact ANGLES in degrees — stored in the ``.npz``
    files under the keys ``ca_left``/``ca_right``, and written to the CSV under
    those same historical names. Every ``ca*`` property on this class is a
    capillary NUMBER. See :meth:`to_dataframe` for the rename.

    Frames: positions (``cll_*``, ``cm_*``, ``avg_x_location``) and the raw
    inclusion velocity ``avg_u_x``/``avg_u_y`` are in the lab frame. Every derived
    speed and capillary or Reynolds number is in the *travel frame*: multiplied by
    :attr:`travel` (``+1`` toward ``+x``, ``-1`` toward ``-x``), so positive is
    forward for a droplet and for a bubble, which travels the other way. A real
    backward motion stays negative. ``left``/``right`` are positional;
    ``leading``/``trailing`` follow :attr:`travel`.
    """

    iteration: np.ndarray
    avg_u_x: np.ndarray
    avg_u_y: np.ndarray
    avg_x_location: np.ndarray
    cll_left: np.ndarray
    cll_right: np.ndarray
    theta_left: np.ndarray
    theta_right: np.ndarray
    cm_x: np.ndarray
    cm_y: np.ndarray
    scales: MetricScales
    #: ``+1`` when the inclusion travels toward ``+x``, ``-1`` toward ``-x``
    #: (:func:`~src.simulation_io.analysis.droplet_metrics._inclusion.travel_sign`).
    travel: float = 1.0

    def __len__(self) -> int:
        """Number of snapshots in the series."""
        return int(self.iteration.size)

    @cached_property
    def normalised_iteration(self) -> np.ndarray:
        """Iteration mapped onto ``[0, 1]``; all zeros when the run has no span."""
        it = self.iteration.astype(float)
        span = it.max() - it.min() if it.size else 0.0
        if span <= 0:
            return np.zeros_like(it)
        return (it - it.min()) / span

    @cached_property
    def viscous_capillary_time(self) -> np.ndarray:
        """``T = (t - t_0) gamma / (eta R_0)``, with ``t_0`` the first snapshot and ``R_0 = sqrt(Omega_D)``.

        The manuscript's time, as the model comparison uses it. Independent of the
        run length, unlike :attr:`normalised_iteration`. ``R_0`` is the length
        behind ``Oh`` and ``Bo``, not the half contact length that
        :attr:`avg_x_location_norm` divides by. NaN without a surface tension,
        viscosity or area.
        """
        scales = self.scales
        it = self.iteration.astype(float)
        denominator = scales.rho_l * scales.nu * math.sqrt(scales.omega)
        if not scales.sigma_primary or denominator <= 0.0:
            return np.full_like(it, np.nan)
        return (it - it.min(initial=np.inf)) * scales.sigma_primary / denominator

    @cached_property
    def avg_x_location_norm(self) -> np.ndarray:
        """Average x-position over half the initial base length (``r_zero``), labelled ``X_CM/b_0``.

        Not the ``R_0 = sqrt(Omega_D)`` of ``Oh``, ``Bo`` and ``T``: that is
        :attr:`avg_x_travel_area_norm`.
        """
        if self.scales.r_zero <= 0:
            return np.zeros_like(self.avg_x_location)
        return self.avg_x_location / self.scales.r_zero

    @cached_property
    def avg_x_travel_norm(self) -> np.ndarray:
        """:attr:`avg_x_location_norm` along the travel direction.

        The distance travelled past the offset (the chemical step, else the domain
        centre): negative before it, positive after, for a droplet and a bubble alike.
        """
        return self.travel * self.avg_x_location_norm

    @cached_property
    def avg_x_travel_area_norm(self) -> np.ndarray:
        """``X_CM/R_0``: the travel-frame centroid position over ``R_0 = sqrt(Omega_D)``.

        The length behind ``Oh``, ``Bo`` and :attr:`viscous_capillary_time`, so the paper's
        position and time share one scale. NaN without an inclusion area.
        """
        if self.scales.omega <= 0.0:
            return np.full(self.avg_x_location.shape, np.nan)
        return self.travel * self.avg_x_location / math.sqrt(self.scales.omega)

    @cached_property
    def leading_is_right(self) -> bool:
        """Whether the right (higher-``x``) contact line leads."""
        return self.travel > 0.0

    def _forward_rate(self, values: np.ndarray) -> np.ndarray:
        """Travel-frame backward difference of a lab-frame position series."""
        return self.travel * backward_diff(values, self.iteration, self.scales.save_interval)

    @cached_property
    def v_left(self) -> np.ndarray:
        """Left contact-line velocity, travel frame."""
        return self._forward_rate(self.cll_left)

    @cached_property
    def v_right(self) -> np.ndarray:
        """Right contact-line velocity, travel frame."""
        return self._forward_rate(self.cll_right)

    @cached_property
    def v_cm(self) -> np.ndarray:
        """Centre-of-mass velocity in x, travel frame."""
        return self._forward_rate(self.cm_x)

    @cached_property
    def v_kinematic(self) -> np.ndarray:
        """Speed of the inclusion's area centroid (``avg_x_location``), travel frame."""
        return self._forward_rate(self.avg_x_location)

    @cached_property
    def ca_kinematic(self) -> np.ndarray:
        """Capillary number of :attr:`v_kinematic`: the inclusion's own speed (:func:`motion_ca_column`)."""
        return self._capillary(self.v_kinematic, self.scales.sigma_primary)

    @cached_property
    def forward_u_x(self) -> np.ndarray:
        """The inclusion's mean x-velocity in the travel frame."""
        return self.travel * self.avg_u_x

    def _capillary(self, velocity: np.ndarray, sigma: float | None) -> np.ndarray:
        """``Ca = v * nu / sigma``, all zeros when *sigma* is unavailable."""
        if not sigma:
            return np.zeros_like(velocity)
        return (velocity * self.scales.nu) / sigma

    @cached_property
    def ca(self) -> np.ndarray:
        """Capillary number from the inclusion's mean velocity, using the primary sigma.

        The inclusion, not the liquid: for a bubble run the two are opposite
        phases, so averaging over the liquid would report the ambient.
        """
        return self._capillary(self.forward_u_x, self.scales.sigma_primary)

    @cached_property
    def ca_analytical(self) -> np.ndarray:
        """:attr:`ca` forced onto the closed-form sigma, for comparison.

        Equals :attr:`ca` unless the run carries a measured calibration.
        """
        return self._capillary(self.forward_u_x, self.scales.sigma_analytical)

    @cached_property
    def ca_cll_left(self) -> np.ndarray:
        """Capillary number of the left contact line, travel frame."""
        return self._capillary(self.v_left, self.scales.sigma_primary)

    @cached_property
    def ca_cll_right(self) -> np.ndarray:
        """Capillary number of the right contact line, travel frame."""
        return self._capillary(self.v_right, self.scales.sigma_primary)

    @cached_property
    def ca_cm(self) -> np.ndarray:
        """Capillary number of the centre of mass."""
        return self._capillary(self.v_cm, self.scales.sigma_primary)

    @cached_property
    def ca_cll_leading(self) -> np.ndarray:
        """Capillary number of the leading contact line."""
        return self.ca_cll_right if self.leading_is_right else self.ca_cll_left

    @cached_property
    def ca_cll_trailing(self) -> np.ndarray:
        """Capillary number of the trailing contact line."""
        return self.ca_cll_left if self.leading_is_right else self.ca_cll_right

    @cached_property
    def theta_leading(self) -> np.ndarray:
        """Contact angle (degrees) of the leading contact line."""
        return self.theta_right if self.leading_is_right else self.theta_left

    @cached_property
    def theta_trailing(self) -> np.ndarray:
        """Contact angle (degrees) of the trailing contact line."""
        return self.theta_left if self.leading_is_right else self.theta_right

    @cached_property
    def cll_leading(self) -> np.ndarray:
        """Lab-frame position of the leading contact line."""
        return self.cll_right if self.leading_is_right else self.cll_left

    @cached_property
    def cll_trailing(self) -> np.ndarray:
        """Lab-frame position of the trailing contact line."""
        return self.cll_left if self.leading_is_right else self.cll_right

    @cached_property
    def ca_norm(self) -> np.ndarray:
        """Capillary number normalised by ``|sin|`` of the gravity inclination, when inclined.

        The magnitude only: :attr:`ca` is already in the travel frame, so a
        negative inclination must not flip it back.
        """
        import math

        sin_incl = abs(math.sin(math.radians(self.scales.incl_deg)))
        if sin_incl > 0.0:
            return self.ca / sin_incl
        return self.ca

    @cached_property
    def re(self) -> np.ndarray:
        """Reynolds number based on the initial droplet diameter."""
        return (self.forward_u_x * (2.0 * self.scales.r_zero)) / self.scales.nu

    @cached_property
    def we(self) -> np.ndarray:
        """Weber number ``rho_l * u^2 * 2R_0 / sigma``, on the length and velocity of :attr:`re`.

        Built on the liquid density and the primary sigma; all zeros when no
        sigma is available, as for :attr:`ca`.
        """
        sigma = self.scales.sigma_primary
        if not sigma:
            return np.zeros_like(self.avg_u_x)
        return (self.scales.rho_l * self.avg_u_x**2 * (2.0 * self.scales.r_zero)) / sigma

    @cached_property
    def contact_length(self) -> np.ndarray:
        """Wetted length ``|cll_right - cll_left|`` in lattice units."""
        return np.abs(self.cll_right - self.cll_left)

    @cached_property
    def contact_length_norm(self) -> np.ndarray:
        """:attr:`contact_length` over the initial droplet area ``Omega_D``."""
        return self.contact_length / self.scales.omega

    def to_dataframe(self) -> pd.DataFrame:
        """Serialise to the ``simulation_data.csv`` column layout.

        The ``theta_left``/``theta_right`` contact angles are written under the
        historical column names ``ca_left``/``ca_right``. Those columns hold
        DEGREES, not capillary numbers, despite the ``ca`` prefix.
        """
        import pandas as pd

        return pd.DataFrame(
            {
                "iteration": self.iteration,
                "normalised_iteration": self.normalised_iteration,
                "avg_x_location": self.avg_x_location,
                "avg_x_location_norm": self.avg_x_location_norm,
                "avg_u_x": self.avg_u_x,
                "avg_u_y": self.avg_u_y,
                "cll_left": self.cll_left,
                "cll_right": self.cll_right,
                "v_left": self.v_left,
                "v_right": self.v_right,
                "v_cm": self.v_cm,
                # Historical names: these are contact ANGLES in degrees.
                "ca_left": self.theta_left,
                "ca_right": self.theta_right,
                "cm_x": self.cm_x,
                "cm_y": self.cm_y,
                "Ca": self.ca,
                "Ca_cll_left": self.ca_cll_left,
                "Ca_cll_right": self.ca_cll_right,
                "Ca_cm": self.ca_cm,
                "Ca_norm": self.ca_norm,
                "Re": self.re,
                "sigma_lg": self.scales.sigma_primary,
                "sigma_lg_source": self.scales.sigma_source,
                "Ca_analytical": self.ca_analytical,
                "We": self.we,
                "L": self.contact_length,
                "L_over_Omega": self.contact_length_norm,
                "dispersed_phase": str(self.scales.dispersed),
                "travel_direction": self.travel,
                "avg_x_travel_norm": self.avg_x_travel_norm,
                "Ca_cll_leading": self.ca_cll_leading,
                "Ca_cll_trailing": self.ca_cll_trailing,
                # Historical prefix: these are contact ANGLES in degrees.
                "ca_leading": self.theta_leading,
                "ca_trailing": self.theta_trailing,
                "Ca_kinematic": self.ca_kinematic,
                "viscous_capillary_time": self.viscous_capillary_time,
                "avg_x_travel_area_norm": self.avg_x_travel_area_norm,
            },
            columns=list(CSV_COLUMNS),
        )


#: Per-snapshot metric memo. Animation builds a figure per frame from a growing
#: prefix of the run's snapshots, so every frame re-derives all preceding ones —
#: without this, a run of N snapshots costs N(N+1)/2 reads instead of N. Entries
#: are 9-float tuples, so the cache holds a long run for negligible memory.
_MAX_CACHED_SNAPSHOTS = 4096
_SnapshotKey = tuple[str, int, int, MetricScales]
_SnapshotMetrics = tuple[float, float, float, float, float, float, float, float, float]
_SNAPSHOT_CACHE: OrderedDict[_SnapshotKey, _SnapshotMetrics | None] = OrderedDict()


class _SnapshotArrays(NamedTuple):
    """The fields of one snapshot the metrics are built from."""

    rho_2d: np.ndarray
    contact: tuple[float | None, float | None, float | None, float | None]
    u_x: np.ndarray | None
    u_y: np.ndarray | None


def _load_snapshot(path: Path) -> _SnapshotArrays | None:
    """Read one snapshot's density, contact metrics and velocity; ``None`` without ``rho``."""
    with np.load(path) as raw:
        if "rho" not in raw:
            return None
        rho_2d = extract_rho_2d(np.asarray(raw["rho"]))
        contact = optional_contact_metrics(raw)
        u_x, u_y = extract_velocity_components_2d(np.asarray(raw["u"])) if "u" in raw else (None, None)
    return _SnapshotArrays(rho_2d, contact, u_x, u_y)


def _read_snapshot(
    path: Path,
    scales: MetricScales,
    preloaded: _SnapshotArrays | None = None,
) -> _SnapshotMetrics | None:
    """Memoized snapshot metrics, keyed on file identity and *scales*.

    The key carries the file's size and mtime, so a rewritten snapshot is
    re-read rather than served stale. *preloaded* is the snapshot's arrays when
    the caller has already read them (the dispersed-phase check), so no file is
    read twice.
    """
    stat = path.stat()
    key: _SnapshotKey = (str(path.resolve()), stat.st_size, stat.st_mtime_ns, scales)
    if key in _SNAPSHOT_CACHE:
        _SNAPSHOT_CACHE.move_to_end(key)
        return _SNAPSHOT_CACHE[key]

    arrays = preloaded if preloaded is not None else _load_snapshot(path)
    metrics = None if arrays is None else _snapshot_metrics(arrays, scales)
    _SNAPSHOT_CACHE[key] = metrics
    while len(_SNAPSHOT_CACHE) > _MAX_CACHED_SNAPSHOTS:
        _SNAPSHOT_CACHE.popitem(last=False)
    return metrics


def _snapshot_metrics(arrays: _SnapshotArrays, scales: MetricScales) -> _SnapshotMetrics:
    """One snapshot's metrics, deriving any absent contact metric from the density field."""
    rho_2d = arrays.rho_2d
    theta_l, theta_r, cll_l, cll_r = arrays.contact
    if cll_l is None or cll_r is None:
        cll_l, cll_r = contact_lines_from_rho(rho_2d, scales.rho_mean, scales.wall_edge)
    if theta_l is None or theta_r is None:
        theta_l, theta_r = contact_angles_from_rho(rho_2d, scales.rho_mean, scales.wall_edge)

    if arrays.u_x is None or arrays.u_y is None:
        avg_ux, avg_uy = 0.0, 0.0
    else:
        avg_ux, avg_uy = mean_velocity_in_inclusion(arrays.u_x, arrays.u_y, rho_2d, scales.rho_mean, scales.dispersed)

    cm_x, cm_y = center_of_mass(rho_2d, scales.rho_mean, scales.dispersed)
    avg_x = avg_x_location(rho_2d, scales.rho_mean, scales.offset_x, scales.dispersed)
    return avg_ux, avg_uy, avg_x, cll_l, cll_r, theta_l, theta_r, cm_x, cm_y


def compute_droplet_series(
    files: Sequence[Path],
    config: SimulationConfig,
) -> DropletSeries | None:
    """Compute droplet metrics across *files*.

    Returns ``None`` on a capability failure — no parseable snapshots, or a
    config without the multiphase parameters needed to define an interface.
    This function has no opinion about the run's sections; gating which runs get
    analysed is the caller's decision.

    The inclusion's phase is the configured one, else measured on the first
    snapshot's mean density; its travel direction then follows
    :func:`~src.simulation_io.analysis.droplet_metrics._inclusion.travel_sign`.
    """
    ordered = sorted(files, key=parse_timestep_from_path)
    preloaded = {} if dispersed_phase(config) is not None else _first_snapshot(ordered)
    first_rho = next((arrays.rho_2d for arrays in preloaded.values()), None)
    scales = resolve_scales(config, first_rho)
    if scales is None:
        return None

    rows: list[tuple[float, ...]] = []
    iterations: list[int] = []
    for path in ordered:
        step = parse_timestep(path.stem)
        if step is None:
            continue
        metrics = _read_snapshot(path, scales, preloaded.get(path))
        if metrics is None:
            continue
        iterations.append(step)
        rows.append(metrics)

    if not rows:
        return None

    columns = np.asarray(rows, dtype=float).T
    extent = config.grid_shape[1 - scales.wall_edge.normal_axis]
    # Lines out of order are not the inclusion's pair: when a bubble merges with a
    # side wall the solver's crossings swap (2026-11-24 baseline, t = 293k).
    swapped = columns[3] >= columns[4]
    cll_left, theta_left = _mask_invalid_contact(columns[3], columns[5], extent, swapped)
    cll_right, theta_right = _mask_invalid_contact(columns[4], columns[6], extent, swapped)
    return DropletSeries(
        iteration=np.asarray(iterations, dtype=int),
        avg_u_x=columns[0],
        avg_u_y=columns[1],
        avg_x_location=columns[2],
        cll_left=cll_left,
        cll_right=cll_right,
        theta_left=theta_left,
        theta_right=theta_right,
        cm_x=columns[7],
        cm_y=columns[8],
        scales=scales,
        travel=travel_sign(config, scales.dispersed, columns[7]),
    )


def _mask_invalid_contact(
    cll: np.ndarray,
    theta: np.ndarray,
    extent: int,
    swapped: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """*cll* and *theta* with NaN where the contact line is not a measurement.

    A line outside the wall (``[-0.5, extent - 0.5]``), an angle at or past
    :data:`_THETA_VALID`, or a row where the pair is *swapped* (left at or past
    right) is a detached line. A bubble that reaches a side wall
    leaves the solver reporting ``cll_right = -4234`` and 180 degrees, which would
    otherwise become spikes in every speed and plot. Speeds and capillary numbers
    built on the line then become NaN by arithmetic; the centroid columns keep
    their values.
    """
    low, high = _THETA_VALID
    with np.errstate(invalid="ignore"):
        invalid = swapped | (cll < -_HALF_CELL) | (cll > extent - _HALF_CELL) | ~((theta > low) & (theta < high))
    return np.where(invalid, np.nan, cll), np.where(invalid, np.nan, theta)


def _first_snapshot(ordered: Sequence[Path]) -> dict[Path, _SnapshotArrays]:
    """``{path: arrays}`` of the first parseable snapshot that has a density, or ``{}``."""
    for path in ordered:
        if parse_timestep(path.stem) is None:
            continue
        arrays = _load_snapshot(path)
        if arrays is not None:
            return {path: arrays}
    return {}


_MAX_CACHED_RUNS = 8
_Key = tuple[tuple[str, ...], tuple[object, ...]]
_CACHE: OrderedDict[_Key, DropletSeries | None] = OrderedDict()


def _config_fingerprint(config: SimulationConfig) -> tuple[object, ...]:
    """Exactly the config inputs that can change a computed series.

    Anything absent here provably cannot affect the result, so including more
    would only cause spurious cache misses.
    """
    chem = config.chemical_step
    params = multiphase_params(config)
    step_location = chem.get("chemical_step_location") if isinstance(chem, dict) else None
    # Via the same resolver the scales use, so a `[gravity_masked_force]` run's
    # angle reaches the key. Reading `[gravity_force]` alone left every
    # masked-force run fingerprinted at None, colliding runs that differ only
    # in inclination.
    incl = inclination_angle_deg(config)
    gravity = next((params for name, params in config.forces.items() if name.startswith("gravity")), None)
    return (
        config.initialisation.get("dispersed"),
        config.init_type,
        chem.get("chemical_step_pre_side") if isinstance(chem, dict) else None,
        None if gravity is None else gravity.get("force_g"),
        params,
        config.tau,
        config.save_interval,
        tuple(config.grid_shape),
        config.init_dir,
        step_location,
        incl,
        measured_sigma_lg(config),
    )


def series_for_files(files: Sequence[Path], config: SimulationConfig) -> DropletSeries | None:
    """Cached :func:`compute_droplet_series` keyed on file set and config."""
    key: _Key = (tuple(str(Path(f).resolve()) for f in files), _config_fingerprint(config))
    if key in _CACHE:
        _CACHE.move_to_end(key)
        return _CACHE[key]

    series = compute_droplet_series(files, config)
    _CACHE[key] = series
    _CACHE.move_to_end(key)
    while len(_CACHE) > _MAX_CACHED_RUNS:
        _CACHE.popitem(last=False)
    return series


def droplet_series_for_run(run_dir: str | Path, config: SimulationConfig) -> DropletSeries | None:
    """Cached droplet series for every ``data/timestep_*.npz`` under *run_dir*."""
    data_dir = Path(run_dir) / DATA_DIRNAME
    if not data_dir.exists():
        return None
    files = sorted(data_dir.glob(SNAPSHOT_GLOB), key=parse_timestep_from_path)
    if not files:
        return None
    return series_for_files(files, config)


def clear_series_cache() -> None:
    """Drop every cached series and per-snapshot metric. Intended for tests."""
    _CACHE.clear()
    _SNAPSHOT_CACHE.clear()
