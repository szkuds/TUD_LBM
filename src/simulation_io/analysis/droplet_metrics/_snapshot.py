"""Per-snapshot droplet geometry extracted from saved ``.npz`` fields.

Every function here operates on a single snapshot. Time-series assembly and
config-derived scaling live in :mod:`.series` and :mod:`._scales`.
"""

from __future__ import annotations
import math
from itertools import pairwise
from typing import TYPE_CHECKING
import numpy as np
from src.config.boundary import Edge
from src.config.initialisation import DispersedPhase

if TYPE_CHECKING:
    from pathlib import Path

_NDIM_2D = 2
_NDIM_3D = 3
_NDIM_4D = 4
_NDIM_5D = 5


def parse_timestep(stem: str) -> int | None:
    """Return the trailing integer of a ``timestep_<n>`` stem, or ``None``."""
    try:
        return int(stem.rsplit("_", maxsplit=1)[-1])
    except ValueError:
        return None


def parse_timestep_from_path(path: Path) -> int:
    """Sort key: the snapshot's timestep, or ``-1`` when unparseable."""
    step = parse_timestep(path.stem)
    return -1 if step is None else step


def extract_rho_2d(rho: np.ndarray) -> np.ndarray:
    """Collapse a density array of any supported rank to its 2-D ``(nx, ny)`` slice."""
    arr = np.asarray(rho)
    if arr.ndim >= _NDIM_5D:
        return arr[:, :, 0, 0, 0]
    if arr.ndim == _NDIM_4D:
        return arr[:, :, 0, 0]
    if arr.ndim == _NDIM_3D:
        return arr[:, :, 0]
    if arr.ndim == _NDIM_2D:
        return arr
    msg = f"Unsupported rho shape: {arr.shape}"
    raise ValueError(msg)


def extract_velocity_components_2d(u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the 2-D ``(u_x, u_y)`` slices of a velocity array."""
    arr = np.asarray(u)
    if arr.ndim >= _NDIM_5D:
        return arr[:, :, 0, 0, 0], arr[:, :, 0, 0, 1]
    if arr.ndim == _NDIM_4D:
        return arr[:, :, 0, 0], arr[:, :, 0, 1]
    if arr.ndim == _NDIM_3D:
        return arr[:, :, 0], arr[:, :, 1]
    msg = f"Unsupported u shape: {arr.shape}"
    raise ValueError(msg)


def to_canonical_2d(rho_2d: np.ndarray, wall_edge: Edge) -> np.ndarray:
    """Numpy twin of :func:`src.operators.wetting._canonical_view.to_canonical`.

    Maps ``rho_2d`` (shape ``(nx, ny)``) into the wall-aligned frame where the
    wetting edge is at column 0 with liquid at increasing column index, so the
    bottom-wall formulas below apply unchanged for all four edges. Both versions
    read the orientation off :class:`~src.config.boundary.Edge`, so they cannot
    disagree — the live simulation path uses the JAX one and this fallback runs
    only when a snapshot lacks ``ca_*``/``cll_*`` keys.
    """
    arr = rho_2d.T if wall_edge.normal_axis == 0 else rho_2d
    return arr[:, ::-1] if wall_edge.at_far_end else arr


def interpolate_interface(row: np.ndarray, rho_mean: float) -> tuple[float, float, bool]:
    """Numpy twin of :func:`src.operators.wetting._interface_crossings.interface_crossings`.

    Returns ``(x_left, x_right, is_bubble)`` — the two sub-cell threshold
    crossings in ascending order, and whether the dispersed phase is vapour.
    Left/right is **positional**, not keyed off the sign of the density step,
    so it labels a bubble the same way it labels a droplet. Must stay in
    lock-step with the JAX version: with more than two crossings the pair is the
    one bounding the longest closed run of the phase not at ``row[0]`` (the
    inclusion), the lowest one on a tie, so a condensed patch ahead of a line
    is never taken as the inclusion, on either side.
    """
    mask = (row < rho_mean).astype(int)
    diff = np.diff(mask)
    li, ri = _inclusion_pair(np.abs(diff) == 1, mask[1:] != mask[0])
    # One forward interpolation covers both transition signs.
    x_left = li + (rho_mean - row[li]) / (row[li + 1] - row[li])
    x_right = ri + (rho_mean - row[ri]) / (row[ri + 1] - row[ri])
    return x_left, x_right, bool(diff[li] > 0)


def _inclusion_pair(is_crossing: np.ndarray, enters_dispersed: np.ndarray) -> tuple[int, int]:
    """Numpy twin of :func:`src.operators.wetting._interface_crossings._inclusion_pair`.

    Indices ``(i, j)`` of the consecutive crossings bounding the longest run of
    the phase not at the row's start. Without such a run, the first two crossings.
    Fewer than two crossings raise ``IndexError``, as the fallback always did: the
    JAX twin pads with ``0`` only to keep a static shape under ``jit``.
    """
    hits = np.flatnonzero(is_crossing)
    best, best_length = None, 0
    for start, end in pairwise(hits):
        if enters_dispersed[start] and end - start > best_length:
            best, best_length = (int(start), int(end)), int(end - start)
    if best is not None:
        return best
    return int(hits[0]), int(hits[1])


def contact_angles_from_rho(rho_2d: np.ndarray, rho_mean: float, wall_edge: Edge = Edge.BOTTOM) -> tuple[float, float]:
    """Derive ``(left, right)`` dispersed-phase contact angles in degrees.

    Measured through the dispersed phase — the liquid for a droplet, the vapour
    for a bubble — matching
    :func:`~src.operators.wetting._contact_angle.compute_contact_angle`, whose
    values reach the ``.npz`` as the ``ca_*`` keys. The two must agree: this
    fallback runs only when a snapshot lacks those keys, so a mismatch would
    silently change the convention depending on which runs were resumed.
    """
    canon = to_canonical_2d(rho_2d, wall_edge)
    xl0, xr0, _ = interpolate_interface(canon[:, 1], rho_mean)
    xl1, xr1, _ = interpolate_interface(canon[:, 2], rho_mean)
    # Mirrored argument order: both sides subtend the region between the two
    # crossings, which is the dispersed phase for either topology.
    left = float(np.rad2deg(math.pi / 2.0 + np.arctan(xl0 - xl1)))
    right = float(np.rad2deg(math.pi / 2.0 + np.arctan(xr1 - xr0)))
    return left, right


def contact_lines_from_rho(rho_2d: np.ndarray, rho_mean: float, wall_edge: Edge = Edge.BOTTOM) -> tuple[float, float]:
    """Derive ``(left, right)`` contact-line positions from the density field."""
    x_left, x_right, _ = interpolate_interface(to_canonical_2d(rho_2d, wall_edge)[:, 1], rho_mean)
    return x_left, x_right


def inclusion_mask_2d(rho_2d: np.ndarray, rho_mean: float, phase: DispersedPhase | None = None) -> np.ndarray:
    """Boolean mask of the inclusion — the droplet of a droplet run, the bubble of a bubble run.

    With *phase* given (the run's
    :func:`~src.simulation_io.analysis.droplet_metrics._inclusion.resolve_dispersed_phase`),
    the inclusion is that phase: ``rho > rho_mean`` for a liquid one,
    ``rho < rho_mean`` for a vapour one. Without it, the *minority* phase: both
    topologies usually put the inclusion there, so keeping the smaller side
    selects it without being told which it is. Taking ``rho_2d > rho_mean``
    unconditionally selected the **continuous** phase of a bubble run — nearly
    the whole domain — turning every metric built on it into an ambient average.

    The single definition of the rule: the dimensionless-number layer reaches
    it through
    :func:`~src.simulation_io.analysis.physical_parameters.physical_parameters.inclusion_mask_from_rho`,
    which only adapts the 5-D field shape. Measuring ``L_eff`` by one rule and
    the per-snapshot metrics by another is the bug this guards against, so keep
    it one function.

    Cells exactly at ``rho_mean`` fall in neither phase.
    """
    liquid = rho_2d > rho_mean
    vapour = rho_2d < rho_mean
    if phase == DispersedPhase.LIQUID:
        return liquid
    if phase == DispersedPhase.VAPOUR:
        return vapour
    return liquid if np.count_nonzero(liquid) <= np.count_nonzero(vapour) else vapour


def center_of_mass(rho_2d: np.ndarray, rho_mean: float, phase: DispersedPhase | None = None) -> tuple[float, float]:
    """Centre of mass of the inclusion: density-weighted, or the area centroid for a vapour one.

    A vapour inclusion's mask holds the vapour core and the light half of its
    interface. On the 2026-11-24 bubbles the interface cells (rho up to
    ``rho_mean`` = 6) were ~350x heavier than the core (0.017), so a density
    weighting returned the centre of the interface ring, not of the bubble. The
    area centroid gives the same mean speed with ~20% less noise.
    """
    mask = inclusion_mask_2d(rho_2d, rho_mean, phase)
    weight = mask * (1.0 if phase == DispersedPhase.VAPOUR else rho_2d)
    xi, yi = np.indices(rho_2d.shape)
    total = np.sum(weight)
    return float(np.sum(xi * weight) / total), float(np.sum(yi * weight) / total)


def avg_x_location(rho_2d: np.ndarray, rho_mean: float, offset_x: float, phase: DispersedPhase | None = None) -> float:
    """Mean x-index of the inclusion, measured relative to *offset_x*."""
    nx = rho_2d.shape[0]
    mask = inclusion_mask_2d(rho_2d, rho_mean, phase)
    x_idx = np.arange(nx, dtype=float) - offset_x
    return float(np.sum(x_idx[:, None] * mask) / np.sum(mask))


def mean_velocity_in_inclusion(
    u_x: np.ndarray,
    u_y: np.ndarray,
    rho_2d: np.ndarray,
    rho_mean: float,
    phase: DispersedPhase | None = None,
) -> tuple[float, float]:
    """Mean ``(u_x, u_y)`` over the inclusion's cells, in the lab frame.

    Named for the inclusion, not the liquid: for a bubble run the two are
    opposite phases, and averaging over the liquid would report the ambient.
    """
    mask = inclusion_mask_2d(rho_2d, rho_mean, phase)
    n_cells = np.sum(mask)
    if n_cells == 0:
        return 0.0, 0.0
    return float(np.sum(u_x * mask) / n_cells), float(np.sum(u_y * mask) / n_cells)


def optional_contact_metrics(
    raw: np.lib.npyio.NpzFile,
) -> tuple[float | None, float | None, float | None, float | None]:
    """Read ``(ca_left, ca_right, cll_left, cll_right)`` when present in *raw*.

    ``ca_*`` are contact ANGLES in degrees, matching the ``.npz`` key names.
    """
    ca_l = float(np.asarray(raw["ca_left"]).squeeze()) if "ca_left" in raw else None
    ca_r = float(np.asarray(raw["ca_right"]).squeeze()) if "ca_right" in raw else None
    cll_l = float(np.asarray(raw["cll_left"]).squeeze()) if "cll_left" in raw else None
    cll_r = float(np.asarray(raw["cll_right"]).squeeze()) if "cll_right" in raw else None
    return ca_l, ca_r, cll_l, cll_r
