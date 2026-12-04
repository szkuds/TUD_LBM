r"""The obstacle fill: a neutral (90°) solid for the density and chemical-potential stencils.

Resolved through :func:`~src.operators.differential.build_differential`.

The solid cells of an obstacle keep a fixed store of populations
(:class:`~src.operators.boundary._boundary_condition_aggregator.CompositeBoundary`),
so their density is a frozen value that means nothing for the fluid. Before the
stencil, every solid cell with a fluid neighbour takes the weighted mean of its
fluid neighbours,

.. math::

    \phi_s = \frac{\sum_i w_i m_i \phi(\mathbf{x}_s + \mathbf{c}_i)}{\sum_i w_i m_i},

with ``m_i = 1`` where ``x_s + c_i`` is fluid. That is a zero normal derivative
at the solid: no wetting of the obstacle. Solid cells with no fluid neighbour
keep their value; no fluid cell's stencil reaches them. The ghost layer of the
padded field counts as fluid, as the edges' own padding has filled it.
"""

from __future__ import annotations
import functools
from typing import TYPE_CHECKING
import jax.numpy as jnp
import numpy as np
from src.operators.differential._pad_utils import neighbour
from src.operators.differential._pad_utils import spatial

if TYPE_CHECKING:
    from collections.abc import Mapping
    from typing import Any
    from src.lattice.lattice import Lattice
    from src.protocols import ExtGhostFill


def _fill_solid(
    terms: tuple[tuple[float, tuple[int, ...], jnp.ndarray], ...],
    solid: jnp.ndarray,
    total_weight: jnp.ndarray,
    padded: jnp.ndarray,
    _ext: Mapping[str, Any],
) -> jnp.ndarray:
    """*padded* with each fluid-facing solid cell set to the weighted mean of its fluid neighbours."""
    weighted = functools.reduce(
        jnp.add, (weight * fluid * neighbour(padded, direction) for weight, direction, fluid in terms)
    )
    interior = (slice(1, -1),) * padded.ndim
    return padded.at[interior].set(jnp.where(solid, weighted / total_weight, padded[interior]))


def build_solid_fill(lattice: Lattice, solid_mask: jnp.ndarray) -> ExtGhostFill:
    """Return the obstacle fill for *solid_mask*, ``(padded, ext) -> padded``; *ext* is ignored.

    Args:
        lattice: The simulation :class:`Lattice` (weights, velocities).
        solid_mask: ``obstacle_mask(config)``, boolean, shape ``(nx, ny, nz, 1, 1)``.

    Returns:
        The fill, applied after padding and before the addons' ghost fill.
    """
    mask = np.asarray(spatial(solid_mask, lattice.d))
    fluid_padded = jnp.asarray(np.pad(~mask, 1, constant_values=True))
    weights = np.asarray(lattice.w)[0, 0, 0, :, 0]
    directions = np.asarray(lattice.c)[0, 0, 0]
    terms = tuple(
        (float(weight), tuple(int(s) for s in direction), neighbour(fluid_padded, direction))
        for weight, direction in zip(weights, directions, strict=True)
        if direction.any()
    )
    total = sum(weight * np.asarray(fluid) for weight, _direction, fluid in terms)
    solid = mask & (total > 0.0)
    # Cells off ``solid`` are never divided into; 1.0 keeps the dead branch finite.
    total_weight = jnp.asarray(np.where(solid, total, 1.0))
    return functools.partial(_fill_solid, terms, jnp.asarray(solid), total_weight)
