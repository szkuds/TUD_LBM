"""Differential operators — one builder for the gradient and the Laplacian.

Public API: build_differential()

Both operators are ``op(grid, ext)``, built with the lattice, the pad modes and
an optional *ghost fill* already bound. The fill is the composed ``ghost_fill``
slot of the active addons (:mod:`src.addons.hooks`): it rewrites the
padded field's ghost layer from the addon substates in *ext* between padding
and the stencil, which is how the wetting edge reaches the stencils. Without a
fill the stencil is plain and ignores *ext*. The package knows no addon by
name. The closures live in the implementation modules (_gradient.py,
_laplacian.py); there is no ``differential`` registry kind, because nothing is
selected between by configuration.

A run with an obstacle passes its *solid_mask* too: the obstacle fill
(_solid_fill.py) runs first, on every operator, and gives each solid cell the
mean of its fluid neighbours, a neutral solid.

Example:
    from src.operators.differential import build_differential

    gradient, laplacian = build_differential(lattice, pad_modes(config))
    grad_rho = gradient(rho, state.ext)
"""

from __future__ import annotations
import functools
from typing import TYPE_CHECKING
from src.operators.differential._gradient import build_gradient
from src.operators.differential._laplacian import build_laplacian
from src.operators.differential._solid_fill import build_solid_fill

if TYPE_CHECKING:
    from collections.abc import Mapping
    from typing import Any
    import jax.numpy as jnp
    from src.lattice.lattice import Lattice
    from src.protocols import ExtDifferentialOperator
    from src.protocols import ExtGhostFill


def _then(first: ExtGhostFill, second: ExtGhostFill, padded: jnp.ndarray, ext: Mapping[str, Any]) -> jnp.ndarray:
    """*first*, then *second*."""
    return second(first(padded, ext), ext)


def build_differential(
    lattice: Lattice,
    pad_modes: tuple[str, ...],
    ghost_fill: ExtGhostFill | None = None,
    solid_mask: jnp.ndarray | None = None,
) -> tuple[ExtDifferentialOperator, ExtDifferentialOperator]:
    """Return ``(gradient, laplacian)`` over *pad_modes*, with the fills applied after padding.

    Args:
        lattice: The simulation :class:`Lattice` (weights, velocities).
        pad_modes: ``src.config.boundary.pad_modes``, ``(top, bottom, right, left)``, then ``(front, back)`` in 3D.
        ghost_fill: The addons' composed ghost fill, or ``None`` for the plain stencils.
        solid_mask: ``obstacle_mask(config)``, or ``None`` without an obstacle;
            its fill runs before *ghost_fill*.

    Returns:
        ``grad(grid, ext) → (nx, ny, nz, 1, d)`` and ``lap(grid, ext) → (nx, ny, nz, 1, 1)``.
    """
    if solid_mask is not None:
        solid_fill = build_solid_fill(lattice, solid_mask)
        ghost_fill = solid_fill if ghost_fill is None else functools.partial(_then, solid_fill, ghost_fill)
    return (
        build_gradient(lattice.w, lattice.c, pad_modes, ghost_fill),
        build_laplacian(lattice.w, lattice.c, pad_modes, ghost_fill),
    )


__all__ = [
    "build_differential",
]
