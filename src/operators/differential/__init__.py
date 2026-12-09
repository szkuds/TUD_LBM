"""Differential operators — one builder for the gradient and the Laplacian.

Public API: build_differential()

Both operators are ``op(grid, ext)``, built with the lattice, pad modes and an
optional ghost fill. In normal use, this is the composed ``ghost_fill`` slot
of the active addons (:mod:`src.addons.hooks`): it rewrites the padded field's
ghost layer from addon substates in *ext* between padding and the stencil,
which is how the wetting edge reaches the stencils. Without a fill the stencil
is plain and ignores *ext*. The package knows no addon by name. The closures
live in the implementation modules (_gradient.py, _laplacian.py); there is no
``differential`` registry kind, because nothing is selected between by
configuration.

A run with an obstacle passes its *solid_mask* too: the obstacle fill
(_solid_fill.py) runs first, on every operator. It gives each solid cell with
a fluid neighbour the weighted mean of those neighbours; solid cells with no
fluid neighbour keep their original value.

Example:
    from src.operators.differential import build_differential

    gradient, laplacian = build_differential(lattice, pad_modes(config))
    grad_rho = gradient(rho, state.ext)
"""

from __future__ import annotations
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


def build_differential(
    lattice: Lattice,
    pad_modes: tuple[str, ...],
    ghost_fill: ExtGhostFill | None = None,
    solid_mask: jnp.ndarray | None = None,
) -> tuple[ExtDifferentialOperator, ExtDifferentialOperator]:
    """Build gradient and Laplacian operators, applying fills after padding.

    Args:
        lattice: The simulation :class:`Lattice` (weights, velocities).
        pad_modes: ``src.config.boundary.pad_modes``, ``(top, bottom, right, left)``, then ``(front, back)`` in 3D.
        ghost_fill: A fill such as the addons' composed ghost fill, or ``None``
            for the plain stencils.
        solid_mask: ``obstacle_mask(config)``, or ``None`` without an obstacle.
            When provided, its fill runs before *ghost_fill*.

    Returns:
        ``grad(grid, ext) → (nx, ny, nz, 1, d)`` and ``lap(grid, ext) → (nx, ny, nz, 1, 1)``.

    If both fills are provided, the solid fill runs first so the addon fill
    sees the updated padded field.
    """
    if solid_mask is not None:
        solid_fill = build_solid_fill(lattice, solid_mask)
        if ghost_fill is None:
            ghost_fill = solid_fill
        else:
            addon_fill = ghost_fill

            def combined_fill(padded: jnp.ndarray, ext: Mapping[str, Any]) -> jnp.ndarray:
                return addon_fill(solid_fill(padded, ext), ext)

            ghost_fill = combined_fill
    return (
        build_gradient(lattice.w, lattice.c, pad_modes, ghost_fill),
        build_laplacian(lattice.w, lattice.c, pad_modes, ghost_fill),
    )


__all__ = [
    "build_differential",
]
