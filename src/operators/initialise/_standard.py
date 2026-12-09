"""Standard (uniform) initialisation — pure function.

Initialises a uniform density and velocity field. The run builds its
populations from them with its own equilibrium.
"""

from __future__ import annotations
from typing import TYPE_CHECKING
import jax.numpy as jnp
from src.protocols import InitialFields
from src.registry import initialise_operator

if TYPE_CHECKING:
    from src.lattice.lattice import Lattice


@initialise_operator(name="standard")
def init_standard(
    grid_shape: tuple[int, int, int],
    lattice: Lattice,
    *,
    density: float = 1.0,
    velocity: tuple[float, ...] = (0.0, 0.0, 0.0),
    **_kwargs: object,
) -> InitialFields:
    """Initialise uniform density and velocity.

    Args:
        grid_shape: Spatial dimensions ``(nx, ny, nz)``.
        lattice: :class:`~setup.lattice.Lattice`.
        density: Uniform density value.
        velocity: Uniform velocity ``(ux, uy, uz)``.
        **kwargs: Additional arguments (ignored).

    Returns:
        :class:`~src.protocols.InitialFields` ``(rho, u)``.
    """
    nx, ny, nz = grid_shape
    rho = jnp.full((nx, ny, nz, 1, 1), density)
    u = jnp.broadcast_to(jnp.array(velocity[: lattice.d]).reshape(1, 1, 1, 1, lattice.d), (nx, ny, nz, 1, lattice.d))
    return InitialFields(rho=rho, u=u)
