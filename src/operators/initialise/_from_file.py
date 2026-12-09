"""Initialisation from file — pure function (non-jittable).

Loads density and velocity fields from a NumPy ``.npz`` archive. The run
builds its populations from them with its own equilibrium.  This function involves file I/O
and is therefore only called at setup time, outside JIT.
"""

from __future__ import annotations
from typing import TYPE_CHECKING
import jax.numpy as jnp
import numpy as np
from src.protocols import InitialFields
from src.registry import initialise_operator

if TYPE_CHECKING:
    from src.lattice.lattice import Lattice


@initialise_operator(name="init_from_file")
def init_from_file(
    grid_shape: tuple[int, int, int],
    lattice: Lattice,
    *,
    npz_path: str,
    **_kwargs: object,
) -> InitialFields:
    """Load ``rho`` and ``u`` from an ``.npz`` file.

    The archive must contain arrays ``rho`` of shape ``(nx, ny, nz, 1, 1)``
    and ``u`` of shape ``(nx, ny, nz, 1, d)``.

    Args:
        grid_shape: Spatial dimensions ``(nx, ny, nz)``.
        lattice: :class:`~setup.lattice.Lattice`.
        npz_path: Filesystem path to the ``.npz`` archive.
        **kwargs: Additional arguments (ignored).

    Returns:
        :class:`~src.protocols.InitialFields` ``(rho, u)``.

    Raises:
        FileNotFoundError: If *npz_path* does not exist.
        ValueError: If the loaded shapes do not match ``(nx, ny, nz, ...)``.
    """
    nx, ny, nz = grid_shape
    data = np.load(npz_path)
    rho = jnp.array(data["rho"])
    u = jnp.array(data["u"])
    if rho.shape != (nx, ny, nz, 1, 1):
        msg = f"Expected rho shape ({nx}, {ny}, {nz}, 1, 1), got {rho.shape}"
        raise ValueError(msg)
    if u.shape != (nx, ny, nz, 1, lattice.d):
        msg = f"Expected u shape ({nx}, {ny}, {nz}, 1, {lattice.d}), got {u.shape}"
        raise ValueError(msg)
    return InitialFields(rho=rho, u=u)
