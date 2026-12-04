"""Composite boundary operator — the interior obstacle, then each edge's BC, in sequence.

Registers nothing: :func:`src.operators.boundary.build_bc` binds the registered
per-edge operators and hands them to :class:`CompositeBoundary`.
"""

from __future__ import annotations
from dataclasses import dataclass
from functools import cached_property
from typing import TYPE_CHECKING
import jax.numpy as jnp
import numpy as np

if TYPE_CHECKING:
    from src.config.boundary import Edge
    from src.lattice.lattice import Lattice
    from src.protocols import BoundaryCondition


@dataclass(frozen=True, eq=False)
class CompositeBoundary:
    """The boundary operator of a run: the obstacle bounce-back, then every bound BC in order.

    A plain callable, deliberately not a pytree (a NamedTuple would be): JAX
    must treat it as an opaque function, so ``jax.jit`` can weak-reference it
    and flattening :class:`~src.pipeline.setup.SimulationSetup` keeps its identity.
    ``eq=False`` keeps identity hashing, since the lattice holds unhashable arrays.

    Attributes:
        edges: ``(edge, bc)`` pairs, applied in order; each *bc* already has
            its configured parameters bound.
        lattice: :class:`~src.lattice.lattice.Lattice`.
        obstacle_mask: Boolean solid-cell mask, shape ``(nx, ny, nz, 1, 1)``;
            ``None`` means the run has no obstacle.

    The obstacle is a half-way bounce-back on its fluid links: a population that
    streams into a fluid cell from a solid cell is replaced by the fluid cell's own
    post-collision population in the opposite direction. The solid cells keep
    their own post-collision populations, reversed. That store never reaches the
    fluid, so its density stays fixed and only the density stencils read it,
    through the obstacle fill of :func:`~src.operators.differential.build_differential`.
    (Before, the solid cells streamed their store into the fluid: a fixed-density
    source at the obstacle, which did not conserve mass.)
    """

    edges: tuple[tuple[Edge, BoundaryCondition], ...]
    lattice: Lattice
    obstacle_mask: jnp.ndarray | None = None

    def __call__(self, f_stream: jnp.ndarray, f_col: jnp.ndarray, /) -> jnp.ndarray:
        """Apply all boundary conditions in sequence.

        The obstacle's full bounce-back runs before the edge BCs, so an edge BC
        sees the bounced populations next to a solid cell.

        Args:
            f_stream: Post-streaming populations.
            f_col: Post-collision populations.

        Returns:
            Populations with boundary conditions applied.
        """
        f = f_stream
        if self.obstacle_mask is not None:
            reversed_col = f_col[..., self.lattice.opp_indices, :]
            f = jnp.where(self.obstacle_mask, reversed_col, f)
            f = jnp.where(self._obstacle_links, reversed_col, f)
        for edge, bc in self.edges:
            f = bc(f, f_col, self.lattice, edge)
        return f

    @cached_property
    def _obstacle_links(self) -> np.ndarray:
        """``(nx, ny, nz, q, 1)``: true where direction ``i`` of a fluid cell streams in from a solid cell.

        Built once, in numpy, from the static mask, and kept in numpy: the first
        call may come inside a trace, where a cached JAX array would leak. ``np.roll``
        wraps, which is right on a periodic axis; the config keeps an obstacle
        clear of the other edges.
        """
        assert self.obstacle_mask is not None  # noqa: S101 - read only when the run has an obstacle
        solid = np.asarray(self.obstacle_mask)[..., 0, 0]
        velocities = np.asarray(self.lattice.c)[0, 0, 0]
        axes = tuple(range(velocities.shape[1]))
        links = np.stack(
            [np.roll(solid, shift=tuple(int(s) for s in c), axis=axes) & ~solid for c in velocities], axis=-1
        )
        return links[..., None]
