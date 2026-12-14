"""Coplanar electric (leaky-dielectric) force module.

Implements the leaky-dielectric model for electric-field-induced
forces in multiphase flows.  The electric potential is solved via
a secondary lattice Boltzmann sub-step (distribution ``hi``).
This initial registered copy still uses the parallel-plate calculation;
the segmented coplanar-electrode boundary treatment is not implemented yet.

:class:`ElectricCoplanarForceModule` is bound to its :class:`ElectricParams`:
the classmethod ``build`` reads the config-validated section, and the
instance's ``compute`` returns the force.

Usage::

    from src.operators.force import build_forces

    forces = build_forces(config, config.grid_shape, lattice)  # [coplanar_electric_force] validated by the config
    force = forces[0].compute(state, gradient_standard=setup.gradient_standard)
"""

from __future__ import annotations
from typing import TYPE_CHECKING
from typing import Any
from typing import NamedTuple
from typing import Self
import jax.numpy as jnp
from src.config.boundary import Edge
from src.registry import force_model

if TYPE_CHECKING:
    from src import Lattice
    from src.config import SimulationConfig
    from src.pipeline.state import State
    from src.protocols import DifferentialOperator

# ══════════════════════════════════════════════════════════════════════
# Data types
# ══════════════════════════════════════════════════════════════════════


class ElectricParams(NamedTuple):
    """Static parameters for the leaky-dielectric electric model.

    The parameters are assembled from the ``[coplanar_electric_force]`` and
    ``[multiphase]`` configuration sections. This NamedTuple is a valid
    JAX pytree and can be stored inside the simulation setup.

    Attributes:
        rho_liquid: Liquid-phase density from the multiphase configuration.
        rho_vapour: Vapour-phase density from the multiphase configuration.
        permittivity_liquid: Relative permittivity of the liquid phase.
        permittivity_vapour: Relative permittivity of the vapour phase.
        conductivity_liquid: Electrical conductivity of the liquid phase.
        conductivity_vapour: Electrical conductivity of the vapour phase.
        applied_voltage: Applied voltage across the domain (top - bottom).
        voltage_top: Potential at the top boundary.
        voltage_bottom: Potential at the bottom boundary.

    Note:
        The gradient closure is not stored here. ``compute`` receives
        ``gradient_standard`` as a keyword argument, injected per step
        by the force pipeline.
    """

    rho_liquid: float
    rho_vapour: float
    permittivity_liquid: float
    permittivity_vapour: float
    conductivity_liquid: float
    conductivity_vapour: float
    applied_voltage: float
    voltage_top: float
    voltage_bottom: float

# ══════════════════════════════════════════════════════════════════════
# Implementation — step-time helpers (jittable)
# ══════════════════════════════════════════════════════════════════════


def rho_to_phi(
    rho: jnp.ndarray,
    rho_liquid: float,
    rho_vapour: float,
    phi_liquid: float,
    phi_vapour: float,
) -> jnp.ndarray:
    """
    Linearly interpolate a phase property based on density,
    between the average density of the liquid and vapour phases.
    The interpolation fraction is clipped to [0, 1].
    """
    rho_mean = jnp.mean(rho)
    mask_above = rho > rho_mean
    mask_below = rho <= rho_mean

    rho_above = jnp.sum(jnp.where(mask_above, rho, 0.0)) / jnp.sum(mask_above)
    rho_under = jnp.sum(jnp.where(mask_below, rho, 0.0)) / jnp.sum(mask_below)

    frac = jnp.clip(
        (rho - rho_under) / (rho_above - rho_under),
        0.0,
        1.0,
    )

    return frac * phi_liquid + (1.0 - frac) * phi_vapour



def equilibrium_h(
    potential: jnp.ndarray,
    w: jnp.ndarray,
) -> jnp.ndarray:
    """Equilibrium distribution for the electric potential.

    ``hi_eq_i = w_i * U``

    Args:
        potential: Macroscopic potential, shape ``(nx, ny, nz, 1, 1)``.
        w: Lattice weights, shape ``(1, 1, 1, q, 1)``.

    Returns:
        Equilibrium ``hi``, shape ``(nx, ny, nz, q, 1)``.
    """
    return w * potential


#: The two electrodes: the solid surfaces of these edges carry the plate voltages.
#: The config requires both edges to be walls, so each surface lies half a cell
#: outside its edge row (the half-way bounce-back position).
PLATES: tuple[Edge, Edge] = (Edge.BOTTOM, Edge.TOP)


def plate_voltage(params: ElectricParams, edge: Edge) -> float:
    """The voltage the solid surface of *edge* carries."""
    return params.voltage_top if edge.at_far_end else params.voltage_bottom


def electric_field(
    h: jnp.ndarray,
    gradient: DifferentialOperator,
    params: ElectricParams,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """The electric field ``E = -grad(U)`` of the potential ``U = sum_i h_i``.

    Beyond each plate the potential is mirrored through the plate voltage,
    ``U_ghost = 2*U_plate - U_edge``: the solid surface half a cell out carries
    ``U_plate``. The gradient is the run's own, on the field extended by those
    rows, so the edge rows see the plate rather than their own padding.

    Args:
        h: Electric-potential distributions, shape ``(nx, ny, nz, q, 1)``.
        gradient: The gradient the force uses (``gradient_standard``).
        params: The electric parameters (the plate voltages).

    Returns:
        ``(ex, ey)``, each of shape ``(nx, ny)``, on the first z slice.
    """
    potential = jnp.sum(h, axis=3, keepdims=True)[:, :, :1, :, :]  # (nx, ny, 1, 1, 1)
    bottom, top = PLATES
    axis = bottom.normal_axis
    rows = jnp.moveaxis(potential, axis, 0)
    below = 2.0 * plate_voltage(params, bottom) - rows[:1]
    above = 2.0 * plate_voltage(params, top) - rows[-1:]
    extended = jnp.moveaxis(jnp.concatenate([below, rows, above]), 0, axis)
    grad_potential = jnp.moveaxis(jnp.moveaxis(gradient(extended), axis, 0)[1:-1], 0, axis)  # (nx, ny, 1, 1, 2)
    return -grad_potential[:, :, 0, 0, 0], -grad_potential[:, :, 0, 0, 1]


# ══════════════════════════════════════════════════════════════════════
# Registry-backed force module
# ══════════════════════════════════════════════════════════════════════


@force_model(name="coplanar_electric_force")
class ElectricCoplanarForceModule(NamedTuple):
    """Coplanar electric force, bound to its parameters (:class:`ForceOperator`).

    Reads the electric potential distribution ``h`` from ``state.ext["electric"]``,
    which the electric addon (:mod:`src.addons._electric`) evolves each step.

    Attributes:
        params: The electric parameters built from the ``[coplanar_electric_force]`` section.
    """
    params: ElectricParams

    @classmethod
    def build(
        cls,
        params: dict[str, Any],
        grid_shape: tuple[int, ...],  # noqa: ARG003  # required by ForceOperator protocol
        *,
        config: SimulationConfig,  # noqa: ARG003  # required by ForceOperator protocol
        lattice: Lattice,  # noqa: ARG003  # required by ForceOperator protocol
    ) -> Self:
        """Build electric parameters (setup-time, non-jitted).

        Args:
            params: The validated ``[coplanar_electric_force]`` section.
            grid_shape: Spatial dimensions (unused, but required by protocol).
            config: Full simulation configuration, used to retrieve the
                liquid and vapour densities from ``[multiphase]``.
            lattice: Simulation lattice (unused, but required by protocol).

        Returns:
            The force bound to its :class:`ElectricParams`.
        """

        return cls(
            params=ElectricParams(
                **params,
                rho_liquid=config.multiphase["rho_l"],
                rho_vapour=config.multiphase["rho_v"],
            )
        )

    def compute(
        self,
        state: State,
        *,
        gradient_standard: DifferentialOperator | None = None,
        **_kwargs: object,
    ) -> jnp.ndarray:
        """Compute electric force (step-time, jittable).

        Reads ``state.f`` for density and ``state.ext["electric"].h`` for the current
        electric potential distribution.  Uses the ``gradient_standard``
        passed via keyword argument from :func:`compute_total_force_ext`.

        Args:
            state: Current simulation :class:`State`.
            gradient_standard: Standard gradient closure injected by the force pipeline.
            **kwargs: Additional arguments (ignored).

        Returns:
            Electric force field, shape ``(nx, ny, nz, 1, d)``.
        """
        if gradient_standard is None:
            msg = "gradient_standard is required for electric force computation"
            raise TypeError(msg)
        grad = gradient_standard

        # Sum over q-axis (axis 3) to get density; extract z-slice to 2D
        rho_3d = jnp.sum(state.f, axis=3, keepdims=True)  # (nx, ny, nz, 1, 1)
        rho_2d = rho_3d[:, :, 0, 0, 0]  # (nx, ny) - squeeze all singleton dims
        epsilon_2d = rho_to_phi(
            rho_2d,
            self.params.rho_liquid,
            self.params.rho_vapour,
            self.params.permittivity_liquid,
            self.params.permittivity_vapour,
        )

        ex, ey = electric_field(state.ext["electric"].h, grad, self.params)

        # Gradient of permittivity - broadcast epsilon to (nx, ny, 1, 1, 1)
        epsilon_3d = epsilon_2d[:, :, None, None, None]  # (nx, ny, 1, 1, 1)
        grad_eps = grad(epsilon_3d)  # input: (nx, ny, 1, 1, 1) → output: (nx, ny, 1, 1, 2)
        deps_dx = grad_eps[:, :, 0, 0, 0]
        deps_dy = grad_eps[:, :, 0, 0, 1]

        # Divergence of (epsilon * E):  d(eps*ex)/dx + d(eps*ey)/dy
        eps_ex = epsilon_2d * ex
        eps_ey = epsilon_2d * ey

        # Broadcast for gradient
        eps_ex_3d = eps_ex[:, :, None, None, None]  # (nx, ny, 1, 1, 1)
        eps_ey_3d = eps_ey[:, :, None, None, None]  # (nx, ny, 1, 1, 1)

        grad_eps_ex = grad(eps_ex_3d)  # input: (nx, ny, 1, 1, 1) → output: (nx, ny, 1, 1, 2)
        grad_eps_ey = grad(eps_ey_3d)  # input: (nx, ny, 1, 1, 1) → output: (nx, ny, 1, 1, 2)
        d_eps_ex_dx = grad_eps_ex[:, :, 0, 0, 0]
        d_eps_ey_dy = grad_eps_ey[:, :, 0, 0, 1]
        rho_e = d_eps_ex_dx + d_eps_ey_dy

        e2 = ex * ex + ey * ey
        fx = rho_e * ex - 0.5 * e2 * deps_dx
        fy = rho_e * ey - 0.5 * e2 * deps_dy

        # Reshape to (nx, ny, nz, 1, 2) for 3D compatibility
        # fx, fy have shape (nx, ny), add 3 dims to get (nx, ny, 1, 1, 1)
        fx_expanded = fx[:, :, None, None, None]
        fy_expanded = fy[:, :, None, None, None]
        return jnp.concatenate([fx_expanded, fy_expanded], axis=-1)
