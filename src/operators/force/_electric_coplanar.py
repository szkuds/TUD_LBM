"""Coplanar electric (leaky-dielectric) force module.

Implements the leaky-dielectric model for electric-field-induced
forces in multiphase flows.  The electric potential is solved via
a secondary lattice Boltzmann sub-step (distribution ``hi``).
The bottom boundary has two equal-width electrode segments separated by
one insulating lattice node; left/right boundaries are periodic.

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

    The parameters are assembled from the ``[coplanar_electric_force]``
    configuration section. This NamedTuple is a valid
    JAX pytree and can be stored inside the simulation setup.

    Attributes:
        permittivity_liquid: Relative permittivity of the liquid phase.
        permittivity_vapour: Relative permittivity of the vapour phase.
        conductivity_liquid: Electrical conductivity of the liquid phase.
        conductivity_vapour: Electrical conductivity of the vapour phase.
        applied_voltage: Applied voltage across the domain (top - bottom).
        voltage_left: Potential on the left bottom electrode, before the gap node.
        voltage_right: Potential on the right bottom electrode, after the gap node.

    Note:
        The gradient closure is not stored here. ``compute`` receives
        ``gradient_standard`` as a keyword argument, injected per step
        by the force pipeline.
    """

    permittivity_liquid: float
    permittivity_vapour: float
    conductivity_liquid: float
    conductivity_vapour: float
    applied_voltage: float
    voltage_left: float
    voltage_right: float


# ══════════════════════════════════════════════════════════════════════
# Implementation — step-time helpers (jittable)
# ══════════════════════════════════════════════════════════════════════


def rho_to_phi(
    rho: jnp.ndarray,
    phi_liquid: float,
    phi_vapour: float,
) -> jnp.ndarray:
    """Interpolate a phase property between liquid and vapour values.

    The interpolation fraction is derived from density and clipped to [0, 1].
    """
    rho_mean = jnp.mean(rho)
    upper_mask = rho > rho_mean
    lower_mask = rho <= rho_mean

    upper_count = jnp.sum(upper_mask)
    lower_count = jnp.sum(lower_mask)
    safe_upper_count = jnp.where(upper_count > 0, upper_count, 1)
    safe_lower_count = jnp.where(lower_count > 0, lower_count, 1)
    rho_above = jnp.sum(jnp.where(upper_mask, rho, 0.0)) / safe_upper_count
    rho_under = jnp.sum(jnp.where(lower_mask, rho, 0.0)) / safe_lower_count
    rho_range = jnp.where(upper_count > 0, rho_above - rho_under, 1.0)

    frac = jnp.clip(
        (rho - rho_under) / rho_range,
        0.0,
        1.0,
    )

    interpolated = frac * phi_liquid + (1.0 - frac) * phi_vapour
    return jnp.where(upper_count > 0, interpolated, phi_vapour)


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


def bottom_electrode_mask(nx: int) -> jnp.ndarray:
    """Return true for electrode nodes, leaving the central node as an insulating gap."""
    return jnp.arange(nx) != nx // 2


def bottom_electrode_voltage(params: ElectricParams, nx: int) -> jnp.ndarray:
    """Return electrode voltages, using their mean as an initial value at the gap."""
    x = jnp.arange(nx)
    return jnp.where(
        x < nx // 2,
        params.voltage_left,
        jnp.where(x > nx // 2, params.voltage_right, 0.5 * (params.voltage_left + params.voltage_right)),
    )


def _insulated_side_gradient(field: jnp.ndarray, gradient: DifferentialOperator) -> jnp.ndarray:
    """Apply the configured gradient with mirrored x ghost cells instead of periodic wrap."""
    side_padded = jnp.concatenate((field[:1], field, field[-1:]), axis=0)
    return gradient(side_padded)[1:-1]


def electric_field(
    h: jnp.ndarray,
    gradient: DifferentialOperator,
    params: ElectricParams,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """The electric field ``E = -grad(U)`` of the potential ``U = sum_i h_i``.

    The bottom ghost row mirrors the potential through the segmented electrode
    voltage. The top ghost row copies the last interior row, imposing a
    zero-normal-field approximation to a distant open-air boundary. The
    normal field is also set to zero on the non-periodic electric side walls.

    Args:
        h: Electric-potential distributions, shape ``(nx, ny, nz, q, 1)``.
        gradient: The gradient the force uses (``gradient_standard``).
        params: The electric parameters (the segmented electrode voltages).

    Returns:
        ``(ex, ey)``, each of shape ``(nx, ny)``, on the first z slice.
    """
    potential = jnp.sum(h, axis=3, keepdims=True)[:, :, :1, :, :]  # (nx, ny, 1, 1, 1)
    nx = potential.shape[0]
    electrode_mask = bottom_electrode_mask(nx)[:, None, None, None, None]
    bottom_voltage = bottom_electrode_voltage(params, nx)[:, None, None, None, None]
    reflected = 2.0 * bottom_voltage - potential[:, :1]
    below = jnp.where(electrode_mask, reflected, potential[:, :1])
    above = potential[:, -1:]
    extended = jnp.concatenate([below, potential, above], axis=1)
    grad_potential = _insulated_side_gradient(extended, gradient)[:, 1:-1]  # (nx, ny, 1, 1, 2)
    ex = -grad_potential[:, :, 0, 0, 0]
    ey = -grad_potential[:, :, 0, 0, 1]
    ex = ex.at[0, :].set(0.0).at[-1, :].set(0.0)
    return ex, ey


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
            config: Full simulation configuration (unused by this operator).
            lattice: Simulation lattice (unused, but required by protocol).

        Returns:
            The force bound to its :class:`ElectricParams`.
        """
        return cls(
            params=ElectricParams(
                **params,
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
            self.params.permittivity_liquid,
            self.params.permittivity_vapour,
        )

        ex, ey = electric_field(state.ext["electric"].h, grad, self.params)

        # Gradient of permittivity - broadcast epsilon to (nx, ny, 1, 1, 1)
        epsilon_3d = epsilon_2d[:, :, None, None, None]  # (nx, ny, 1, 1, 1)
        grad_eps = _insulated_side_gradient(epsilon_3d, grad)
        deps_dx = grad_eps[:, :, 0, 0, 0]
        deps_dy = grad_eps[:, :, 0, 0, 1]

        # Divergence of (epsilon * E):  d(eps*ex)/dx + d(eps*ey)/dy
        eps_ex = epsilon_2d * ex
        eps_ey = epsilon_2d * ey

        # Broadcast for gradient
        eps_ex_3d = eps_ex[:, :, None, None, None]  # (nx, ny, 1, 1, 1)
        eps_ey_3d = eps_ey[:, :, None, None, None]  # (nx, ny, 1, 1, 1)

        grad_eps_ex = _insulated_side_gradient(eps_ex_3d, grad)
        grad_eps_ey = _insulated_side_gradient(eps_ey_3d, grad)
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
