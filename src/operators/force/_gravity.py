"""Gravity force module.

Provides a constant-body-force implementation with no auxiliary state, and the
switch-on ramp both gravity forces share (:func:`resolve_ramp`, :func:`ramp_fraction`).

Switching gravity on abruptly leaves the fluid one acoustic crossing behind the
force. In a closed box that launches a standing sound wave, which rings for tens
of thousands of steps and moves an inclusion with it. The optional
``ramp_steps`` / ``ramp_start_t`` pair brings the force up linearly, slowly
enough that the fluid stays quasi-statically balanced. ``ramp_start_t`` is an
*absolute* timestep because ``state.t`` survives restarts.

Usage::

    from src.operators.force import build_forces

    forces = build_forces(config, config.grid_shape, lattice)  # [gravity_force] validated by the config
    force = forces[0].compute(state)
"""

from __future__ import annotations
from typing import TYPE_CHECKING
from typing import Any
from typing import NamedTuple
from typing import Self
import jax.numpy as jnp
from src.registry import force_model

if TYPE_CHECKING:
    from src.config.simulation_config import SimulationConfig
    from src.lattice.lattice import Lattice
    from src.pipeline.state import State


def _build_gravity_template(
    params: dict,
    grid_shape: tuple[int, ...],
    lattice: Lattice,
) -> jnp.ndarray:
    """Build a constant gravity template shared by gravity force variants.

    *params* has passed ``SimulationConfig`` validation against the schema
    registered with the force, so every key is present.
    """
    d = lattice.d
    nx, ny, nz = grid_shape[0], grid_shape[1], grid_shape[2] if len(grid_shape) > 2 else 1  # noqa: PLR2004

    angle_rad = jnp.deg2rad(params["inclination_angle_deg"])
    force_x = params["force_g"] * (-jnp.sin(angle_rad))
    force_y = params["force_g"] * jnp.cos(angle_rad)

    template = jnp.zeros((nx, ny, nz, 1, d))
    template = template.at[:, :, :, 0, 0].set(force_x)
    return template.at[:, :, :, 0, 1].set(force_y)


def resolve_ramp(params: dict[str, Any]) -> tuple[float | None, float]:
    """``(ramp_steps, ramp_start_t)`` of a validated gravity section.

    ``ramp_steps`` is optional (absent means no ramp; the config has checked it is
    positive) and ``ramp_start_t`` is defaulted by the config.
    """
    steps = params.get("ramp_steps")
    return (float(steps) if steps is not None else None), float(params["ramp_start_t"])


def ramp_fraction(t: jnp.ndarray, ramp_steps: float | None, ramp_start_t: float) -> jnp.ndarray | float:
    """Fraction of the full force in effect at timestep *t*.

    ``ramp_steps`` is a build-time value, so an unramped run resolves to the
    Python float ``1.0`` at trace time and puts nothing in the graph.
    """
    if ramp_steps is None:
        return 1.0
    return jnp.clip((t - ramp_start_t) / ramp_steps, 0.0, 1.0)


# ══════════════════════════════════════════════════════════════════════
# ForceOperator protocol — registry-backed module
# ══════════════════════════════════════════════════════════════════════


@force_model(name="gravity_force")
class GravityForceModule(NamedTuple):
    """Constant gravity force, bound to its template (:class:`ForceOperator`).

    Stateless — it uses the default no force state hooks.

    Attributes:
        template: Constant force per unit density, shape ``(nx, ny, nz, 1, d)``.
        ramp_steps: Length of the linear switch-on ramp, or ``None`` for no ramp.
        ramp_start_t: Absolute timestep at which the ramp begins.
    """

    template: jnp.ndarray
    ramp_steps: float | None = None
    ramp_start_t: float = 0.0

    @classmethod
    def build(
        cls,
        params: dict[str, Any],
        grid_shape: tuple[int, ...],
        *,
        config: SimulationConfig,  # noqa: ARG003  # required by ForceOperator protocol
        lattice: Lattice,
    ) -> Self:
        """Build the constant gravity template.

        Args:
            params: The validated ``[gravity_force]`` section: ``force_g``,
                ``inclination_angle_deg`` and ``ramp_start_t`` (defaulted by the
                config), and ``ramp_steps`` when a switch-on ramp is configured.
            grid_shape: Spatial dimensions ``(nx, ny, nz, ...)``.
            config: Full simulation configuration (unused).
            lattice: The simulation lattice (for the velocity dimension).

        Returns:
            The force bound to its template and its switch-on ramp.
        """
        ramp_steps, ramp_start_t = resolve_ramp(params)
        return cls(
            template=_build_gravity_template(params, grid_shape, lattice),
            ramp_steps=ramp_steps,
            ramp_start_t=ramp_start_t,
        )

    def compute(self, state: State, **_kwargs: object) -> jnp.ndarray:
        """Compute gravity force (step-time, jittable).

        Args:
            state: Current simulation :class:`State`. Uses ``state.f`` (to
                compute density) and ``state.t`` (for the switch-on ramp).
            **_kwargs: Differential operators (unused).

        Returns:
            Gravity force field, shape ``(nx, ny, nz, 1, d)``.
        """
        rho = jnp.sum(state.f, axis=-2, keepdims=True)
        return -self.template * ramp_fraction(state.t, self.ramp_steps, self.ramp_start_t) * rho
