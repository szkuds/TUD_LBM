"""Electric addon — the electric-potential distributions ``h``.

The leaky-dielectric potential is a second lattice Boltzmann equation
(Zhang & Kwok 2005, Eqs. 15-18) carried in ``State.ext["electric"] = ElectricState(h)``.
The electric *force* is a plain force (``electric_force`` or
``coplanar_electric_force`` under the ``force`` kind) that reads ``h``; this
addon only owns ``h``:

* ``init_state``: the linear parallel-plate profile or a harmonic coplanar
  initial guess, depending on the configured force.
* ``post_step``: collide ``h(t)`` with ``tau_h = 3*sigma + 0.5``, where sigma comes
  from the density at the same time level, and stream it to ``h(t+1)``. Both are
  read from the state *before* the step: pairing ``h(t)`` with ``sigma(t+1)`` would
  change the scheme.

**The plates are the solid surfaces of the bottom and top edges** (``PLATES``),
which the config requires to be walls. As for the fluid's half-way bounce-back,
the surface lies half a cell outside the edge row, so the plate distance is
``ny``. The potential is imposed there with the registered ``"bounce-back"``
reflection applied to ``2*w*U_plate - h_col``: since ``w_i = w_opp(i)``, each
incoming ``h_i`` becomes ``-h_col[opp(i)] + 2*w_i*U_plate``. The state therefore
carries no population from outside the domain, and the effective plate does not
move with ``tau_h``. The earlier scheme reset the edge rows to ``w*U_plate``
before streaming, which put the plate at ``1 - tau_h`` cells and left the
streamed edge rows in the state.

The parallel-plate path retains its full-edge voltage reflections. The
coplanar path uses non-periodic, zero-normal-flux electric side walls even
when the fluid is periodic in x. It applies segment voltages at the bottom
and zero-normal-flux reflection at the top; the latter approximates open air
only when the top is far enough away that the normal field has decayed.
"""

from __future__ import annotations
from typing import TYPE_CHECKING
from typing import NamedTuple
import jax.numpy as jnp
from jax.scipy.fft import dct
from jax.scipy.fft import idct
from src.addons.hooks import Hooks
from src.config.boundary import Edge
from src.config.boundary import periodic_axes
from src.operators.force._electric_parallel_plate import PLATES
from src.operators.force._electric_parallel_plate import ElectricParams
from src.operators.force._electric_parallel_plate import equilibrium_h
from src.operators.force._electric_parallel_plate import plate_voltage
from src.operators.force._electric_parallel_plate import rho_to_phi
from src.operators.streaming import build_streaming_fn
from src.registry import addon_operator
from src.registry import get_operators

if TYPE_CHECKING:
    from src.config.simulation_config import SimulationConfig
    from src.operators.force._electric_coplanar import ElectricParams as CoplanarElectricParams
    from src.pipeline.setup import SimulationSetup
    from src.pipeline.state.state import State
    from src.protocols import BoundaryCondition
    from src.protocols import InitStateHook
    from src.protocols import PostStepHook
    from src.protocols import StreamingOperator

#: This addon's ``State.ext`` key, and its registered name.
NAME = "electric"


class ElectricState(NamedTuple):
    """The electric addon's substate, ``State.ext["electric"]``.

    Attributes:
        h: Electric-potential distributions, shape ``(nx, ny, nz, q, 1)``.
    """

    h: jnp.ndarray


def _init_state(params: ElectricParams) -> InitStateHook[ElectricState]:
    def init_state(setup: SimulationSetup) -> ElectricState:
        nx, ny, nz = setup.grid_shape[0], setup.grid_shape[1], setup.grid_shape[2]
        # Linear between the plate surfaces at y = -1/2 and y = ny - 1/2.
        fraction = (jnp.arange(ny) + 0.5) / ny
        y_vals = params.voltage_bottom + (params.voltage_top - params.voltage_bottom) * fraction
        potential = jnp.broadcast_to(y_vals[None, :, None, None, None], (nx, ny, nz, 1, 1))
        return ElectricState(h=equilibrium_h(potential, setup.lattice.w))

    return init_state


def _potential_update(params: ElectricParams, reflect: BoundaryCondition) -> PostStepHook:
    def post_step(setup: SimulationSetup, prev: State, new: State) -> State:
        h = prev.ext[NAME].h
        lattice = setup.lattice
        rho_4d = jnp.sum(prev.f, axis=3, keepdims=True)  # (nx, ny, nz, 1, 1)
        rho_2d = rho_4d[:, :, 0, :, 0]  # Extract spatial slice to (nx, ny, 1)
        conductivity = rho_to_phi(
            rho_2d,
            params.conductivity_liquid,
            params.conductivity_vapour,
        )

        potential = jnp.sum(h, axis=3, keepdims=True)  # (nx, ny, nz, 1, 1)
        h_eq = equilibrium_h(potential, lattice.w)

        tau_e = 3.0 * conductivity[:, :, :, None, None] + 0.5
        omega_e = 1.0 / tau_e
        h_col = (1.0 - omega_e) * h + omega_e * h_eq

        h_next = setup.streaming_fn(h_col, lattice)
        for edge in PLATES:
            h_next = reflect(h_next, 2.0 * lattice.w * plate_voltage(params, edge) - h_col, lattice, edge)

        return new._replace(ext=new.ext | {NAME: ElectricState(h=h_next)})

    return post_step


def _coplanar_init_state(params: CoplanarElectricParams) -> InitStateHook[ElectricState]:
    def init_state(setup: SimulationSetup) -> ElectricState:
        nx, ny, nz = setup.grid_shape
        from src.operators.force._electric_coplanar import bottom_electrode_voltage

        bottom_values = bottom_electrode_voltage(params, nx)

        # Harmonic extension in the cosine basis, giving zero normal derivative
        # at the non-periodic x sides and at the finite-height top boundary.
        mode_indices = jnp.arange(nx)
        coefficients = dct(bottom_values, type=2, norm="ortho")
        wave_numbers = jnp.pi * mode_indices / nx
        y = jnp.arange(ny) + 0.5
        distance = ny - y
        decay = (
            jnp.exp(-wave_numbers[:, None] * y[None, :])
            * (1.0 + jnp.exp(-2.0 * wave_numbers[:, None] * distance[None, :]))
            / (1.0 + jnp.exp(-2.0 * wave_numbers[:, None] * ny))
        )
        potential_2d = idct(coefficients[:, None] * decay, type=2, norm="ortho", axis=0)
        potential = jnp.broadcast_to(potential_2d[:, :, None, None, None], (nx, ny, nz, 1, 1))
        return ElectricState(h=equilibrium_h(potential, setup.lattice.w))

    return init_state


def _coplanar_potential_update(
    params: CoplanarElectricParams,
    reflect: BoundaryCondition,
    stream_potential: StreamingOperator,
) -> PostStepHook:
    def post_step(setup: SimulationSetup, prev: State, new: State) -> State:
        h = prev.ext[NAME].h
        lattice = setup.lattice
        rho_4d = jnp.sum(prev.f, axis=3, keepdims=True)
        rho_2d = rho_4d[:, :, 0, :, 0]
        conductivity = rho_to_phi(
            rho_2d,
            params.conductivity_liquid,
            params.conductivity_vapour,
        )

        potential = jnp.sum(h, axis=3, keepdims=True)
        h_eq = equilibrium_h(potential, lattice.w)
        tau_e = 3.0 * conductivity[:, :, :, None, None] + 0.5
        omega_e = 1.0 / tau_e
        h_col = (1.0 - omega_e) * h + omega_e * h_eq
        h_next = stream_potential(h_col, lattice)

        nx = setup.grid_shape[0]
        from src.operators.force._electric_coplanar import bottom_electrode_mask
        from src.operators.force._electric_coplanar import bottom_electrode_voltage

        electrode_mask = bottom_electrode_mask(nx)[:, None, None, None, None]
        bottom_voltage = bottom_electrode_voltage(params, nx)[:, None, None, None, None]
        voltage_reflection = 2.0 * lattice.w * bottom_voltage - h_col
        bottom_reflected = jnp.where(electrode_mask, voltage_reflection, h_col)
        h_next = reflect(h_next, bottom_reflected, lattice, Edge.BOTTOM)

        # Homogeneous bounce-back imposes zero normal electric flux at the
        # finite-height top boundary; with a sufficiently tall domain this
        # approximates the decayed field in open air.
        h_next = reflect(h_next, h_col, lattice, Edge.TOP)
        # The fluid may wrap periodically in x, but the electric potential
        # uses insulating side walls so field lines cannot cross the sides.
        h_next = reflect(h_next, h_col, lattice, Edge.LEFT)
        h_next = reflect(h_next, h_col, lattice, Edge.RIGHT)
        return new._replace(ext=new.ext | {NAME: ElectricState(h=h_next)})

    return post_step


@addon_operator(name=NAME)
def build_electric_addon(config: SimulationConfig) -> Hooks[ElectricState] | None:
    """The electric-potential hooks, or ``None`` without an electric force section."""
    parallel_section = config.forces.get("electric_force")
    if parallel_section is None:
        coplanar_section = config.forces.get("coplanar_electric_force")
        if coplanar_section is None:
            return None
        from src.operators.force._electric_coplanar import ElectricParams as CoplanarElectricParams

        params = CoplanarElectricParams(**coplanar_section)
        # Import for registration side effect: the lookup below needs "bounce-back".
        import src.operators.boundary

        reflect = get_operators("boundary_condition")["bounce-back"].target
        electric_axes = (False, *periodic_axes(config)[1:])
        stream_potential = build_streaming_fn(electric_axes)
        return Hooks(
            post_step=_coplanar_potential_update(params, reflect, stream_potential),
            init_state=_coplanar_init_state(params),
        )
    # Import for registration side effect: the lookup below needs "bounce-back".
    import src.operators.boundary  # noqa: F401

    params = ElectricParams(**parallel_section)

    reflect = get_operators("boundary_condition")["bounce-back"].target
    return Hooks(post_step=_potential_update(params, reflect), init_state=_init_state(params))
