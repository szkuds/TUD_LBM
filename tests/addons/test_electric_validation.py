"""Validation of the electric potential and force against exact solutions and the literature.

The density is frozen (no flow) and only the electric ``post_step`` runs, as in
``test_electric_smoke.py``. References:

* Ruiz-Gutierrez & Ledesma-Aguilar, Langmuir 35 (2019) 4849, Eqs. 37-43: the potential
  ``h``-LBM is a pseudo-time diffusion with coefficient ``c_s^2 (tau_h - 1/2) = sigma``.
* Feng, Proc. R. Soc. A 455 (1999) / Singh, Bahga & Gupta, Eur. J. Mech. B 74 (2019): a
  leaky-dielectric cylinder of radius ``a`` in a uniform field ``E0`` (``R = sigma_in/sigma_out``,
  ``S = eps_in/eps_out``) has ``E_in = 2 E0 / (R + 1)``, surface charge
  ``q_s = 2 eps_out E0 (R - S) / (R + 1) cos(theta)``, normal traction mode
  ``eps_out E0^2 (R^2 + 1 - 2 S) / (R + 1)^2 cos(2 theta)`` and tangential traction
  ``-2 eps_out E0^2 (R - S) / (R + 1)^2 sin(2 theta)``, ``theta`` measured from the field.
* Lei et al., Langmuir 39 (2023) 12110, section 3.1.2: for a conducting drop the force must not
  depend on the drop's own permittivity.
"""

from __future__ import annotations
from functools import partial
from types import SimpleNamespace
from typing import NamedTuple
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from src.addons._electric import ElectricState
from src.addons._electric import build_electric_addon
from src.config.boundary import pad_modes
from src.config.boundary import periodic_axes
from src.config.simulation_config import SimulationConfig
from src.lattice.lattice import build_lattice
from src.operators.differential import build_differential
from src.operators.force._electric import ElectricForceModule
from src.operators.force._electric import electric_field
from src.operators.force._electric import electric_params
from src.operators.force._electric import equilibrium_h
from src.operators.force._electric import material_property
from src.operators.force._electric import rho_to_phi
from src.operators.streaming import build_streaming_fn
from src.pipeline.state.state import State

RHO_L, RHO_V = 2.0, 0.5
_WALLS = {"bottom": "bounce-back", "top": "bounce-back"}
_CHUNK = 2000


def electric_config(
    nx: int,
    ny: int,
    *,
    conductivity: tuple[float, float],
    permittivity: tuple[float, float],
    voltage: float = 1.0,
) -> SimulationConfig:
    """An electric config between grounded bottom and ``voltage`` top; pairs are ``(liquid, vapour)``."""
    section = {
        "permittivity_liquid": permittivity[0],
        "permittivity_vapour": permittivity[1],
        "conductivity_liquid": conductivity[0],
        "conductivity_vapour": conductivity[1],
        "voltage_bottom": 0.0,
        "voltage_top": voltage,
    }
    # sigma and eps are mapped between the configured phase densities, which [multiphase] carries.
    multiphase = {"eos": "double-well", "kappa": 0.017, "rho_l": RHO_L, "rho_v": RHO_V, "interface_width": 4}
    return SimulationConfig(
        forces={"electric_force": section},
        multiphase=multiphase,
        grid_shape=(nx, ny),
        boundary_conditions=_WALLS,
    )


def cylinder_density(nx: int, ny: int, radius: float, width: float) -> np.ndarray:
    """A liquid disc at the domain centre, tanh profile of *width*; shape ``(nx, ny)``."""
    x, y = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
    r = np.hypot(x - (nx / 2 - 0.5), y - (ny / 2 - 0.5))
    return 0.5 * (RHO_L + RHO_V) - 0.5 * (RHO_L - RHO_V) * np.tanh(2 * (r - radius) / width)


def frozen_state(rho: np.ndarray, potential: np.ndarray) -> State:
    """Populations at rest with density *rho*, and ``h`` at equilibrium with *potential*."""
    lattice = build_lattice("D2Q9")
    nx, ny = rho.shape
    f = lattice.w * jnp.asarray(rho)[:, :, None, None, None]
    h = equilibrium_h(jnp.asarray(potential)[:, :, None, None, None], lattice.w)
    assert f.shape == (nx, ny, 1, lattice.q, 1)
    return State(f=f, t=jnp.array(0), ext={"electric": ElectricState(h=h)})


def linear_potential(config: SimulationConfig) -> np.ndarray:
    """The plate-to-plate linear profile ``init_state`` starts from."""
    nx, ny = config.grid_shape[0], config.grid_shape[1]
    voltage = config.forces["electric_force"]["voltage_top"]
    return np.broadcast_to(voltage * (np.arange(ny) + 0.5) / ny, (nx, ny)).copy()


def cylinder_potential(config: SimulationConfig, radius: float) -> np.ndarray:
    """The exact unbounded potential of a sharp leaky-dielectric cylinder; a start close to the answer.

    ``U = U_mid + E0' r cos(theta) * (2/(R+1) inside, 1 - B a^2/r^2 outside)``, ``B = (R-1)/(R+1)``,
    with ``E0' = voltage / ny`` (the gradient of U along +y).
    """
    section = config.forces["electric_force"]
    nx, ny = config.grid_shape[0], config.grid_shape[1]
    r_s = section["conductivity_liquid"] / section["conductivity_vapour"]
    slope = section["voltage_top"] / ny
    x, y = np.meshgrid(np.arange(nx) - (nx / 2 - 0.5), np.arange(ny) - (ny / 2 - 0.5), indexing="ij")
    r2 = np.maximum(x * x + y * y, 1e-12)
    b = (r_s - 1) / (r_s + 1)
    factor = np.where(r2 < radius**2, 2 / (r_s + 1), 1 - b * radius**2 / r2)
    return 0.5 * section["voltage_top"] + slope * y * factor


def potential_of(state: State) -> np.ndarray:
    return np.asarray(jnp.sum(state.ext["electric"].h, axis=3))[:, :, 0, 0]


def _advance(config: SimulationConfig):
    """A jitted function that applies the electric ``post_step`` *n* times (static *n*)."""
    hooks = build_electric_addon(config)
    assert hooks is not None
    post_step = hooks.post_step
    assert post_step is not None
    setup = SimpleNamespace(
        grid_shape=config.grid_shape,
        lattice=build_lattice("D2Q9"),
        streaming_fn=build_streaming_fn(periodic_axes(config)),
    )

    @partial(jax.jit, static_argnums=1)
    def advance(state: State, n: int) -> State:
        return jax.lax.fori_loop(0, n, lambda _, s: post_step(setup, s, s), state)  # ty: ignore[invalid-argument-type]

    return advance


def relax(config: SimulationConfig, state: State, *, tol: float, max_steps: int) -> tuple[State, int]:
    """Advance until the potential changes by less than *tol* over a chunk; return the steps taken.

    The slowest plate mode decays by a fixed ratio ``r`` per chunk. Once ``r`` is steady (1 %), the
    potential jumps to its geometric limit ``U + dU r / (1 - r)`` (``h += w dU r / (1 - r)``) and
    stepping resumes, so the stop criterion is always met by real steps. The steady state is unique,
    so the jump changes only the time to reach it.
    """
    advance = _advance(config)
    lattice = build_lattice("D2Q9")
    steps, previous, ratios = 0, None, []
    while steps < max_steps:
        new = advance(state, _CHUNK)
        steps += _CHUNK
        change = potential_of(new) - potential_of(state)
        state = new
        if np.abs(change).max() < tol:
            break
        if previous is not None:
            ratios.append(float((change * previous).sum() / (previous * previous).sum()))
        previous = change
        if len(ratios) >= 2 and 0 < ratios[-1] < 1 and abs(ratios[-1] - ratios[-2]) < 0.01 * ratios[-1]:
            r = ratios[-1]
            jump = jnp.asarray(change * r / (1 - r))[:, :, None, None, None]
            h = state.ext["electric"].h + equilibrium_h(jump, lattice.w)  # keeps the non-equilibrium part
            state = state._replace(ext={"electric": ElectricState(h=h)})
            previous, ratios = None, []
    return state, steps


def gradient_of(config: SimulationConfig):
    gradient, _ = build_differential(build_lattice("D2Q9"), pad_modes(config))
    return partial(gradient, ext={})


class CylinderResult(NamedTuple):
    """Measured quantities, each divided by its exact unbounded value."""

    centre_field: float
    quadrant_charge: float
    normal_traction: float
    tangential_traction: float


def exact_cylinder(r_s: float, s: float, e0: float, eps_out: float, radius: float) -> CylinderResult:
    """The unbounded exact values (signed ``e0`` along +y)."""
    return CylinderResult(
        centre_field=2 * e0 / (r_s + 1),
        quadrant_charge=2 * eps_out * e0 * radius * (r_s - s) / (r_s + 1),
        normal_traction=eps_out * e0**2 * (r_s**2 + 1 - 2 * s) / (r_s + 1) ** 2,
        tangential_traction=-2 * eps_out * e0**2 * (r_s - s) / (r_s + 1) ** 2,
    )


def measure_cylinder(
    config: SimulationConfig, state: State, rho: np.ndarray, radius: float, width: float
) -> CylinderResult:
    """Field at the centre, charge in the first quadrant, and the cos/sin(2 theta) traction modes.

    A traction mode is the force density projected on the local normal (tangent), weighted by
    cos(2 theta) (sin(2 theta)), summed over the interface band and divided by ``pi * radius``.
    """
    params = electric_params(config.forces["electric_force"], config.multiphase)
    gradient = gradient_of(config)
    nx, ny = rho.shape
    ex, ey = (np.asarray(c) for c in electric_field(state.ext["electric"].h, gradient, params))
    eps = np.asarray(
        material_property(jnp.asarray(rho), params, params.permittivity_liquid, params.permittivity_vapour)
    )
    flux_x = np.asarray(gradient(jnp.asarray(eps * ex)[:, :, None, None, None]))[:, :, 0, 0, 0]
    flux_y = np.asarray(gradient(jnp.asarray(eps * ey)[:, :, None, None, None]))[:, :, 0, 0, 1]
    charge = flux_x + flux_y
    force = ElectricForceModule.build(
        config.forces["electric_force"], config.grid_shape, config=config, lattice=build_lattice("D2Q9")
    )
    f = np.asarray(force.compute(state, gradient_standard=gradient))[:, :, 0, 0, :]

    xc, yc = nx / 2 - 0.5, ny / 2 - 0.5
    x, y = np.meshgrid(np.arange(nx) - xc, np.arange(ny) - yc, indexing="ij")
    r = np.hypot(x, y)
    theta = np.arctan2(x, y)  # from +y, the field axis
    band = np.abs(r - radius) < 3 * width
    f_n = f[..., 0] * np.sin(theta) + f[..., 1] * np.cos(theta)
    f_t = f[..., 0] * np.cos(theta) - f[..., 1] * np.sin(theta)
    centre = (round(xc), round(yc))
    return CylinderResult(
        centre_field=float(ey[centre]),
        quadrant_charge=float(charge[band & (x > 0) & (y > 0)].sum()),
        normal_traction=float((f_n * np.cos(2 * theta))[band].sum() / (np.pi * radius)),
        tangential_traction=float((f_t * np.sin(2 * theta))[band].sum() / (np.pi * radius)),
    )


class TestRelaxationRate:
    """Ruiz-Gutierrez & Ledesma-Aguilar (2019), Eqs. 37-43: the potential diffuses with coefficient sigma.

    The lowest plate mode ``sin(pi (j + 1/2) / ny)`` vanishes on both plate surfaces and decays as
    ``exp(-sigma (pi / ny)^2 t)``. Its rate sets how far the one-step-per-fluid-step potential lags.
    """

    NX, NY = 4, 64

    @pytest.mark.parametrize("sigma", [0.1, 0.5])
    def test_the_plate_mode_decays_at_the_diffusion_rate(self, sigma):
        config = electric_config(self.NX, self.NY, conductivity=(sigma, sigma), permittivity=(1.0, 1.0))
        mode = np.sin(np.pi * (np.arange(self.NY) + 0.5) / self.NY)
        base = linear_potential(config)
        state = frozen_state(np.ones((self.NX, self.NY)), base + 0.1 * mode[None, :])
        advance = _advance(config)
        start, gap = 2000, 4000
        early = advance(state, start)
        late = advance(early, gap)

        def amplitude(s: State) -> float:
            return float(((potential_of(s) - base)[0] * mode).sum() / (mode * mode).sum())

        rate = np.log(amplitude(early) / amplitude(late)) / gap
        assert rate == pytest.approx(sigma * (np.pi / self.NY) ** 2, rel=0.01)


class TestPropertyMap:
    """The conductivity and permittivity of a phase must not depend on a single cell elsewhere.

    ``rho_to_phi`` maps between the configured phase densities (clipped). Before 2026-12-17 it used
    the field's own minimum and maximum, so one depleted vapour cell (a vapour-pressure dip, a
    checkerboard) changed sigma and eps in every bulk vapour cell.
    """

    def test_one_depleted_cell_leaves_the_bulk_vapour_unchanged(self):
        rho = cylinder_density(64, 64, 16.0, 4.0)
        depleted = rho.copy()
        depleted[0, 0] = 0.5 * RHO_V
        sigma_liquid, sigma_vapour = 30.0, 1.0
        before = np.asarray(rho_to_phi(jnp.asarray(rho), RHO_L, RHO_V, sigma_liquid, sigma_vapour))
        after = np.asarray(rho_to_phi(jnp.asarray(depleted), RHO_L, RHO_V, sigma_liquid, sigma_vapour))
        bulk_vapour = np.abs(rho - RHO_V) < 1e-6
        bulk_vapour[0, 0] = False
        np.testing.assert_allclose(after[bulk_vapour], before[bulk_vapour], rtol=1e-6)


def cylinder_ratios(
    r_s: float,
    s: float,
    *,
    width: float,
    radius: int,
    shape: tuple[int, int],
    sigma_out: float = 1.0,
) -> CylinderResult:
    """Measured / exact for a frozen cylinder, relaxed from the exact unbounded potential."""
    nx, ny = shape
    e0 = 1e-3
    config = electric_config(nx, ny, conductivity=(r_s * sigma_out, sigma_out), permittivity=(s, 1.0), voltage=e0 * ny)
    rho = cylinder_density(nx, ny, radius, width)
    state, _ = relax(config, frozen_state(rho, cylinder_potential(config, radius)), tol=1e-9, max_steps=3_000_000)
    got = measure_cylinder(config, state, rho, radius, width)
    exact = exact_cylinder(r_s, s, -e0, 1.0, radius)  # the field points from the top plate down
    return CylinderResult(*(g / x for g, x in zip(got, exact, strict=True)))


_BOX = (300, 600)  # H/a = 20 at a = 30, as Singh et al. (2019)


@pytest.mark.slow
class TestCylinderLowContrast:
    """R = 2, S = 0.5 (Singh et al. 2019, case i): the field, charge and tractions of the exact solution.

    The diffuse interface leaves a first-order error in W/a: the tangential traction is 4.9 % high
    at W/a = 0.13 and 8.5 % at 0.27 (probe, 2026-12-16).
    """

    @pytest.fixture(scope="class")
    def ratios(self):
        return {a: cylinder_ratios(2.0, 0.5, width=4.0, radius=a, shape=_BOX) for a in (15, 30)}

    def test_the_field_inside_the_drop(self, ratios):
        assert ratios[30].centre_field == pytest.approx(1.0, abs=0.03)

    def test_the_free_charge(self, ratios):
        assert ratios[30].quadrant_charge == pytest.approx(1.0, abs=0.02)

    def test_the_normal_traction(self, ratios):
        assert ratios[30].normal_traction == pytest.approx(1.0, abs=0.02)

    def test_the_tangential_traction(self, ratios):
        assert ratios[30].tangential_traction == pytest.approx(1.0, abs=0.08)

    def test_the_tangential_error_falls_with_the_drop_size(self, ratios):
        assert abs(ratios[30].tangential_traction - 1) < 0.7 * abs(ratios[15].tangential_traction - 1)


@pytest.mark.slow
class TestPlateConfinement:
    """The plates raise the interface traction of a drop; it falls towards the unbounded value as H/a grows."""

    @pytest.fixture(scope="class")
    def normal(self):
        return [
            cylinder_ratios(2.0, 0.5, width=4.0, radius=30, shape=(300, ny)).normal_traction for ny in (171, 300, 600)
        ]

    def test_the_normal_traction_decreases_with_the_plate_distance(self, normal):
        assert normal[0] > normal[1] > normal[2]


@pytest.mark.slow
class TestSteadyStateDependsOnTheRatiosOnly:
    """The steady potential solves div(sigma grad U) = 0, so scaling every sigma must not change it.

    In 1D it does not (exact for any scale). In 2D with a high-conductivity drop it does: at R = 30
    the field inside the drop is 3.9x the exact value at sigma_out = 1 (tau_h 90.5 inside) and 1.5x
    at sigma_out = 0.1 (tau_h 9.5). The water-in-air runs had tau_h 14 (R_s 30) and 30.5 (R_s 100).
    """

    @pytest.mark.xfail(strict=True, reason="the h-LBM steady state depends on tau_h where tau_h is large")
    def test_scaling_both_conductivities_leaves_the_field_unchanged(self):
        small = {
            so: cylinder_ratios(30.0, 4.0, width=4.0, radius=10, shape=(100, 200), sigma_out=so) for so in (1.0, 0.1)
        }
        assert small[1.0].centre_field == pytest.approx(small[0.1].centre_field, rel=0.02)


@pytest.mark.slow
class TestConductorPermittivity:
    """Lei et al. (2023), section 3.1.2: the force on a conducting drop must not depend on its own permittivity.

    At R = 100 the exact normal traction falls by 1.5 % from S = 4 to S = 80. Measured (a = 10, W 4,
    sigma_out 0.1, tau_h 30.5 inside): +4.4 %, 6 % off. At sigma_out = 1 (tau_h 300) the traction
    changes sign, which is the tau_h error of ``TestSteadyStateDependsOnTheRatiosOnly``.
    """

    @pytest.mark.xfail(strict=True, reason="the linear eps map puts (eps_in + eps_out) / 2 where the field peaks")
    def test_the_normal_traction_does_not_follow_the_drop_permittivity(self):
        normal = {}
        for s in (4.0, 80.0):
            ratio = cylinder_ratios(100.0, s, width=4.0, radius=10, shape=(100, 200), sigma_out=0.1)
            normal[s] = ratio.normal_traction * (100.0**2 + 1 - 2 * s)  # back to an absolute traction
        exact = (100.0**2 + 1 - 160) / (100.0**2 + 1 - 8)
        assert normal[80.0] / normal[4.0] == pytest.approx(exact, rel=0.02)
