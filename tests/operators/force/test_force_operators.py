"""Tests for force operators — gravity and electric."""

import math
from types import SimpleNamespace
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from src.addons._electric import ElectricState
from src.config.boundary import pad_modes
from src.config.simulation_config import SimulationConfig
from src.lattice.lattice import build_lattice
from src.pipeline.state.state import State

NX, NY, NZ = 8, 8, 1


@pytest.fixture(scope="module")
def lattice():
    return build_lattice("D2Q9")


@pytest.fixture(scope="module")
def sim_config():
    """Minimal all-periodic config for electric force tests."""
    return SimulationConfig(grid_shape=(NX, NY, NZ))


@pytest.fixture(scope="module")
def two_phase_config():
    """A multiphase config: the electric force maps sigma and eps between its phase densities."""
    return SimulationConfig(grid_shape=(NX, NY, NZ), multiphase=_TWO_PHASES)


@pytest.fixture(scope="module")
def electric_force(lattice, two_phase_config):
    """The bound electric force of a two-phase run."""
    from src.operators.force._electric import ElectricForceModule

    return ElectricForceModule.build(
        {
            "permittivity_liquid": 80.0,
            "permittivity_vapour": 1.0,
            "conductivity_liquid": 0.01,
            "conductivity_vapour": 0.001,
            "applied_voltage": 0.0,
            "voltage_top": 1.0,
            "voltage_bottom": 0.0,
        },
        (NX, NY, NZ),
        config=two_phase_config,
        lattice=lattice,
    )


def make_state(lattice, rho_value=1.0, h=None):
    f = jnp.ones((NX, NY, NZ, lattice.q, 1)) * (rho_value / lattice.q)
    return State(f=f, t=jnp.array(0), ext={} if h is None else {"electric": ElectricState(h=h)})


_ELECTRIC = {
    "permittivity_liquid": 80.0,
    "permittivity_vapour": 1.0,
    "conductivity_liquid": 0.01,
    "conductivity_vapour": 0.001,
    "applied_voltage": 0.0,
    "voltage_top": 1.0,
    "voltage_bottom": 0.0,
}


#: The electric plates are the solid surfaces of these walls.
_PLATES = {"bottom": "bounce-back", "top": "bounce-back"}

#: Two phases for the electric tests: sigma and eps are mapped between these densities.
_TWO_PHASES = {"eos": "double-well", "kappa": 0.02, "rho_l": 5.0, "rho_v": 1.0, "interface_width": 2}

#: A single-phase section: one fluid, the ``_liquid`` keys only.
_SINGLE_PHASE = {
    "permittivity_liquid": 80.0,
    "conductivity_liquid": 0.01,
    "applied_voltage": 0.0,
    "voltage_top": 1.0,
    "voltage_bottom": 0.0,
}


def electric_addon(lattice, section=None):
    """The electric addon's hooks for an ``electric_force`` *section*."""
    from src.addons._electric import build_electric_addon

    config = SimulationConfig(
        forces={"electric_force": dict(section or _ELECTRIC)},
        multiphase=_TWO_PHASES,
        grid_shape=(NX, NY, NZ),
        boundary_conditions=_PLATES,
    )
    hooks = build_electric_addon(config)
    assert hooks is not None
    return hooks


def plain_gradient(lattice, config):
    """The chemical-potential gradient as a force receives it: no ghost fill, ``ext`` bound."""
    from functools import partial
    from src.operators.differential import build_differential

    gradient, _ = build_differential(lattice, pad_modes(config))
    return partial(gradient, ext={})


def make_electric_setup(lattice, electric_force):
    from src.operators.streaming._streaming import stream

    return SimpleNamespace(
        grid_shape=(NX, NY, NZ),
        lattice=lattice,
        streaming_fn=stream,
        forces=(electric_force,),
    )


# =====================================================================
# Gravity force
# =====================================================================


def _gravity(lattice, **force_params):
    """Build the bound plain-gravity force from a config-validated section."""
    from src.operators.force._gravity import GravityForceModule

    cfg = SimulationConfig(forces={"gravity_force": {"force_g": 0.001, **force_params}}, grid_shape=(NX, NY, NZ))
    assert cfg.forces["gravity_force"] is not None
    return GravityForceModule.build(cfg.forces["gravity_force"], (NX, NY, NZ), config=cfg, lattice=lattice)


class TestGravityForce:
    """GravityForceModule build/compute behaviour."""

    def test_template_shape(self, lattice, sim_config):

        template = _gravity(lattice).template
        assert template.shape == (NX, NY, NZ, 1, 2)

    def test_vertical_gravity(self, lattice, sim_config):

        template = _gravity(lattice, inclination_angle_deg=0.0).template
        np.testing.assert_allclose(
            float(template[0, 0, 0, 0, 0]),
            0.0,
            atol=1e-10,
        )
        np.testing.assert_allclose(
            float(template[0, 0, 0, 0, 1]),
            0.001,
            atol=1e-10,
        )

    def test_inclined_gravity(self, lattice, sim_config):

        template = _gravity(lattice, inclination_angle_deg=90.0).template
        np.testing.assert_allclose(
            float(template[0, 0, 0, 0, 0]),
            -0.001,
            atol=1e-10,
        )
        np.testing.assert_allclose(
            float(template[0, 0, 0, 0, 1]),
            0.0,
            atol=1e-10,
        )

    def test_compute_gravity_force_shape(self, lattice, sim_config):

        template = _gravity(lattice)
        state = make_state(lattice, rho_value=1.0)
        force = template.compute(state)
        assert force.shape == (NX, NY, NZ, 1, 2)

    def test_compute_gravity_force_value(self, lattice, sim_config):

        template = _gravity(lattice)
        state = make_state(lattice, rho_value=2.0)
        force = template.compute(state)
        expected = -template.template * 2.0
        np.testing.assert_allclose(
            np.array(force),
            np.array(expected),
            atol=1e-12,
        )

    def test_jittable(self, lattice, sim_config):

        template = _gravity(lattice)
        state = make_state(lattice, rho_value=1.0)
        force = jax.jit(template.compute)(state)
        assert force.shape == (NX, NY, NZ, 1, 2)

    @pytest.mark.parametrize(
        ("t", "expected_fraction"),
        [(100, 0.0), (600, 0.0), (800, 0.25), (1200, 0.75), (1600, 1.0), (5000, 1.0)],
    )
    def test_the_ramp_scales_the_force_between_start_and_finish(self, lattice, t, expected_fraction):
        """The plain gravity force ramps like the masked one; ``ramp_start_t`` is absolute."""
        gravity = _gravity(lattice, inclination_angle_deg=60.0, ramp_start_t=600, ramp_steps=800)
        state = make_state(lattice, rho_value=2.0)._replace(t=jnp.array(t))

        force = jax.jit(gravity.compute)(state)

        np.testing.assert_allclose(np.array(force), -np.array(gravity.template) * 2.0 * expected_fraction, atol=1e-12)

    def test_without_ramp_steps_the_force_is_full_strength_immediately(self, lattice, sim_config):
        gravity = _gravity(lattice)
        assert gravity.ramp_steps is None

        force = gravity.compute(make_state(lattice, rho_value=2.0))

        np.testing.assert_allclose(np.array(force), -np.array(gravity.template) * 2.0, atol=1e-12)


class TestGravityMaskedForce:
    """The weight is a band-limited phase indicator: 0 light, ``drho`` dense.

    One formula covers both topologies. A liquid droplet is driven at
    ``drho*g`` with its vapour ambient left force-free; a vapour bubble is
    itself force-free and the liquid around it carries ``drho*g``, so the
    bubble is buoyed by the resulting pressure gradient rather than having the
    net force injected into its own negligible inertia. Vanishing on the light
    branch rather than the dense one is the whole point: the dense phase can
    sustain a pressure gradient and the light phase cannot.
    """

    RHO_L = 1.0
    RHO_V = 0.33
    DRHO = RHO_L - RHO_V
    FORCE_G = 0.001

    def _config(self, *, rho_l=RHO_L, rho_v=RHO_V, **force_params):
        return SimulationConfig(
            multiphase={
                "eos": "double-well",
                "kappa": 0.02,
                "rho_l": rho_l,
                "rho_v": rho_v,
                "interface_width": 2,
            },
            forces={"gravity_masked_force": {"force_g": self.FORCE_G, **force_params}},
            grid_shape=(NX, NY),
        )

    def _build(self, lattice, *, grid_shape=(NX, NY, NZ), config=None, **force_params):
        """Build from a config-validated section, as ``build_forces`` does."""
        from src.operators.force._gravity_masked import GravityForceModule

        cfg = config if config is not None else self._config(**force_params)
        return GravityForceModule.build(cfg.forces["gravity_masked_force"], grid_shape, config=cfg, lattice=lattice)

    def _state_from_rho_2d(self, lattice, rho_2d, t=0):
        nx, ny = rho_2d.shape
        rho = jnp.asarray(rho_2d.reshape(nx, ny, NZ, 1, 1))
        f = jnp.broadcast_to(rho / lattice.q, (nx, ny, NZ, lattice.q, 1))
        return State(f=f, t=jnp.array(t))

    def _two_phase_state(self, lattice, t=0):
        """Liquid in the left third, vapour in the right third, ``rho_mean`` between."""
        rho_2d = np.full((NX, NY), self.RHO_V)
        rho_2d[: NX // 3, :] = self.RHO_L
        rho_2d[NX // 3 : 2 * NX // 3, :] = 0.5 * (self.RHO_L + self.RHO_V)
        return self._state_from_rho_2d(lattice, rho_2d, t=t)

    @pytest.mark.parametrize(
        ("rho_value", "expected_weight"),
        [
            (RHO_L, DRHO),
            (RHO_V, 0.0),
            (0.5 * (RHO_L + RHO_V), 0.5 * DRHO),
            # Inside the band: linear, and antisymmetric about rho_mean.
            (RHO_V + 0.3 * DRHO, DRHO * 0.25),
            (RHO_L - 0.3 * DRHO, DRHO * 0.75),
            # Outside it: saturated, both above rho_l and below rho_v.
            (RHO_L + 0.2, DRHO),
            (0.2, 0.0),
        ],
    )
    def test_the_weight_is_a_band_limited_phase_indicator(self, lattice, rho_value, expected_weight):
        """Continuous in rho, and flat on both bulk branches."""
        precomputed = self._build(lattice)
        force = precomputed.compute(make_state(lattice, rho_value=rho_value))

        np.testing.assert_allclose(
            np.array(force),
            np.array(-precomputed.template * expected_weight),
            atol=1e-12,
        )

    def test_an_ambient_far_off_its_prescribed_density_is_still_force_free(self, lattice):
        """The regression this band exists for.

        The predecessor weight ``rho - rho_v`` left the ambient accelerating at
        ``(1 - rho_ref/rho_ambient)*g``, which is only ~0 when the prescribed
        density matches the field's own. An equilibrated droplet run measured
        a bulk vapour of 0.0062 against a prescribed ``rho_v = 0.001``, so the
        vapour was driven at 88% of g and, carrying 1/160 of the mass, ran away.
        The band puts its lower edge at ``rho_v + 0.1*drho`` instead, 16x above
        that ambient, so the weight is exactly zero however far the vapour
        density drifts.
        """
        precomputed = self._build(lattice, config=self._config(rho_l=1.0, rho_v=0.001))
        force = np.array(precomputed.compute(make_state(lattice, rho_value=0.0062)))

        np.testing.assert_array_equal(force, 0.0)

    def test_the_dense_phase_is_driven_and_the_light_phase_is_force_free(self, lattice):
        """The force sits where a pressure gradient can balance it.

        This is the fix for bubbles: driving the vapour at ``drho*g`` gave it
        ``drho/rho_v`` times the intended acceleration, and needed a pressure
        difference across the inclusion far exceeding the vapour's absolute
        pressure, so no equilibrium existed and the gas evacuated.
        """
        precomputed = self._build(lattice)
        force = np.array(precomputed.compute(self._two_phase_state(lattice)))
        template = np.array(precomputed.template)

        np.testing.assert_allclose(force[: NX // 3], -template[: NX // 3] * self.DRHO, atol=1e-12)
        np.testing.assert_allclose(force[2 * NX // 3 :], 0.0, atol=1e-12)
        # The interface carries the intermediate weight — no threshold, no tie.
        np.testing.assert_allclose(
            force[NX // 3 : 2 * NX // 3],
            -template[NX // 3 : 2 * NX // 3] * self.DRHO * 0.5,
            atol=1e-12,
        )

    def test_the_force_acts_along_gravity(self, lattice):
        """``_build_gravity_template`` stores ``(-sin, cos)*force_g`` and
        ``compute`` negates it, so gravity acts along ``(sin, -cos)`` — at the
        default theta = 0, straight down, pulling the liquid down.
        """
        force = np.array(self._build(lattice).compute(self._two_phase_state(lattice)))
        gravity_direction = np.array([0.0, -1.0])

        assert float(force[0, 0, 0, 0] @ gravity_direction) == pytest.approx(self.DRHO * self.FORCE_G)
        np.testing.assert_allclose(force[-1, 0, 0, 0], 0.0, atol=1e-12)

    def test_the_inclined_force_acts_along_gravity(self, lattice):

        angle = 50.0
        precomputed = self._build(lattice, inclination_angle_deg=angle)
        liquid = np.array(precomputed.compute(self._two_phase_state(lattice)))[0, 0, 0, 0]

        rad = math.radians(angle)
        gravity = np.array([math.sin(rad), -math.cos(rad)]) * self.FORCE_G
        np.testing.assert_allclose(liquid, gravity * self.DRHO, atol=1e-12)

    def test_the_net_force_over_an_interface_matches_the_masked_form(self, lattice):
        """Smoothing the weight does not change the net force on an inclusion.

        A tanh profile is antisymmetric about ``rho_mean`` and so is the banded
        indicator, since the band is inset by the same amount at both ends. The
        weight it adds on the dense side of the interface is therefore exactly
        what it removes on the light side, reproducing the hard-threshold
        ``drho * (cells above rho_mean)`` — existing droplet runs keep the same
        drive.
        """
        nx, ny, width, centre = 64, 4, 4.0, 32.0
        phi = 0.5 * (1.0 - np.tanh(2.0 * (np.arange(nx) + 0.5 - centre) / width))
        rho_2d = np.repeat((self.RHO_V + self.DRHO * phi)[:, None], ny, axis=1)

        precomputed = self._build(lattice, grid_shape=(nx, ny, NZ))
        force = np.array(precomputed.compute(self._state_from_rho_2d(lattice, rho_2d)))

        masked_cells = np.count_nonzero(rho_2d > 0.5 * (self.RHO_L + self.RHO_V))
        assert force[..., 1].sum() == pytest.approx(-self.FORCE_G * self.DRHO * masked_cells, rel=1e-9)

    @pytest.mark.parametrize(
        ("t", "expected_fraction"),
        [(100, 0.0), (600, 0.0), (800, 0.25), (1200, 0.75), (1600, 1.0), (5000, 1.0)],
    )
    def test_the_ramp_scales_the_force_between_start_and_finish(self, lattice, t, expected_fraction):
        """``ramp_start_t`` is absolute because ``state.t`` survives restarts."""
        precomputed = self._build(lattice, ramp_start_t=600, ramp_steps=800)
        force = np.array(precomputed.compute(self._two_phase_state(lattice, t=t)))
        template = np.array(precomputed.template)

        np.testing.assert_allclose(
            force[: NX // 3],
            -template[: NX // 3] * self.DRHO * expected_fraction,
            atol=1e-12,
        )

    def test_without_ramp_steps_the_force_is_full_strength_immediately(self, lattice):

        precomputed = self._build(lattice)
        assert precomputed.ramp_steps is None

        force = np.array(precomputed.compute(self._two_phase_state(lattice, t=0)))
        template = np.array(precomputed.template)
        np.testing.assert_allclose(force[: NX // 3], -template[: NX // 3] * self.DRHO, atol=1e-12)

    def test_non_positive_ramp_steps_is_rejected_by_the_config(self):
        with pytest.raises(ValueError, match="ramp_steps"):
            self._config(ramp_steps=0)

    def test_compute_without_phase_refs_matches_single_phase(self, lattice):

        single_phase = SimulationConfig(forces={"gravity_masked_force": {"force_g": 0.001}}, grid_shape=(NX, NY))
        precomputed = self._build(lattice, config=single_phase)
        state = make_state(lattice, rho_value=1.2)
        force = precomputed.compute(state)
        expected = -precomputed.template * 1.2
        np.testing.assert_allclose(np.array(force), np.array(expected), atol=1e-12)

    def test_equal_reference_densities_produce_no_force_in_the_bulk(self, lattice, tmp_path):
        """A degenerate rho_l == rho_v leaves a bulk cell unforced.

        The band collapses to zero width, so ``compute`` branches on the
        build-time contrast rather than dividing by that span and producing a
        NaN.
        """
        # A uniform init field measures rho_lo == rho_hi; the config cannot
        # prescribe it (rho_l > rho_v is validated).
        precomputed = self._build(lattice, config=self._init_from_file_config(tmp_path, 1.0, 1.0))
        force = np.array(precomputed.compute(make_state(lattice, rho_value=1.0)))

        assert bool(np.isfinite(force).all())
        np.testing.assert_allclose(force, 0.0, atol=1e-12)

    @staticmethod
    def _init_from_file_config(tmp_path, rho_min, rho_max):
        rho = np.full((NX, NY, NZ, 1, 1), rho_min)
        rho[: NX // 2] = rho_max
        npz_path = tmp_path / "init_state.npz"
        np.savez(npz_path, rho=rho)
        return SimulationConfig(
            multiphase={"eos": "double-well", "kappa": 0.02, "rho_l": 1.0, "rho_v": 0.001, "interface_width": 2},
            forces={"gravity_masked_force": {"force_g": 0.001}},
            grid_shape=(NX, NY),
            init_type="init_from_file",
            init_dir=str(npz_path),
            initialisation={},
        )

    def test_the_band_is_measured_off_the_init_field_when_there_is_one(self, lattice, tmp_path):
        """Prescribed densities are not the field's own.

        ``physical_parameters`` already measures the buoyancy contrast off this
        same NPZ, so reading it here keeps the contrast the force injects equal
        to the one the run's Bond number is reported with.
        """
        from src.operators.force._gravity_masked import _PHASE_BAND

        rho_min, rho_max = 0.0062, 1.01
        precomputed = self._build(lattice, config=self._init_from_file_config(tmp_path, rho_min, rho_max))

        drho = rho_max - rho_min
        assert precomputed.drho == pytest.approx(drho)
        assert precomputed.band_lo == pytest.approx(rho_min + _PHASE_BAND * drho)
        assert precomputed.band_hi == pytest.approx(rho_max - _PHASE_BAND * drho)

    def test_the_band_falls_back_to_the_config_densities_without_an_init_file(self, lattice):
        from src.operators.force._gravity_masked import _PHASE_BAND

        precomputed = self._build(lattice)

        assert precomputed.drho == pytest.approx(self.DRHO)
        assert precomputed.band_lo == pytest.approx(self.RHO_V + _PHASE_BAND * self.DRHO)

    def test_jittable(self, lattice):

        precomputed = self._build(lattice, ramp_start_t=10, ramp_steps=100)
        state = self._two_phase_state(lattice)
        force = jax.jit(precomputed.compute)(state)
        assert force.shape == (NX, NY, NZ, 1, 2)


# =====================================================================
# Electric params
# =====================================================================


class TestElectricParams:
    """ElectricForceModule.build creates a valid NamedTuple pytree."""

    def test_creation(self, lattice, two_phase_config):
        from src.operators.force._electric import ElectricForceModule

        ep = ElectricForceModule.build(
            {
                "permittivity_liquid": 80.0,
                "permittivity_vapour": 1.0,
                "conductivity_liquid": 0.01,
                "conductivity_vapour": 0.001,
                "applied_voltage": 0.0,
                "voltage_top": 0.0,
                "voltage_bottom": 0.0,
            },
            (NX, NY, NZ),
            config=two_phase_config,
            lattice=lattice,
        )
        assert ep.params.permittivity_liquid == 80.0
        assert ep.params.permittivity_vapour == 1.0
        assert (ep.params.rho_liquid, ep.params.rho_vapour) == (5.0, 1.0)

    def test_single_phase_has_one_fluid(self, lattice, sim_config):
        from src.operators.force._electric import ElectricForceModule

        ep = ElectricForceModule.build(_SINGLE_PHASE, (NX, NY, NZ), config=sim_config, lattice=lattice)
        assert ep.params.permittivity_liquid == 80.0
        assert ep.params.permittivity_vapour is None
        assert ep.params.rho_liquid is None

    def test_is_pytree(self, lattice, sim_config):
        from src.operators.force._electric import ElectricForceModule

        ep = ElectricForceModule.build(
            {
                "permittivity_liquid": 80.0,
                "permittivity_vapour": 1.0,
                "conductivity_liquid": 0.01,
                "conductivity_vapour": 0.001,
                "applied_voltage": 0.0,
                "voltage_top": 0.0,
                "voltage_bottom": 0.0,
            },
            (NX, NY, NZ),
            config=sim_config,
            lattice=lattice,
        )
        leaves, treedef = jax.tree_util.tree_flatten(ep)
        ep2 = treedef.unflatten(leaves)
        assert ep2.params.permittivity_liquid == ep.params.permittivity_liquid

    def test_legacy_state_hooks_removed(self):
        from src.operators.force._electric import ElectricForceModule

        assert not hasattr(ElectricForceModule, "init_state")
        assert not hasattr(ElectricForceModule, "update_state")


# =====================================================================
# Electric init_hi
# =====================================================================


class TestElectricFeatureInit:
    """The electric addon's ``init_state`` builds the plate-to-plate potential."""

    def test_shape(self, lattice, electric_force):
        setup = make_electric_setup(lattice, electric_force)
        hi = electric_addon(lattice).init_state(setup).h
        assert hi.shape == (NX, NY, NZ, 9, 1)

    def test_linear_profile(self, lattice, electric_force):
        setup = make_electric_setup(lattice, electric_force)
        hi = electric_addon(lattice).init_state(setup).h
        potential = np.asarray(jnp.sum(hi, axis=3))[:, :, 0, 0]
        # Linear between the plate surfaces half a cell outside rows 0 and NY - 1.
        expected = (np.arange(NY) + 0.5) / NY
        np.testing.assert_allclose(potential, np.broadcast_to(expected, (NX, NY)), atol=1e-12)

    def test_inactive_without_an_electric_force(self, lattice, sim_config):
        from src.addons._electric import build_electric_addon

        assert build_electric_addon(sim_config) is None


# =====================================================================
# Electric force
# =====================================================================


class TestComputeElectricForce:
    """ElectricForceModule.compute returns correct shape and is jittable."""

    def test_shape(self, lattice, sim_config, electric_force):
        setup = make_electric_setup(lattice, electric_force)
        hi = electric_addon(lattice).init_state(setup).h
        state = make_state(lattice, rho_value=1.0, h=hi)

        force = electric_force.compute(state, gradient_standard=plain_gradient(lattice, sim_config))
        assert force.shape == (NX, NY, NZ, 1, 2)

    def test_zero_voltage_zero_force(self, lattice, sim_config, two_phase_config):
        from src.operators.force._electric import ElectricForceModule

        section = {
            "permittivity_liquid": 1.0,
            "permittivity_vapour": 1.0,
            "conductivity_liquid": 0.0,
            "conductivity_vapour": 0.0,
            "applied_voltage": 0.0,
            "voltage_top": 0.0,
            "voltage_bottom": 0.0,
        }
        params = ElectricForceModule.build(section, (NX, NY, NZ), config=two_phase_config, lattice=lattice)
        setup = make_electric_setup(lattice, params)
        hi = electric_addon(lattice, section).init_state(setup).h
        state = make_state(lattice, rho_value=1.0, h=hi)

        force = params.compute(state, gradient_standard=plain_gradient(lattice, sim_config))
        np.testing.assert_allclose(np.array(force), 0.0, atol=1e-10)

    def test_jittable(self, lattice, sim_config, electric_force):
        gradient_standard = plain_gradient(lattice, sim_config)
        setup = make_electric_setup(lattice, electric_force)
        hi = electric_addon(lattice).init_state(setup).h
        state = make_state(lattice, rho_value=1.0, h=hi)

        jitted = jax.jit(lambda s: electric_force.compute(s, gradient_standard=gradient_standard))
        force = jitted(state)
        assert force.shape == (NX, NY, NZ, 1, 2)


# =====================================================================
# Update hi
# =====================================================================


class TestElectricFeatureUpdate:
    """The electric addon's ``post_step`` advances ``h`` from the state before the step."""

    def test_shape(self, lattice, electric_force):
        setup = make_electric_setup(lattice, electric_force)
        addon = electric_addon(lattice)
        hi = addon.init_state(setup).h
        state = make_state(lattice, rho_value=1.0, h=hi)

        state_new = addon.post_step(setup, state, state)
        assert state_new.ext["electric"].h.shape == hi.shape

    def test_reads_the_populations_before_the_step(self, lattice, electric_force):
        """Sigma comes from the same time level as h(t): the previous state's f, not the new one."""
        setup = make_electric_setup(lattice, electric_force)
        addon = electric_addon(lattice)
        # Off equilibrium, so the conductivity-dependent relaxation has something to relax.
        hi = addon.init_state(setup).h.at[:, :, :, 1].add(0.01)
        prev = make_state(lattice, rho_value=1.0, h=hi)
        # Conductivity is mapped between the configured densities 1 and 5, so the
        # other state needs two phases to differ from a uniform one.
        liquid = prev._replace(f=prev.f.at[: NX // 2].multiply(5.0))

        from_prev = addon.post_step(setup, prev, liquid).ext["electric"].h
        from_liquid = addon.post_step(setup, liquid, prev).ext["electric"].h
        assert not np.allclose(np.asarray(from_prev), np.asarray(from_liquid))
        np.testing.assert_array_equal(
            np.asarray(from_prev), np.asarray(addon.post_step(setup, prev, prev).ext["electric"].h)
        )


class TestElectricForceSetupWiring:
    """build_setup wires gradient_standard for electric-force runs.

    Regression guard: the electric force needs the standard gradient closure
    and the electric addon's ``h``. If either were missing, every electric
    compute would raise at step time.
    """

    @pytest.fixture(scope="class")
    def electric_setup(self):
        from src.config.adapter_dict import DictAdapter
        from src.pipeline.setup import build_setup

        config = DictAdapter().load(
            {
                "forces": {
                    "electric_force": {
                        "permittivity_liquid": 80.0,
                        "permittivity_vapour": 1.0,
                        "conductivity_liquid": 0.01,
                        "conductivity_vapour": 0.001,
                        "applied_voltage": 0.0,
                        "voltage_top": 1.0,
                        "voltage_bottom": 0.0,
                    }
                },
                "multiphase": _TWO_PHASES,
                "grid_shape": (NX, NY),
                "boundary_conditions": _PLATES,
                "nt": 10,
            }
        )
        return build_setup(config)

    def test_the_electric_addon_is_active(self, electric_setup):
        assert [name for name, _ in electric_setup.addons] == ["electric"]

    def test_gradient_standard_is_built(self, electric_setup):
        assert electric_setup.gradient_standard is not None
        assert callable(electric_setup.gradient_standard)

    def test_electric_force_is_bound_on_the_setup(self, electric_setup):
        from src.operators.force._electric import ElectricForceModule

        assert [type(force) for force in electric_setup.forces] == [ElectricForceModule]

    def test_total_force_computes_from_setup(self, electric_setup):
        from src.operators.force._force_aggregator import compute_total_force_ext
        from src.pipeline.runner import init_state

        state = init_state(electric_setup)
        total_force = compute_total_force_ext(electric_setup, state)
        assert total_force is not None
        assert total_force.shape == (NX, NY, NZ, 1, 2)
        assert bool(jnp.all(jnp.isfinite(total_force)))


class TestSinglePhaseElectricRun:
    """A single-phase run has one fluid: uniform sigma and eps, no density map, and no electric force.

    With uniform eps the charge div(eps E) and the term E^2 grad(eps) / 2 both vanish, so the
    field acts on nothing; the potential still relaxes between the plates.
    """

    @pytest.fixture(scope="class")
    def run(self):
        from src.config.adapter_dict import DictAdapter
        from src.operators.force._force_aggregator import compute_total_force_ext
        from src.pipeline.runner import init_state
        from src.pipeline.setup import build_setup
        from src.pipeline.step import step

        config = DictAdapter().load(
            {
                "forces": {"electric_force": dict(_SINGLE_PHASE)},
                "grid_shape": (NX, NY),
                "boundary_conditions": _PLATES,
                "nt": 10,
            }
        )
        setup = build_setup(config)
        state = init_state(setup)
        for _ in range(5):
            state = step(setup, state)
        return state, compute_total_force_ext(setup, state)

    def test_the_vapour_keys_are_rejected(self):
        section = dict(_SINGLE_PHASE) | {"permittivity_vapour": 1.0}
        forces = {"electric_force": section}
        with pytest.raises(ValueError, match="single-phase run has one fluid"):
            SimulationConfig(forces=forces, grid_shape=(NX, NY), boundary_conditions=_PLATES)

    def test_the_potential_stays_linear(self, run):
        state, _ = run
        potential = np.asarray(jnp.sum(state.ext["electric"].h, axis=3))[:, :, 0, 0]
        expected = (np.arange(NY) + 0.5) / NY
        np.testing.assert_allclose(potential, np.broadcast_to(expected, (NX, NY)), atol=1e-12)

    def test_the_electric_force_is_zero(self, run):
        _, force = run
        np.testing.assert_allclose(np.asarray(force), 0.0, atol=1e-12)


class TestElectricForceComputeErrors:
    """ElectricForceModule.compute raises TypeError on missing prerequisites."""

    def test_raises_without_gradient_standard(self, lattice, sim_config):
        from src.operators.force._electric import ElectricForceModule

        params = ElectricForceModule.build(
            {
                "permittivity_liquid": 80.0,
                "permittivity_vapour": 1.0,
                "conductivity_liquid": 0.01,
                "conductivity_vapour": 0.001,
                "applied_voltage": 0.0,
                "voltage_top": 0.0,
                "voltage_bottom": 0.0,
            },
            (NX, NY, NZ),
            config=sim_config,
            lattice=lattice,
        )
        state = make_state(lattice)
        with pytest.raises(TypeError, match="gradient_standard is required"):
            params.compute(state)
