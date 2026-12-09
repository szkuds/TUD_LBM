"""Tests for src/pipeline/runner.py.

Merged from:
  - tests/runner/test_step_and_run.py   : init_state, IO callbacks, streaming IO
  - tests/runner/test_pure_step_and_run.py : pure step functions, lax.scan runner
  - tests/runner/test_t_from_snapshot.py : _t_from_snapshot branch coverage
"""

from __future__ import annotations
from functools import partial
from pathlib import Path
from types import SimpleNamespace
import jax
import jax.numpy as jnp
import numpy as np
from src.config.simulation_config import SimulationConfig
from src.lattice.lattice import build_lattice
from src.pipeline.runner import _t_from_snapshot
from src.pipeline.runner import init_state
from src.pipeline.setup import build_setup
from src.pipeline.step import observe
from src.pipeline.step import step
from src.protocols import InitialFields
from tests.support.config import merge_overrides

# =====================================================================
# Helpers
# =====================================================================

NX, NY, NZ = 8, 8, 1


def _single_phase_setup():
    """Return a SimulationSetup for a tiny single-phase grid."""
    cfg = SimulationConfig(grid_shape=(NX, NY), tau=0.8, nt=10)
    return build_setup(cfg)


def _sp_setup():
    """Build a tiny single-phase SimulationSetup (alias)."""
    return _single_phase_setup()


def _sp_setup_with_gravity():
    """Build a tiny single-phase setup with gravity enabled."""
    cfg = SimulationConfig(
        forces={"gravity_force": {"force_g": 1e-6, "inclination_angle_deg": 10.0}},
        grid_shape=(NX, NY, NZ),
        tau=0.8,
        nt=10,
    )
    return build_setup(cfg)


def _mp_setup():
    """Build a tiny multiphase SimulationSetup."""
    cfg = SimulationConfig(
        multiphase={"eos": "double-well", "kappa": 0.017, "rho_l": 1.0, "rho_v": 0.33, "interface_width": 4},
        grid_shape=(16, 16),
        tau=0.99,
        nt=5,
    )
    return build_setup(cfg)


def _mp_setup_with_gravity():
    """Build a tiny multiphase setup with gravity enabled."""
    cfg = SimulationConfig(
        multiphase={"eos": "double-well", "kappa": 0.017, "rho_l": 1.0, "rho_v": 0.33, "interface_width": 4},
        forces={"gravity_force": {"force_g": 1e-6, "inclination_angle_deg": 10.0}},
        grid_shape=(16, 16),
        tau=0.99,
        nt=5,
    )
    return build_setup(cfg)


def _cfg(**kwargs) -> SimulationConfig:
    base = {"grid_shape": (8, 8), "tau": 0.8, "nt": 10}
    merge_overrides(base, kwargs)
    return SimulationConfig(**base)  # ty: ignore[invalid-argument-type]


# =====================================================================
# init_state
# =====================================================================


class TestInitState:
    """State initialisation."""

    def test_rest_equilibrium(self):
        setup = _single_phase_setup()
        state = init_state(setup)
        assert state.f.shape == (8, 8, 1, 9, 1)
        assert observe(setup, state).rho.shape == (8, 8, 1, 1, 1)
        np.testing.assert_allclose(float(jnp.sum(observe(setup, state).rho)), 64.0, rtol=1e-5)

    def test_custom_f(self):
        setup = _single_phase_setup()
        f_custom = jnp.ones((8, 8, 1, 9, 1)) * 0.5
        state = init_state(setup, f=f_custom)
        np.testing.assert_allclose(state.f, f_custom)

    def test_single_phase_step_writes_ideal_gas_pressure(self):
        """The observed pressure is the macroscopic operator's ``cs^2 * rho``."""
        from src.pipeline.runner import run

        setup = _single_phase_setup()
        final_state, _ = run(setup, init_state(setup), nt=2)
        assert observe(setup, final_state).pressure is not None
        np.testing.assert_allclose(
            np.asarray(observe(setup, final_state).pressure),
            np.asarray(observe(setup, final_state).rho) / 3.0,
            rtol=1e-6,
        )

    def test_multiphase_step_writes_eos_pressure(self):
        """The observed pressure is the EOS bulk pressure of the observed density."""
        from src.operators.macroscopic.eos import build_pressure_fn
        from src.pipeline.runner import run

        setup = _mp_setup()
        final_state, _ = run(setup, init_state(setup), nt=2)
        assert observe(setup, final_state).pressure is not None
        assert setup.multiphase_params is not None
        expected = build_pressure_fn(setup.multiphase_params)(observe(setup, final_state).rho)
        np.testing.assert_allclose(np.asarray(observe(setup, final_state).pressure), np.asarray(expected), rtol=1e-6)

    def test_resume_timestep_parsed_from_snapshot_name(self):
        cfg = SimulationConfig(
            grid_shape=(8, 8),
            tau=0.8,
            nt=10,
            init_type="init_from_file",
            init_dir="/tmp/timestep_50000.npz",
        )
        setup = build_setup(cfg)
        f_custom = jnp.ones((8, 8, 1, 9, 1)) * 0.5
        state = init_state(setup, f=f_custom)
        assert int(state.t) == 50000

    def test_resume_timestep_falls_back_to_zero_for_nonconforming_name(self):
        cfg = SimulationConfig(
            grid_shape=(8, 8),
            tau=0.8,
            nt=10,
            init_type="init_from_file",
            init_dir="/tmp/latest_snapshot.npz",
        )
        setup = build_setup(cfg)
        f_custom = jnp.ones((8, 8, 1, 9, 1)) * 0.5
        state = init_state(setup, f=f_custom)
        assert int(state.t) == 0

    def test_run_advances_from_resumed_timestep(self):
        from src.pipeline.runner import run

        cfg = SimulationConfig(
            grid_shape=(8, 8),
            tau=0.8,
            nt=10,
            init_type="init_from_file",
            init_dir="/tmp/timestep_12.npz",
        )
        setup = build_setup(cfg)
        f_custom = jnp.ones((8, 8, 1, 9, 1)) * 0.5
        state = init_state(setup, f=f_custom)
        final_state, _ = run(setup, state, nt=3)
        assert int(final_state.t) == 15

    def test_t_from_snapshot_returns_zero_for_non_digit_suffix(self):
        cfg = SimulationConfig(
            grid_shape=(8, 8),
            tau=0.8,
            nt=10,
            init_type="init_from_file",
            init_dir="/tmp/timestep_12a.npz",
        )
        assert int(_t_from_snapshot(cfg)) == 0


# =====================================================================
# _t_from_snapshot — full branch coverage
# =====================================================================


class TestTFromSnapshot:
    """All branches of _t_from_snapshot."""

    def test_non_init_from_file_returns_zero(self):
        cfg = _cfg(init_type="standard")
        assert int(_t_from_snapshot(cfg)) == 0

    def test_init_from_file_no_init_dir_returns_zero(self):
        cfg = SimpleNamespace(init_type="init_from_file", init_dir=None)
        assert int(_t_from_snapshot(cfg)) == 0  # ty: ignore[invalid-argument-type]

    def test_stem_without_timestep_prefix_returns_zero(self, tmp_path):
        npz = tmp_path / "snapshot_1000.npz"
        npz.write_bytes(b"")
        cfg = _cfg(init_type="init_from_file", init_dir=str(npz))
        assert int(_t_from_snapshot(cfg)) == 0

    def test_stem_with_non_digit_suffix_returns_zero(self, tmp_path):
        npz = tmp_path / "timestep_abc.npz"
        npz.write_bytes(b"")
        cfg = _cfg(init_type="init_from_file", init_dir=str(npz))
        assert int(_t_from_snapshot(cfg)) == 0

    def test_valid_timestep_stem_returns_correct_t(self, tmp_path):
        npz = tmp_path / "timestep_500.npz"
        npz.write_bytes(b"")
        cfg = _cfg(init_type="init_from_file", init_dir=str(npz))
        assert int(_t_from_snapshot(cfg)) == 500

    def test_timestep_zero_stem(self, tmp_path):
        npz = tmp_path / "timestep_0.npz"
        npz.write_bytes(b"")
        cfg = _cfg(init_type="init_from_file", init_dir=str(npz))
        assert int(_t_from_snapshot(cfg)) == 0


# =====================================================================
# IO callbacks
# =====================================================================


class TestIOCallbacks:
    """IO callback utilities."""

    def test_state_to_numpy(self):
        from src.simulation_io.callbacks import _state_to_numpy

        setup = _single_phase_setup()
        state = init_state(setup)
        np_dict = _state_to_numpy(state, observe(setup, state))
        assert isinstance(np_dict, dict)
        assert "f" in np_dict
        assert isinstance(np_dict["f"], np.ndarray)


# =====================================================================
# Streaming I/O via io_handler
# =====================================================================


class TestStreamingIO:
    """run() with io_handler streams snapshots to disk."""

    def _make_io(self, tmp_path):
        """Build a SimulationIO that writes numpy files to *tmp_path*."""
        from src.simulation_io import SimulationIO

        return SimulationIO(
            base_dir=str(tmp_path),
            output_format="numpy",
        )

    def test_trajectory_is_none_with_io_handler(self, tmp_path):
        from src.pipeline.runner import run

        setup = _single_phase_setup()
        state = init_state(setup)
        io = self._make_io(tmp_path)

        final, trajectory = run(setup, state, nt=5, save_interval=2, io_handler=io)
        assert int(final.t) == 5
        assert trajectory is None

    def test_files_written_at_correct_steps(self, tmp_path):
        from src.pipeline.runner import run

        setup = _single_phase_setup()
        state = init_state(setup)
        io = self._make_io(tmp_path)

        run(setup, state, nt=6, save_interval=2, io_handler=io)

        files = sorted(p.name for p in Path(io.data_dir).iterdir())
        assert len(files) >= 1
        assert all(f.endswith(".npz") for f in files)

    def test_save_fields_filters_keys(self, tmp_path):
        from src.pipeline.runner import run

        setup = _single_phase_setup()
        state = init_state(setup)
        io = self._make_io(tmp_path)

        run(setup, state, nt=4, save_interval=2, io_handler=io, save_fields=("rho",))

        files = sorted(p.name for p in Path(io.data_dir).iterdir())
        assert len(files) >= 1

        data = np.load(str(Path(io.data_dir) / files[0]))
        assert "rho" in data.files
        assert "f" not in data.files
        assert "u" not in data.files

    def test_skip_interval_suppresses_early_saves(self, tmp_path):
        from src.pipeline.runner import run

        setup = _single_phase_setup()
        state = init_state(setup)
        io = self._make_io(tmp_path)

        run(setup, state, nt=8, save_interval=1, io_handler=io, skip_interval=3)

        files = sorted(p.name for p in Path(io.data_dir).iterdir())
        assert len(files) == 5
        assert files[0] == "timestep_4.npz"

    def test_backward_compat_no_io_handler(self):
        from src.pipeline.runner import run

        setup = _single_phase_setup()
        state = init_state(setup)

        final, trajectory = run(setup, state, nt=5)
        assert trajectory is not None
        assert trajectory.f.shape[0] == 5
        assert int(final.t) == 5


# =====================================================================
# source (force source term)
# =====================================================================


class TestSource:
    """``source`` computes a well-balanced forcing source term."""

    @staticmethod
    def _build_gradient_closure(lattice):
        from src.operators.differential import build_differential

        gradient, _ = build_differential(lattice, ("wrap", "wrap", "wrap", "wrap"))
        return partial(gradient, ext={})

    def test_shape(self):
        from src.operators.source_term._source_well_balanced import compute_source

        lattice = build_lattice("D2Q9")
        gradient = self._build_gradient_closure(lattice)
        rho = jnp.ones((NX, NY, NZ, 1, 1))
        u = jnp.zeros((NX, NY, NZ, 1, 2))
        force = jnp.ones((NX, NY, NZ, 1, 2)) * 0.001

        src = compute_source(rho, u, force, lattice, gradient=gradient)
        assert src.shape == (NX, NY, NZ, 9, 1)

    def test_zero_force_zero_source(self):
        from src.operators.source_term._source_well_balanced import compute_source

        lattice = build_lattice("D2Q9")
        gradient = self._build_gradient_closure(lattice)
        rho = jnp.ones((NX, NY, NZ, 1, 1))
        u = jnp.zeros((NX, NY, NZ, 1, 2))
        force = jnp.zeros((NX, NY, NZ, 1, 2))

        src = compute_source(rho, u, force, lattice, gradient=gradient)
        np.testing.assert_allclose(np.array(src), 0.0, atol=1e-10)

    def test_jittable(self):
        from src.operators.source_term._source_well_balanced import compute_source

        lattice = build_lattice("D2Q9")
        gradient = self._build_gradient_closure(lattice)
        rho = jnp.ones((NX, NY, NZ, 1, 1))
        u = jnp.zeros((NX, NY, NZ, 1, 2))
        force = jnp.ones((NX, NY, NZ, 1, 2)) * 0.001

        jitted = jax.jit(partial(compute_source, lattice=lattice, gradient=gradient))
        src = jitted(rho, u, force)
        assert src.shape == (NX, NY, NZ, 9, 1)

    def test_source_sums_to_zero(self):
        from src.operators.source_term._source_well_balanced import compute_source

        lattice = build_lattice("D2Q9")
        gradient = self._build_gradient_closure(lattice)
        rho = jnp.ones((NX, NY, NZ, 1, 1))
        u = jnp.zeros((NX, NY, NZ, 1, 2))
        force = jnp.ones((NX, NY, NZ, 1, 2)) * 0.01

        src = compute_source(rho, u, force, lattice, gradient=gradient)
        src_sum = jnp.sum(src, axis=-2)
        np.testing.assert_allclose(np.array(src_sum), 0.0, atol=1e-6)


# =====================================================================
# step_single_phase (pure function API)
# =====================================================================


class TestStepSinglePhasePure:
    """``step_single_phase`` advances the state using pure functions."""

    def test_increments_t(self):
        setup = _sp_setup()
        state = init_state(setup)
        new_state = step(setup, state)
        assert int(new_state.t) == 1

    def test_preserves_shape(self):
        setup = _sp_setup()
        state = init_state(setup)
        new_state = step(setup, state)

        assert new_state.f.shape == state.f.shape
        assert observe(setup, new_state).rho.shape == observe(setup, state).rho.shape
        assert observe(setup, new_state).u.shape == observe(setup, state).u.shape

    def test_no_nan(self):
        setup = _sp_setup()
        state = init_state(setup)
        new_state = step(setup, state)

        assert not jnp.isnan(new_state.f).any()
        assert not jnp.isnan(observe(setup, new_state).rho).any()

    def test_output_is_state(self):
        from src.pipeline.state import State

        setup = _sp_setup()
        state = init_state(setup)
        new_state = step(setup, state)
        assert isinstance(new_state, State)

    def test_rest_equilibrium_unchanged(self):
        setup = _sp_setup()
        state = init_state(setup)
        new_state = step(setup, state)

        np.testing.assert_allclose(np.array(observe(setup, new_state).rho), 1.0, atol=1e-5)

    def test_mass_conservation(self):
        setup = _sp_setup()
        state = init_state(setup)
        new_state = step(setup, state)

        mass_before = float(jnp.sum(state.f))
        mass_after = float(jnp.sum(new_state.f))
        np.testing.assert_allclose(mass_before, mass_after, rtol=1e-6)

    def test_multiple_steps_stable(self):
        setup = _sp_setup()
        state = init_state(setup)

        for _ in range(5):
            state = step(setup, state)

        assert not jnp.isnan(state.f).any()
        assert int(state.t) == 5

    def test_observes_force_ext_when_forces_active(self):
        setup = _sp_setup_with_gravity()
        state = init_state(setup)
        new_state = step(setup, state)

        force_ext = observe(setup, new_state).force_ext
        assert force_ext is not None
        assert force_ext.shape == (NX, NY, NZ, 1, 2)
        assert not np.allclose(np.array(force_ext), 0.0)

    def test_force_ext_does_not_accumulate_between_steps(self):
        setup = _sp_setup_with_gravity()
        state0 = init_state(setup)

        state1 = step(setup, state0)
        state2 = step(setup, state1)

        np.testing.assert_allclose(
            np.array(observe(setup, state2).force_ext),
            np.array(observe(setup, state1).force_ext),
            rtol=1e-6,
            atol=1e-12,
        )


# =====================================================================
# step_multiphase (pure function API)
# =====================================================================


class TestStepMultiphasePure:
    """``step_multiphase`` advances multiphase state using pure functions."""

    def test_increments_t(self):
        setup = _mp_setup()
        state = init_state(setup)
        new_state = step(setup, state)
        assert int(new_state.t) == 1

    def test_preserves_shape(self):
        setup = _mp_setup()
        state = init_state(setup)
        new_state = step(setup, state)

        assert new_state.f.shape == state.f.shape
        assert observe(setup, new_state).rho.shape == observe(setup, state).rho.shape

    def test_no_nan(self):
        setup = _mp_setup()
        state = init_state(setup)
        new_state = step(setup, state)

        assert not jnp.isnan(new_state.f).any()

    def test_produces_force(self):
        setup = _mp_setup()
        state = init_state(setup)
        new_state = step(setup, state)

        force = observe(setup, new_state).force
        assert force is not None
        assert force.shape == (16, 16, 1, 1, 2)

    def test_observes_force_ext_when_forces_active(self):
        setup = _mp_setup_with_gravity()
        state = init_state(setup)
        new_state = step(setup, state)

        force_ext = observe(setup, new_state).force_ext
        assert force_ext is not None
        assert force_ext.shape == (16, 16, 1, 1, 2)
        assert not np.allclose(np.array(force_ext), 0.0)

    def test_force_ext_does_not_accumulate_between_steps(self):
        setup = _mp_setup_with_gravity()
        state0 = init_state(setup)

        state1 = step(setup, state0)
        state2 = step(setup, state1)

        np.testing.assert_allclose(
            np.array(observe(setup, state2).force_ext),
            np.array(observe(setup, state1).force_ext),
            rtol=1e-6,
            atol=1e-12,
        )


# =====================================================================
# setup.step convenience method
# =====================================================================


class TestSetupStep:
    """One ``step`` serves every phase; the setup decides what it does."""

    def test_single_phase_via_setup(self):
        setup = _sp_setup()
        state = init_state(setup)
        new_state = step(setup, state)
        assert int(new_state.t) == 1

    def test_multiphase_via_setup(self):
        setup = _mp_setup()
        state = init_state(setup)
        new_state = step(setup, state)
        assert int(new_state.t) == 1


class TestRunPure:
    """``run_pure`` executes multiple steps via lax.scan."""

    def test_trajectory_mode(self):
        from src.pipeline.runner import run

        setup = _sp_setup()
        state = init_state(setup)

        final_state, trajectory = run(setup, state, nt=5)

        assert int(final_state.t) == 5
        assert trajectory is not None
        assert trajectory.f.shape[0] == 5

    def test_final_state_no_nan(self):
        from src.pipeline.runner import run

        setup = _sp_setup()
        state = init_state(setup)

        final_state, _ = run(setup, state, nt=3)

        assert not jnp.isnan(final_state.f).any()
        assert not jnp.isnan(observe(setup, final_state).rho).any()

    def test_multiphase_trajectory(self):
        from src.pipeline.runner import run

        setup = _mp_setup()
        state = init_state(setup)

        final_state, trajectory = run(setup, state, nt=3)

        assert int(final_state.t) == 3
        assert trajectory is not None
        assert trajectory.f.shape[0] == 3

    def test_save_interval(self):
        from src.pipeline.runner import run

        setup = _sp_setup()
        state = init_state(setup)

        final_state, trajectory = run(setup, state, nt=10, save_interval=5)

        assert int(final_state.t) == 10
        assert trajectory is not None
        assert trajectory.f.shape[0] == 2

    def test_mass_conservation_over_trajectory(self):
        from src.pipeline.runner import run

        setup = _sp_setup()
        state = init_state(setup)

        final_state, _trajectory = run(setup, state, nt=5)

        initial_mass = float(jnp.sum(state.f))
        final_mass = float(jnp.sum(final_state.f))
        np.testing.assert_allclose(initial_mass, final_mass, rtol=1e-5)

    def test_trajectory_t_increases(self):
        from src.pipeline.runner import run

        setup = _sp_setup()
        state = init_state(setup)

        _, trajectory = run(setup, state, nt=5)

        assert trajectory is not None
        ts = np.array(trajectory.t)
        np.testing.assert_array_equal(ts, np.arange(1, 6))

    def test_rest_equilibrium_stable(self):
        from src.pipeline.runner import run

        setup = _sp_setup()
        state = init_state(setup)

        final_state, _ = run(setup, state, nt=10)

        np.testing.assert_allclose(np.array(observe(setup, final_state).rho), 1.0, atol=1e-5)


# =====================================================================
# Bounce-back step with pure functions
# =====================================================================


class TestStepWithBounceBack:
    """Pure-function step works with non-trivial BCs."""

    def test_bounce_back_step(self):
        cfg = SimulationConfig(
            grid_shape=(NX, NY),
            tau=0.8,
            nt=5,
            boundary_conditions={
                "top": "bounce-back",
                "bottom": "bounce-back",
                "left": "periodic",
                "right": "periodic",
            },
        )
        setup = build_setup(cfg)
        state = init_state(setup)

        new_state = step(setup, state)

        assert new_state.f.shape == state.f.shape
        assert not jnp.isnan(new_state.f).any()

    def test_bounce_back_run(self):
        from src.pipeline.runner import run

        cfg = SimulationConfig(
            grid_shape=(NX, NY, NZ),
            tau=0.8,
            nt=5,
            boundary_conditions={
                "top": "bounce-back",
                "bottom": "bounce-back",
                "left": "periodic",
                "right": "periodic",
            },
        )
        setup = build_setup(cfg)
        state = init_state(setup)

        final_state, _trajectory = run(setup, state, nt=5)

        assert int(final_state.t) == 5
        assert not jnp.isnan(final_state.f).any()


# =====================================================================
# Backward compat: existing legacy API still works
# =====================================================================


class TestLegacyAPIUnchanged:
    """The ``step(setup, state)`` functional API works."""

    def test_legacy_step_still_works(self):
        cfg = SimulationConfig(grid_shape=(NX, NY), tau=0.8, nt=10)
        setup = build_setup(cfg)
        state = init_state(setup)

        new_state = step(setup, state)
        assert int(new_state.t) == 1


# =====================================================================
# Guard branches in init_state and run
# =====================================================================


class TestInitStateKwargs:
    """init_state forwards its keywords to the initialiser."""

    def test_init_kwargs_forwarded_to_initial_fields_fn(self):
        """init_kwargs dict is forwarded verbatim to the initialisation function."""
        received: dict = {}

        def fake_fields_fn(kwargs):
            received.update(kwargs or {})
            return InitialFields(rho=jnp.ones((NX, NY, NZ, 1, 1)), u=jnp.zeros((NX, NY, NZ, 1, 2)))

        setup = _single_phase_setup()._replace(initial_fields_fn=fake_fields_fn)
        init_state(setup, init_kwargs={"density": 2.0})
        assert received == {"density": 2.0}


class TestRunGuards:
    """The ``nt`` default of run()."""

    def test_nt_defaults_to_config_nt(self):
        from src.pipeline.runner import run

        cfg = SimulationConfig(grid_shape=(NX, NY), tau=0.8, nt=4)
        setup = build_setup(cfg)
        state = init_state(setup)
        final, trajectory = run(setup, state)  # no nt arg — uses config.nt=4
        assert int(final.t) == 4
        assert trajectory is not None
        assert trajectory.f.shape[0] == 4
