"""Tests for plotting operators data shape handling."""

from __future__ import annotations
import dataclasses
import tempfile
import warnings
import matplotlib.pyplot as plt
import numpy as np
import pytest
from src.config import SimulationConfig
from src.simulation_io.plotting import FigureBuilder
from src.simulation_io.plotting._force import ExternalForcePlotOperator
from src.simulation_io.plotting._force import ForcePlotOperator
from src.simulation_io.plotting._pressure import BulkPressurePlotOperator
from src.simulation_io.plotting._pressure import TotalPressurePlotOperator

_KAPPA = 0.01
_RHO_L = 1.0
_RHO_V = 0.1
_WIDTH = 4


def _snapshot(rho: np.ndarray) -> dict[str, np.ndarray]:
    """A snapshot as the run saves it: density plus the double-well bulk pressure of it."""
    import jax.numpy as jnp
    from src.operators.macroscopic.eos._double_well import _pressure_double_well

    beta = 8.0 * _KAPPA / (float(_WIDTH) ** 2 * (_RHO_L - _RHO_V) ** 2)
    return {"rho": rho, "pressure": np.asarray(_pressure_double_well(jnp.asarray(rho), beta, _RHO_L, _RHO_V))}


def _multiphase_config(**overrides: object) -> SimulationConfig:
    """A minimal double-well multiphase config for the pressure operators."""
    base = SimulationConfig(
        multiphase={"eos": "double-well", "kappa": _KAPPA, "rho_l": _RHO_L, "rho_v": _RHO_V, "interface_width": _WIDTH},
        grid_shape=(16, 16, 1),
        tau=0.8,
        nt=2,
    )
    return dataclasses.replace(base, **overrides) if overrides else base


class TestPlottingOperatorsShapeHandling:
    """Test that plotting operators correctly handle 2D data slicing."""

    def test_density_operator_2d_shape(self):
        """Density operator should produce correct 2D array from data."""
        from src.simulation_io.plotting._density import DensityPlotOperator

        config = SimulationConfig(
            grid_shape=(100, 100, 1),
            tau=0.8,
            nt=100,
        )

        rho_data = np.ones((100, 100, 1, 9, 1))
        data = {"rho": rho_data}

        op = DensityPlotOperator(config)
        assert op.is_available(data)

        fig, ax = plt.subplots()
        try:
            op(ax, data, timestep=0)
        finally:
            plt.close(fig)

    def test_velocity_operator_2d_shape(self):
        """Velocity operator should produce correct 2D array from data."""
        from src.simulation_io.plotting._velocity import VelocityPlotOperator

        config = SimulationConfig(
            grid_shape=(100, 100, 1),
            tau=0.8,
            nt=100,
        )

        # Create dummy data: (nx, ny, nz, q, d) for u where q=9 (D2Q9), d=2 (2D velocity)
        u_data = np.ones((100, 100, 1, 9, 2))
        data = {"u": u_data}

        op = VelocityPlotOperator(config)
        assert op.is_available(data)

        fig, ax = plt.subplots()
        try:
            op(ax, data, timestep=0)
        finally:
            plt.close(fig)

    def test_figure_builder_with_density_data(self):
        """FigureBuilder.build() should work with 2D density data."""
        config = SimulationConfig(
            grid_shape=(100, 100, 1),
            tau=0.8,
            nt=100,
            plot_fields=["density"],
        )

        # Create dummy data with correct shapes: (nx, ny, nz, q, d)
        rho_data = np.ones((100, 100, 1, 9, 1))
        data = {"rho": rho_data}

        with tempfile.TemporaryDirectory() as tmpdir:
            builder = FigureBuilder(config, run_dir=tmpdir)
            # Should not raise shape error
            result = builder.build(data, timestep=0)
            assert result is not None
            assert result.exists()


def test_force_plot_operator_availability_and_render():
    """Force operator should be available for force data and render labels/title."""
    config = SimulationConfig(grid_shape=(16, 16, 1), tau=0.8, nt=2)
    op = ForcePlotOperator(config)

    force = np.zeros((16, 16, 1, 1, 2), dtype=float)
    force[:, :, 0, 0, 0] = 1.0
    data = {"force": force}

    assert op.is_available(data)
    assert not op.is_available({})

    fig, ax = plt.subplots()
    try:
        op(ax, data, timestep=3)
        assert ax.get_title() == "Total force  t=3"
        assert ax.get_xlabel() == "x"
        assert ax.get_ylabel() == "y"
        assert len(ax.images) == 1
    finally:
        plt.close(fig)


def test_external_force_plot_operator_availability_and_render():
    """External-force operator should use the dedicated field and render."""
    config = SimulationConfig(grid_shape=(16, 16, 1), tau=0.8, nt=2)
    op = ExternalForcePlotOperator(config)

    force_ext = np.zeros((16, 16, 1, 1, 2), dtype=float)
    force_ext[:, :, 0, 0, 1] = 2.0
    data = {"force_ext": force_ext}

    assert op.is_available(data)
    assert not op.is_available({"force": force_ext})

    fig, ax = plt.subplots()
    try:
        op(ax, data, timestep=4)
        assert ax.get_title() == "External force  t=4"
        assert ax.get_xlabel() == "x"
        assert ax.get_ylabel() == "y"
        assert len(ax.images) == 1
    finally:
        plt.close(fig)


def test_coplanar_electric_field_lines_do_not_cross_side_walls(monkeypatch):
    """The coplanar field-line plot applies its zero-normal-field side condition."""
    from src.simulation_io.plotting._electric_field_lines import FieldLinesPlotOperator

    config = SimulationConfig(
        forces={
            "coplanar_electric_force": {
                "permittivity_liquid": 1.0,
                "permittivity_vapour": 1.0,
                "conductivity_liquid": 1.0,
                "conductivity_vapour": 1.0,
            }
        },
        grid_shape=(9, 8, 1),
        boundary_conditions={
            "left": "periodic",
            "right": "periodic",
            "bottom": "bounce-back",
            "top": "symmetry",
        },
    )
    op = FieldLinesPlotOperator(config)
    nx, ny = config.grid_shape[:2]
    h = np.zeros((nx, ny, 1, 9, 1))
    h[:, :, 0, 0, 0] = np.arange(nx)[:, None]
    captured = {}
    fig, ax = plt.subplots()
    monkeypatch.setattr(
        ax,
        "streamplot",
        lambda _x, _y, ex, ey, **_kwargs: captured.update(ex=ex, ey=ey),
    )
    try:
        op(ax, {"h": h}, timestep=0)
    finally:
        plt.close(fig)

    ex = captured["ex"]
    np.testing.assert_array_equal(ex[:, [0, -1]], 0.0)
    assert np.any(ex[:, 1:-1] != 0.0)


def test_bulk_pressure_operator_renders_the_saved_pressure():
    """Bulk pressure panel renders the snapshot's ``pressure`` field, transposed for imshow."""
    config = _multiphase_config()
    op = BulkPressurePlotOperator(config)

    data = _snapshot(np.full((16, 16, 1, 1, 1), 0.7))
    assert op.is_available(data)
    np.testing.assert_array_equal(op._pressure_2d(data), data["pressure"][:, :, 0, 0, 0].T)

    fig, ax = plt.subplots()
    try:
        op(ax, data, timestep=5)
        assert ax.get_title() == "Bulk pressure  t=5"
        assert ax.get_xlabel() == "x"
        assert ax.get_ylabel() == "y"
        assert len(ax.images) == 1
    finally:
        plt.close(fig)


def test_total_pressure_reduces_to_bulk_for_uniform_density():
    """With no density gradient the kappa terms vanish, so total == bulk."""
    config = _multiphase_config()
    data = _snapshot(np.full((16, 16, 1, 1, 1), 0.7))

    bulk = BulkPressurePlotOperator(config)._pressure_2d(data)
    total = TotalPressurePlotOperator(config)._pressure_2d(data)

    assert total.shape == bulk.shape == (16, 16)
    np.testing.assert_allclose(total, bulk, atol=1e-12)


def test_total_pressure_flattens_the_interface_swing():
    """The kappa terms should cancel most of the p_0 excursion across an interface."""
    config = _multiphase_config(
        grid_shape=(64, 64, 1),
        boundary_conditions={"top": "periodic", "bottom": "periodic", "left": "periodic", "right": "periodic"},
    )

    x, y = np.meshgrid(np.arange(64), np.arange(64), indexing="ij")
    radius = np.sqrt((x - 32.0) ** 2 + (y - 32.0) ** 2)
    profile = 0.5 * (_RHO_L + _RHO_V) - 0.5 * (_RHO_L - _RHO_V) * np.tanh(2.0 * (radius - 16.0) / _WIDTH)
    data = _snapshot(profile[:, :, None, None, None])

    bulk = BulkPressurePlotOperator(config)._pressure_2d(data)
    total = TotalPressurePlotOperator(config)._pressure_2d(data)

    assert np.ptp(total) < np.ptp(bulk)


def test_pressure_operator_availability():
    """Bulk needs the saved pressure or rho; total needs rho and a multiphase kappa."""
    rho = np.full((16, 16, 1, 1, 1), 0.7)
    data = {"rho": rho, "pressure": rho / 3.0}

    # A single-phase run has a pressure (cs^2 rho) but no interfacial terms.
    single_phase = SimulationConfig(grid_shape=(16, 16, 1), tau=0.8, nt=2)
    assert BulkPressurePlotOperator(single_phase).is_available(data)
    assert not TotalPressurePlotOperator(single_phase).is_available(data)

    # A snapshot without a saved pressure still renders: it follows from rho.
    multiphase = _multiphase_config()
    assert BulkPressurePlotOperator(multiphase).is_available({"rho": rho})
    assert TotalPressurePlotOperator(multiphase).is_available({"rho": rho})
    assert not TotalPressurePlotOperator(multiphase).is_available({"pressure": rho})
    assert not BulkPressurePlotOperator(multiphase).is_available({"u": rho})


def test_pressure_is_recomputed_from_rho_when_not_saved():
    """Without a saved ``pressure`` the panels show what the run would have saved."""
    x, y = np.meshgrid(np.arange(16), np.arange(16), indexing="ij")
    rho = (0.5 + 0.02 * x + 0.01 * y)[:, :, None, None, None]
    saved = _snapshot(rho)
    config = _multiphase_config()

    for operator in (BulkPressurePlotOperator, TotalPressurePlotOperator):
        np.testing.assert_allclose(
            operator(config)._pressure_2d({"rho": rho}),
            operator(config)._pressure_2d(saved),
            rtol=1e-6,
        )

    single_phase = SimulationConfig(grid_shape=(16, 16, 1), tau=0.8, nt=2)
    np.testing.assert_allclose(
        BulkPressurePlotOperator(single_phase)._pressure_2d({"rho": rho}),
        rho[:, :, 0, 0, 0].T / 3.0,
    )


def test_named_field_without_data_is_reported_once():
    """A selected panel the snapshot cannot fill is named, not dropped in silence."""
    rho = np.full((16, 16, 1, 1, 1), 0.7)
    with tempfile.TemporaryDirectory() as tmpdir:
        builder = FigureBuilder(_multiphase_config(), run_dir=tmpdir, fields=["density", "force"])
        with pytest.warns(UserWarning, match=r"no data for \['force'\]"):
            fig = builder.render_figure({"rho": rho}, timestep=0)
        plt.close(fig)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            plt.close(builder.render_figure({"rho": rho}, timestep=1))

        # The default set is a best effort and stays quiet.
        default = FigureBuilder(_multiphase_config(), run_dir=tmpdir)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            plt.close(default.render_figure({"rho": rho}, timestep=0))


def test_pressure_operators_are_opt_in():
    """Pressure panels stay out of the default figure until named in plot_fields."""
    with tempfile.TemporaryDirectory() as tmpdir:
        default_names = {op.name for op in FigureBuilder(_multiphase_config(), run_dir=tmpdir).field_operators}
        assert "density" in default_names
        assert {"pressure", "pressure_total"}.isdisjoint(default_names)

        explicit = _multiphase_config(plot_fields=["density", "pressure", "pressure_total"])
        explicit_names = {op.name for op in FigureBuilder(explicit, run_dir=tmpdir).field_operators}
        assert explicit_names == {"density", "pressure", "pressure_total"}
