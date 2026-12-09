"""Branch tests for density plotting operator."""

from __future__ import annotations
import matplotlib.pyplot as plt
import numpy as np
from src.config import SimulationConfig
from src.simulation_io.plotting._density import DensityPlotOperator


def test_density_operator_uses_log_scale_for_large_multiphase_ratio():
    cfg = SimulationConfig(
        multiphase={"eos": "double-well", "kappa": 0.02, "rho_l": 1000.0, "rho_v": 1.0, "interface_width": 2},
        grid_shape=(8, 8),
    )
    op = DensityPlotOperator(cfg)
    rng = np.random.default_rng(123)
    data = {"rho": np.abs(rng.random((8, 8, 1, 1, 1))) + 1e-3}

    fig, ax = plt.subplots()
    try:
        op(ax, data, timestep=3)
        assert "(log)" in ax.get_title()
    finally:
        plt.close(fig)


def test_density_operator_non_multiphase_uses_linear_scale():
    cfg = SimulationConfig(grid_shape=(8, 8))
    op = DensityPlotOperator(cfg)
    data = {"rho": np.ones((8, 8, 1, 1, 1))}

    fig, ax = plt.subplots()
    try:
        op(ax, data, timestep=4)
        assert "(log)" not in ax.get_title()
    finally:
        plt.close(fig)


def test_density_operator_draws_the_obstacle_black():
    """The obstacle's solid cells are masked out of the colour map and drawn black."""
    cfg = SimulationConfig(grid_shape=(20, 20), obstacle={"center_x": 10, "center_y": 10, "radius": 2})
    op = DensityPlotOperator(cfg)
    rho = np.linspace(0.8, 1.0, 20)[:, None, None, None, None] * np.ones((20, 20, 1, 1, 1))
    rho[10, 10] = 0.5  # the frozen solid store
    data = {"rho": rho}

    fig, ax = plt.subplots()
    try:
        op(ax, data, timestep=1)
        image = ax.get_images()[0]
        shown = image.get_array()
        assert shown is not None
        masked = np.ma.getmaskarray(shown)
        assert bool(masked[10, 10])
        assert not bool(masked[0, 0])
        assert image.get_clim()[0] > 0.5  # the solid value is out of the colour limits
        np.testing.assert_allclose(image.get_cmap().get_bad(), (0.0, 0.0, 0.0, 1.0))
    finally:
        plt.close(fig)
