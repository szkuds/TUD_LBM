"""The vorticity panel: the field it computes and the figure it renders."""

from __future__ import annotations
import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest
from src.config import SimulationConfig
from src.simulation_io.plotting import build_plot_operator
from src.simulation_io.plotting._vorticity import vorticity_2d
from src.simulation_io.plotting.figure_builder import FigureBuilder


def _velocity(ux: np.ndarray, uy: np.ndarray) -> np.ndarray:
    return np.stack([ux, uy], axis=-1)[:, :, None, None, :]


def _grid(nx: int = 24, ny: int = 16) -> tuple[np.ndarray, np.ndarray]:
    return np.meshgrid(np.arange(nx, dtype=float), np.arange(ny, dtype=float), indexing="ij")


def test_solid_body_rotation_has_twice_the_angular_velocity() -> None:
    x, y = _grid()
    omega = 1e-3
    u = _velocity(-omega * (y - 7.5), omega * (x - 11.5))
    np.testing.assert_allclose(vorticity_2d(u), 2 * omega, atol=1e-15)


def test_shear_flow_is_counter_clockwise_negative() -> None:
    _, y = _grid()
    u = _velocity(0.01 * y, np.zeros_like(y))
    np.testing.assert_allclose(vorticity_2d(u), -0.01, atol=1e-15)


def test_uniform_flow_has_no_vorticity() -> None:
    x, _ = _grid()
    u = _velocity(np.full_like(x, 0.05), np.zeros_like(x))
    np.testing.assert_array_equal(vorticity_2d(u), 0.0)


def test_vorticity_is_opt_in() -> None:
    assert build_plot_operator("vorticity").opt_in is True


def test_panel_masks_obstacle_and_is_symmetric_about_zero() -> None:
    config = SimulationConfig(
        grid_shape=(40, 20),
        obstacle={"center_x": 10, "center_y": 10, "radius": 3},
        boundary_conditions={"top": "bounce-back", "bottom": "bounce-back"},
    )
    x, y = _grid(40, 20)
    u = _velocity(0.01 * np.sin(y / 3.0), 0.01 * np.cos(x / 5.0))
    fig, ax = plt.subplots()
    build_plot_operator("vorticity")(config)(ax, {"u": u}, timestep=7)
    image = ax.images[0]
    vmin, vmax = image.get_clim()
    assert vmin == pytest.approx(-vmax)
    assert vmax > 0.0
    shown = image.get_array()
    assert isinstance(shown, np.ma.MaskedArray)
    assert shown.mask[10, 10]  # the obstacle centre, (y, x) after the transpose
    assert not shown.mask[10, 30]
    plt.close(fig)


def test_figure_builder_renders_named_vorticity(tmp_path) -> None:
    config = SimulationConfig(plot_fields=["velocity", "vorticity"], simulation_name="vort")
    builder = FigureBuilder(config, tmp_path)
    x, y = _grid(16, 16)
    path = builder.build({"u": _velocity(-(y - 7.5) * 1e-3, (x - 7.5) * 1e-3)}, timestep=3)
    assert path is not None
    assert path.exists()
