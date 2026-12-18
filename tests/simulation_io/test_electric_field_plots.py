"""The electric field panels: the field they draw from a saved ``h``."""

from __future__ import annotations
import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest
from src.config import SimulationConfig
from src.simulation_io.plotting import build_plot_operator

NX, NY = 12, 10
#: D2Q9 weights; ``sum_i h_i`` is the potential, so any split gives the same field.
_W = np.array([4 / 9] + [1 / 9] * 4 + [1 / 36] * 4)


def _linear_h(voltage: float = 1.0) -> np.ndarray:
    """``h`` whose potential rises linearly from bottom to top: a uniform field ``-voltage / NY``."""
    potential = np.broadcast_to(voltage * (np.arange(NY) + 0.5) / NY, (NX, NY))
    return potential[:, :, None, None, None] * _W[None, None, None, :, None]


@pytest.fixture
def config() -> SimulationConfig:
    return SimulationConfig(grid_shape=(NX, NY))


@pytest.mark.parametrize("name", ["electric_field_magnitude", "electric_field_lines"])
def test_needs_the_potential_distribution(name, config):
    operator = build_plot_operator(name)(config)
    assert operator.is_available({"h": _linear_h()})
    assert not operator.is_available({"rho": np.ones((NX, NY, 1, 1, 1))})


def test_the_magnitude_panel_shows_the_uniform_field(config):
    operator = build_plot_operator("electric_field_magnitude")(config)
    fig, ax = plt.subplots()
    operator(ax, {"h": _linear_h(2.0)}, timestep=7)
    image = np.asarray(ax.get_images()[0].get_array())
    np.testing.assert_allclose(image, 2.0 / NY, rtol=1e-12)
    assert image.shape == (NY, NX)
    assert "t=7" in ax.get_title()
    plt.close(fig)


def test_the_field_lines_panel_draws_streamlines(config):
    operator = build_plot_operator("electric_field_lines")(config)
    fig, ax = plt.subplots()
    operator(ax, {"h": _linear_h()}, timestep=3)
    assert ax.collections, "no streamlines drawn"
    assert "t=3" in ax.get_title()
    plt.close(fig)
