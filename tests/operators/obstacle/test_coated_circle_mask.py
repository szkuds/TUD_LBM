"""Tests for the coated circular obstacle: a cylinder with particles on its surface."""

from __future__ import annotations
import numpy as np
import pytest
from scipy import ndimage
from src.config import SimulationConfig
from src.config.obstacle import obstacle_mask
from src.operators.obstacle._coated_circle import build_coated_circle_mask

N = 61
_SECTION = {
    "center_x": 30,
    "center_y": 30,
    "radius": 16,
    "particle_count": 8,
    "particle_radius": 2.5,
    "particle_phase_deg": 0.0,
}


def _mask(**changes: float) -> np.ndarray:
    return np.asarray(build_coated_circle_mask({**_SECTION, **changes}, (N, N, 1)))[:, :, 0, 0, 0]


def test_each_particle_stands_out_of_the_cylinder() -> None:
    """Outside the bare cylinder, the solid splits into one blob per particle."""
    xx, yy = np.meshgrid(np.arange(N), np.arange(N), indexing="ij")
    bare = (xx - 30) ** 2 + (yy - 30) ** 2 <= 16**2

    _, blobs = ndimage.label(_mask() & ~bare)

    assert blobs == 8
    assert bool(_mask()[30 + 16 + 2, 30])  # the particle at 0 deg reaches past the surface
    assert not bool(_mask()[30 + 16 + 3, 30])


def test_eight_particles_keep_the_lattice_symmetry() -> None:
    """Particles every 45 deg round an integer centre: the mask is invariant under a 90 deg turn and mirrors."""
    mask = _mask()

    np.testing.assert_array_equal(mask, np.rot90(mask))
    np.testing.assert_array_equal(mask, mask[::-1, :])
    np.testing.assert_array_equal(mask, mask[:, ::-1])


def test_the_phase_turns_the_particles() -> None:
    """A 22.5 deg phase moves the particle off the x axis."""
    assert not bool(_mask(particle_phase_deg=22.5)[30 + 16 + 2, 30])


def test_raises_on_3d_grid() -> None:
    with pytest.raises(ValueError, match="2D"):
        build_coated_circle_mask(_SECTION, (N, N, 2))


def test_config_fills_the_phase_and_builds_the_mask() -> None:
    section = {key: value for key, value in _SECTION.items() if key != "particle_phase_deg"}
    config = SimulationConfig(grid_shape=(N, N), obstacle={"shape": "coated_circle", **section})

    mask = obstacle_mask(config)

    assert config.obstacle is not None
    assert config.obstacle["particle_phase_deg"] == 0.0
    assert mask is not None
    np.testing.assert_array_equal(np.asarray(mask)[:, :, 0, 0, 0], _mask())


@pytest.mark.parametrize(
    ("changes", "match"),
    [
        pytest.param({"particle_count": None}, "requires", id="missing_count"),
        pytest.param({"center_x": None}, "requires center_x", id="missing_centre"),
        pytest.param({"particle_count": 0}, "positive integer", id="zero_count"),
        pytest.param({"particle_count": 2.5}, "positive integer", id="fractional_count"),
        pytest.param({"particle_radius": 16}, "smaller than radius", id="particle_as_big_as_cylinder"),
        pytest.param({"center_y": 12}, "clearance from the top/bottom", id="particles_reach_the_edge"),
    ],
)
def test_config_rejects_a_bad_coated_circle(changes: dict, match: str) -> None:
    section = {"shape": "coated_circle", **_SECTION, **changes}
    section = {key: value for key, value in section.items() if value is not None}

    with pytest.raises(ValueError, match=match):
        SimulationConfig(grid_shape=(N, N), obstacle=section)
