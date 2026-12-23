"""The contact angle a run starts from, measured off its init field."""

from __future__ import annotations
import numpy as np
import pytest
from src.simulation_io.analysis.droplet_metrics import initial_contact_angle
from src.simulation_io.readers import DictAdapter

_NX, _NY, _RADIUS = 120, 60, 25.0


def _config(tmp_path, centre_y: float | None, wall: str = "bottom"):
    """A wetting run started from a circular droplet centred *centre_y* above its wall."""
    x, y = np.meshgrid(np.arange(_NX), np.arange(_NY), indexing="ij")
    height = y if wall == "bottom" else _NY - 1 - y
    init = {}
    if centre_y is not None:
        distance = np.hypot(x - 60.0, height - centre_y)
        rho = 0.5 - 0.5 * np.tanh(2.0 * (distance - _RADIUS) / 4.0)
        np.savez(tmp_path / "init.npz", rho=rho[:, :, None, None, None])
        init = {"init_type": "init_from_file", "init_dir": str(tmp_path / "init.npz")}
    other = "top" if wall == "bottom" else "bottom"
    return DictAdapter().load(
        {
            "grid_shape": (_NX, _NY),
            "multiphase": {
                "eos": "double-well",
                "kappa": 0.04,
                "rho_l": 1.0,
                "rho_v": 0.001,
                "interface_width": 4.0,
            },
            "boundary_conditions": {wall: "wetting", other: "bounce-back"},
            "wetting": {},
            **init,
        }
    )


@pytest.mark.parametrize("wall", ["bottom", "top"])
@pytest.mark.parametrize("theta", [70.0, 90.0, 110.0])
def test_angle_of_a_circular_cap(tmp_path, wall, theta):
    # The angle is read between the rows 1 and 2, so the cap meets its wall at 1.5.
    centre_y = 1.5 - _RADIUS * np.cos(np.deg2rad(theta))

    assert initial_contact_angle(_config(tmp_path, centre_y, wall)) == pytest.approx(theta, abs=1.0)


def test_no_angle_without_an_init_file(tmp_path):
    assert initial_contact_angle(_config(tmp_path, None)) is None


def test_no_angle_when_the_droplet_is_off_the_wall(tmp_path):
    assert initial_contact_angle(_config(tmp_path, 32.0)) is None
