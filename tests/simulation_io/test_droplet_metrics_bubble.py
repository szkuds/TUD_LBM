"""The droplet metrics of a bubble: its phase, its travel direction and the travel frame.

A bubble in a droplet's configuration travels the other way. The x-mirror of a
droplet run, written as a bubble, must give the same speeds, capillary numbers
and acceleration peaks once the series is in the travel frame.
"""

from __future__ import annotations
from typing import TYPE_CHECKING
import numpy as np
import pytest
from src.config.initialisation import DispersedPhase
from src.config.wetting import ContactLine
from src.simulation_io.analysis.accelerations.acceleration_analysis import compute_acceleration
from src.simulation_io.analysis.droplet_metrics import compute_droplet_series
from src.simulation_io.analysis.droplet_metrics import motion_ca_column
from src.simulation_io.analysis.droplet_metrics import resolve_dispersed_phase
from src.simulation_io.analysis.droplet_metrics import travel_sign
from src.simulation_io.analysis.droplet_metrics._inclusion import phase_from_mean_density
from src.simulation_io.analysis.droplet_metrics._snapshot import center_of_mass
from src.simulation_io.plotting.setup_figure import _front_side
from tests.support.run_dirs import wetting

if TYPE_CHECKING:
    from pathlib import Path

_NX, _NY = 32, 12
_RHO_L, _RHO_V = 1.0, 0.2
_RHO_MEAN = 0.5 * (_RHO_L + _RHO_V)
#: A start-up ramp, then a plateau: one clear acceleration peak and a deceleration after it.
_U_X = (0.0, 0.002, 0.01, 0.02, 0.024, 0.025, 0.025, 0.025)
#: Where the blob starts in each snapshot: it speeds up, then slows to a steady crawl.
_BLOB_LO = (2, 2, 3, 5, 7, 8, 9, 10)


def _blob_field(*, inclusion: float, ambient: float, lo: int) -> np.ndarray:
    rho = np.full((_NX, _NY), ambient)
    rho[lo : lo + 6, 1:8] = inclusion
    return rho


def _write_run(root: Path, *, bubble: bool, still_fluid: bool = False) -> list[Path]:
    """A droplet sliding toward +x, or its x-mirror as a bubble toward -x.

    *still_fluid* writes ``u = 0`` everywhere while the blob still moves: a bubble
    whose interior does not move with it.
    """
    data_dir = root / "data"
    data_dir.mkdir(parents=True)
    paths = []
    for index, speed in enumerate(_U_X):
        lo = _BLOB_LO[index]
        cll = (2.0 + 0.5 * index, 9.0 + 0.7 * index)
        theta = (80.0 + index, 95.0 - index)
        u_x = 0.0 if still_fluid else speed
        if bubble:
            rho = _blob_field(inclusion=_RHO_V, ambient=_RHO_L, lo=_NX - 6 - lo)
            cll = (_NX - 1 - cll[1], _NX - 1 - cll[0])
            theta = (theta[1], theta[0])
            u_x = -u_x
        else:
            rho = _blob_field(inclusion=_RHO_L, ambient=_RHO_V, lo=lo)
        u = np.zeros((_NX, _NY, 1, 1, 2))
        u[..., 0] = u_x
        path = data_dir / f"timestep_{10 * (index + 1)}.npz"
        np.savez(
            path,
            rho=rho[:, :, None, None, None],
            u=u,
            ca_left=np.array(theta[0]),
            ca_right=np.array(theta[1]),
            cll_left=np.array(cll[0]),
            cll_right=np.array(cll[1]),
        )
        paths.append(path)
    return paths


def _config(**overrides: object):
    params: dict[str, object] = {
        "multiphase": {"eos": "double-well", "kappa": 0.02, "rho_l": _RHO_L, "rho_v": _RHO_V, "interface_width": 2},
        "grid_shape": (_NX, _NY),
        "save_interval": 10,
    }
    params |= overrides
    return wetting(**params)


# --- The dispersed phase -------------------------------------------------------


def test_mean_density_above_the_midpoint_is_a_bubble():
    rho = _blob_field(inclusion=_RHO_V, ambient=_RHO_L, lo=4)

    assert phase_from_mean_density(rho, _RHO_MEAN) == DispersedPhase.VAPOUR


def test_mean_density_below_the_midpoint_is_a_droplet():
    rho = _blob_field(inclusion=_RHO_L, ambient=_RHO_V, lo=4)

    assert phase_from_mean_density(rho, _RHO_MEAN) == DispersedPhase.LIQUID


def test_configured_phase_wins_over_the_density():
    config = _config(initialisation={"radii": [0.25], "centres": [[0.5, 0.5]], "dispersed": "liquid"})
    rho = _blob_field(inclusion=_RHO_V, ambient=_RHO_L, lo=4)

    assert resolve_dispersed_phase(config, rho, _RHO_MEAN) == DispersedPhase.LIQUID


def test_no_field_and_no_configured_phase_is_a_droplet():
    assert resolve_dispersed_phase(_config(), None, _RHO_MEAN) == DispersedPhase.LIQUID


# --- The travel sign -------------------------------------------------------------


@pytest.mark.parametrize(
    ("angle", "phase", "expected"),
    [
        (30.0, DispersedPhase.LIQUID, 1.0),
        (30.0, DispersedPhase.VAPOUR, -1.0),
        (-30.0, DispersedPhase.LIQUID, -1.0),
        (-30.0, DispersedPhase.VAPOUR, 1.0),
    ],
)
def test_gravity_drives_the_dense_phase_along_plus_sin(angle, phase, expected):
    config = _config(forces={"gravity_force": {"force_g": 1e-6, "inclination_angle_deg": angle}})

    assert travel_sign(config, phase) == expected


def test_chemical_step_destination_decides_the_travel():
    config = _config(
        initialisation={"radii": [0.2], "centres": [[0.8, 0.5]], "dispersed": "vapour"},
        hysteresis={"ca_advancing": 100.0, "ca_receding": 80.0},
        chemical_step={
            "chemical_step_location": 0.5,
            "ca_advancing_pre_step": 100.0,
            "ca_receding_pre_step": 80.0,
            "ca_advancing_post_step": 70.0,
            "ca_receding_post_step": 50.0,
        },
    )

    # Starts on the high side of the step, so it travels toward -x, whatever gravity says.
    assert travel_sign(config, DispersedPhase.LIQUID) == -1.0


@pytest.mark.parametrize(("cm_x", "expected"), [((5.0, 4.0), -1.0), ((4.0, 5.0), 1.0), ((4.0, 4.0), 1.0), (None, 1.0)])
def test_without_a_drive_the_measured_displacement_decides(cm_x, expected):
    config = _config(forces={})
    displacement = None if cm_x is None else np.array(cm_x)

    assert travel_sign(config, DispersedPhase.VAPOUR, displacement) == expected


# --- The travel frame ------------------------------------------------------------


def test_bubble_is_the_mirror_of_the_droplet_in_the_travel_frame(tmp_path):
    droplet = compute_droplet_series(_write_run(tmp_path / "droplet", bubble=False), _config())
    bubble = compute_droplet_series(_write_run(tmp_path / "bubble", bubble=True), _config())

    assert droplet is not None
    assert bubble is not None
    assert droplet.scales.dispersed == DispersedPhase.LIQUID
    assert bubble.scales.dispersed == DispersedPhase.VAPOUR
    assert droplet.travel == 1.0
    assert bubble.travel == -1.0
    np.testing.assert_allclose(bubble.ca, droplet.ca)
    np.testing.assert_allclose(bubble.v_cm, droplet.v_cm)
    np.testing.assert_allclose(bubble.ca_cll_leading, droplet.ca_cll_leading)
    np.testing.assert_allclose(bubble.ca_cll_trailing, droplet.ca_cll_trailing)
    np.testing.assert_allclose(bubble.theta_leading, droplet.theta_leading)
    np.testing.assert_allclose(bubble.ca_cll_leading, bubble.ca_cll_left)
    assert np.all(bubble.ca >= 0.0)


def test_bubble_acceleration_peaks_match_the_droplet(tmp_path):
    droplet = compute_droplet_series(_write_run(tmp_path / "droplet", bubble=False), _config())
    bubble = compute_droplet_series(_write_run(tmp_path / "bubble", bubble=True), _config())
    assert droplet is not None
    assert bubble is not None

    # The bubble's acceleration reads Ca_kinematic; give the droplet frame the same column.
    droplet_frame = droplet.to_dataframe()
    expected = compute_acceleration(droplet_frame.assign(Ca=droplet_frame["Ca_kinematic"]))
    bubble_frame = bubble.to_dataframe()
    result = compute_acceleration(bubble_frame)

    np.testing.assert_allclose(result.ca, bubble_frame["Ca_kinematic"])
    assert expected.has_peak_pair
    assert (result.peak_accel_idx, result.peak_decel_idx) == (expected.peak_accel_idx, expected.peak_decel_idx)


def test_kinematic_ca_is_the_bubble_speed_when_its_fluid_is_still(tmp_path):
    bubble = compute_droplet_series(_write_run(tmp_path / "bubble", bubble=True, still_fluid=True), _config())
    assert bubble is not None

    speed = -np.diff(bubble.avg_x_location) / 10.0  # toward -x is forward

    np.testing.assert_allclose(bubble.v_kinematic[1:], speed)
    np.testing.assert_allclose(bubble.ca_kinematic, bubble.v_kinematic * bubble.scales.nu / bubble.scales.sigma_primary)
    assert np.all(bubble.ca == 0.0)
    assert np.any(bubble.ca_kinematic > 0.0)


@pytest.mark.parametrize(
    ("columns", "expected"),
    [
        ({"Ca": [1.0], "Ca_kinematic": [2.0], "dispersed_phase": ["vapour"]}, "Ca_kinematic"),
        ({"Ca": [1.0], "Ca_kinematic": [2.0], "dispersed_phase": ["liquid"]}, "Ca"),
        ({"Ca": [1.0]}, "Ca"),
    ],
)
def test_motion_ca_column_picks_the_kinematic_ca_for_a_bubble(columns, expected):
    import pandas as pd

    assert motion_ca_column(pd.DataFrame(columns)) == expected


def test_bubble_centre_of_mass_ignores_a_heavy_interface_ring():
    """Heavy interface cells on one side only: the density weighting would follow them."""
    rho = np.full((24, 20), _RHO_L)
    rho[5:15, 5:15] = 0.01  # the light core
    rho[15:17, 5:15] = 0.5  # heavy interface cells, still below rho_mean, right side only

    cm_x, _ = center_of_mass(rho, _RHO_MEAN, DispersedPhase.VAPOUR)

    mask = rho < _RHO_MEAN
    xi = np.indices(rho.shape)[0]
    density_weighted_x = (xi * rho)[mask].sum() / rho[mask].sum()
    assert cm_x == pytest.approx(xi[mask].mean())
    assert density_weighted_x > cm_x + 3.0


def test_detached_contact_line_becomes_nan_on_its_side_only(tmp_path):
    paths = _write_run(tmp_path / "bubble", bubble=True)
    with np.load(paths[-1]) as raw:
        payload = dict(raw)
    payload |= {"cll_right": np.array(4234.0), "ca_right": np.array(180.0)}
    np.savez(paths[-1], **payload)

    series = compute_droplet_series(paths, _config())

    assert series is not None
    assert np.isnan(series.cll_right[-1])
    assert np.isnan(series.theta_right[-1])
    assert np.isnan(series.v_right[-1])
    assert np.isfinite(series.cll_left).all()
    assert np.isfinite(series.cll_right[:-1]).all()
    assert np.isfinite(series.ca_kinematic).all()


def test_swapped_contact_lines_become_nan_on_both_sides(tmp_path):
    """At a wall merger the solver's pair swaps while both values stay inside the domain."""
    paths = _write_run(tmp_path / "bubble", bubble=True)
    with np.load(paths[-1]) as raw:
        payload = dict(raw)
    payload |= {"cll_left": np.array(20.0), "cll_right": np.array(0.4)}
    np.savez(paths[-1], **payload)

    series = compute_droplet_series(paths, _config())

    assert series is not None
    assert np.isnan(series.cll_left[-1])
    assert np.isnan(series.cll_right[-1])
    assert np.isfinite(series.cll_left[:-1]).all()


def test_csv_records_the_phase_and_the_direction(tmp_path):
    bubble = compute_droplet_series(_write_run(tmp_path / "bubble", bubble=True), _config())
    assert bubble is not None

    frame = bubble.to_dataframe()

    assert set(frame["dispersed_phase"]) == {"vapour"}
    assert set(frame["travel_direction"]) == {-1.0}
    np.testing.assert_allclose(frame["ca_leading"], frame["ca_left"])


def test_setup_figure_front_of_a_bubble_is_up_the_slope():
    config = _config(forces={"gravity_force": {"force_g": 1e-6, "inclination_angle_deg": 30.0}})
    bubble = _blob_field(inclusion=_RHO_V, ambient=_RHO_L, lo=4)
    droplet = _blob_field(inclusion=_RHO_L, ambient=_RHO_V, lo=4)

    assert _front_side(config, bubble) == ContactLine.LEFT
    assert _front_side(config, droplet) == ContactLine.RIGHT
