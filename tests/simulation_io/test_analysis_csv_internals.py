"""Coverage for the shared droplet-metric layer and the CSV serialiser.

Exercises:
- resolve_r_zero: all three paths (contact-line, init-radii, fallback 27)
- inclination_angle_deg: from gravity_force dict, and no-force fallback
- analytical_sigma_lg: basic computation
- interpolate_interface: left/right interface sub-cell positions
- contact_angles_from_rho, contact_lines_from_rho: from synthetic rho fields
- center_of_mass, avg_x_location: from synthetic rho fields
- backward_diff: with interval>1 and interval=1
- build_simulation_csv: skip without a wetting edge, skip when no data dir,
  and successful write when valid files exist
- analyse_tree: no-run and single-run paths (mocked CSV write)
- _clean_dir_label: digit prefix stripping
- parse_timestep_from_path: valid and invalid stems
- SimulationCsvExport.compute and .render
"""

from __future__ import annotations
from pathlib import Path
from unittest.mock import patch
import matplotlib as mpl
from src.config.boundary import Edge

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest
from src.cli.analysis_routing import analyse_runs
from src.cli.analysis_routing import resolve_run_set
from src.config import SimulationConfig
from src.config.initialisation import DispersedPhase
from src.simulation_io.analysis.droplet_metrics import RZero
from src.simulation_io.analysis.droplet_metrics import analytical_sigma_lg
from src.simulation_io.analysis.droplet_metrics import backward_diff
from src.simulation_io.analysis.droplet_metrics import inclination_angle_deg
from src.simulation_io.analysis.droplet_metrics import resolve_r_zero
from src.simulation_io.analysis.droplet_metrics._snapshot import avg_x_location
from src.simulation_io.analysis.droplet_metrics._snapshot import center_of_mass
from src.simulation_io.analysis.droplet_metrics._snapshot import contact_angles_from_rho
from src.simulation_io.analysis.droplet_metrics._snapshot import contact_lines_from_rho
from src.simulation_io.analysis.droplet_metrics._snapshot import inclusion_mask_2d
from src.simulation_io.analysis.droplet_metrics._snapshot import interpolate_interface
from src.simulation_io.analysis.droplet_metrics._snapshot import mean_velocity_in_inclusion
from src.simulation_io.analysis.droplet_metrics._snapshot import parse_timestep_from_path
from src.simulation_io.plotting._simulation_csv import SimulationCsvExport
from src.simulation_io.plotting._simulation_csv import build_simulation_csv
from src.simulation_io.plotting.run_comparison import _clean_dir_label

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _analyse_tree(parent):
    """``(runs found, runs with a CSV)`` for every run under *parent*, as ``compare runs`` does it."""
    run_set = resolve_run_set(parent)
    return len(run_set.run_dirs), analyse_runs(run_set, Path(parent) / "comparison_analysis")


_RHO_L = 1.0
_RHO_V = 0.2
_RHO_MEAN = 0.5 * (_RHO_L + _RHO_V)


def _droplet_rho_2d(nx: int = 30, ny: int = 10, lo: int = 8, hi: int = 22) -> np.ndarray:
    """Return a (nx, ny) rho_2d array with a liquid column from lo to hi."""
    rho = np.full((nx, ny), _RHO_V)
    rho[lo:hi, :] = _RHO_L
    return rho


def _droplet_rho_5d(nx: int = 30, ny: int = 10) -> np.ndarray:
    return _droplet_rho_2d(nx, ny)[:, :, np.newaxis, np.newaxis, np.newaxis]


def _wetting_config() -> SimulationConfig:
    return SimulationConfig(
        multiphase={"eos": "double-well", "kappa": 0.02, "rho_l": _RHO_L, "rho_v": _RHO_V, "interface_width": 2},
        grid_shape=(30, 10),
        tau=0.8,
        nt=100,
        save_interval=10,
        initialisation={"radii": [0.3]},
    )


# ---------------------------------------------------------------------------
# resolve_r_zero
# ---------------------------------------------------------------------------


def test_resolve_r_zero_from_contact_line_length(tmp_path):
    rho = _droplet_rho_5d()
    npz = tmp_path / "init.npz"
    np.savez(npz, rho=rho)
    cfg = SimulationConfig(
        multiphase={"eos": "double-well", "kappa": 0.02, "rho_l": _RHO_L, "rho_v": _RHO_V, "interface_width": 2},
        grid_shape=(30, 10),
        tau=0.8,
        nt=100,
        init_type="init_from_file",
        init_dir=str(npz),
    )
    r = resolve_r_zero(cfg)
    assert r[0] > 0.0


def test_resolve_r_zero_from_init_radii():
    cfg = SimulationConfig(
        multiphase={"eos": "double-well", "kappa": 0.02, "rho_l": _RHO_L, "rho_v": _RHO_V, "interface_width": 2},
        grid_shape=(30, 10),
        tau=0.8,
        nt=100,
        initialisation={"radii": [0.3]},
    )
    r = resolve_r_zero(cfg)
    # 0.3 * min(30, 10) = 3.0
    assert r == RZero(value=3.0, used_fallback=True)


def test_resolve_r_zero_fallback_27():
    cfg = SimulationConfig(
        multiphase={"eos": "double-well", "kappa": 0.02, "rho_l": _RHO_L, "rho_v": _RHO_V, "interface_width": 2},
        grid_shape=(30, 10),
        tau=0.8,
        nt=100,
        initialisation={},
    )
    assert resolve_r_zero(cfg) == RZero(value=27.0, used_fallback=True)


# ---------------------------------------------------------------------------
# inclination_angle_deg
# ---------------------------------------------------------------------------


def test_inclination_angle_from_gravity_force():
    cfg = SimulationConfig(forces={"gravity_force": {"force_g": 1e-6, "inclination_angle_deg": 45.0}})
    assert inclination_angle_deg(cfg) == pytest.approx(45.0)


def test_inclination_angle_defaults_zero_when_no_force():
    cfg = SimulationConfig()
    assert inclination_angle_deg(cfg) == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# analytical_sigma_lg
# ---------------------------------------------------------------------------


def test_analytical_sigma_lg_computation():
    cfg = SimulationConfig(
        multiphase={"eos": "double-well", "kappa": 0.02, "rho_l": 1.0, "rho_v": 0.5, "interface_width": 2},
        grid_shape=(8, 8),
        tau=0.8,
        nt=10,
    )
    expected = (2.0 / 3.0) * (0.02 / 2) * (0.5**2)
    assert analytical_sigma_lg(cfg) == pytest.approx(expected)


# ---------------------------------------------------------------------------
# interpolate_interface
# ---------------------------------------------------------------------------


def test_interpolate_interface_returns_ordered_pair_and_topology():
    rho_2d = _droplet_rho_2d()
    xl, xr, is_bubble = interpolate_interface(rho_2d[:, 1], _RHO_MEAN)
    assert xl < xr
    assert is_bubble is False


def test_interpolate_interface_labels_a_bubble_positionally():
    """Inverting the phases must keep left/right ordered and flip the topology flag."""
    rho_2d = _droplet_rho_2d()
    inverted = _RHO_L + _RHO_V - rho_2d
    xl_drop, xr_drop, _ = interpolate_interface(rho_2d[:, 1], _RHO_MEAN)
    xl, xr, is_bubble = interpolate_interface(inverted[:, 1], _RHO_MEAN)
    assert is_bubble is True
    assert xl < xr
    # Same interface positions — only which side is dense has changed.
    assert xl == pytest.approx(xl_drop)
    assert xr == pytest.approx(xr_drop)


@pytest.mark.parametrize("patch_at", [3, 26])
def test_interpolate_interface_skips_a_patch_on_either_side(patch_at):
    """A one-cell vapour patch ahead of a bubble is not the inclusion, at lower or higher x.

    Taking the first two crossings took a patch at lower x as the inclusion (a
    bubble rising toward -x); the pair bounding the longest run does not.
    """
    row = np.full(30, _RHO_L)
    row[10:20] = _RHO_V
    row[patch_at] = _RHO_V
    xl, xr, is_bubble = interpolate_interface(row, _RHO_MEAN)
    assert is_bubble is True
    assert 9 < xl < 10
    assert 19 < xr < 20


def test_interpolate_interface_without_an_interface_raises():
    flat = np.full(30, _RHO_L)
    with pytest.raises(IndexError):
        interpolate_interface(flat, _RHO_MEAN)


# ---------------------------------------------------------------------------
# contact_angles_from_rho and contact_lines_from_rho
# ---------------------------------------------------------------------------


def test_contact_angles_from_rho_returns_two_floats():
    rho_2d = _droplet_rho_2d()
    ca_l, ca_r = contact_angles_from_rho(rho_2d, _RHO_MEAN)
    assert isinstance(ca_l, float)
    assert isinstance(ca_r, float)
    # Both contact angles should be in a physically plausible range
    assert 0 < ca_l < 180
    assert 0 < ca_r < 180


def test_contact_lines_from_rho_returns_left_right():
    rho_2d = _droplet_rho_2d()
    xl, xr = contact_lines_from_rho(rho_2d, _RHO_MEAN)
    assert xl < xr


def _offset_circle_rho_2d(nx: int = 64, ny: int = 32, cx: float = 32.0, cy: float = 10.0, r: float = 18.0):
    """A ``(nx, ny)`` circular droplet whose centre may sit off-grid."""
    x = np.arange(nx, dtype=float)[:, None]
    y = np.arange(ny, dtype=float)[None, :]
    return np.where(np.sqrt((x - cx) ** 2 + (y - cy) ** 2) < r, _RHO_L, _RHO_V)


@pytest.mark.parametrize("wall_edge", [Edge.BOTTOM, Edge.TOP, Edge.LEFT, Edge.RIGHT])
def test_fallback_matches_live_measurement(wall_edge: Edge):
    """The numpy fallback must agree with the JAX live path on every wall.

    The live simulation writes ``ca_*`` from ``compute_contact_angle``; the
    numpy ``contact_angles_from_rho`` runs only when those keys are absent. If
    the two disagreed, a top-wall run would report different angles depending
    on whether the snapshot happened to carry the scalars.
    """
    import jax.numpy as jnp
    from src.operators.wetting._contact_angle import compute_contact_angle
    from src.operators.wetting._contact_line import compute_contact_line_location

    # Orient the base droplet so it sits on the requested wall.
    base = _offset_circle_rho_2d()
    if wall_edge is Edge.TOP:
        rho_2d = base[:, ::-1]
    elif wall_edge is Edge.LEFT:
        rho_2d = base.T
    elif wall_edge is Edge.RIGHT:
        rho_2d = base.T[::-1, :]
    else:
        rho_2d = base

    rho_5d = jnp.asarray(rho_2d)[:, :, None, None, None].astype(jnp.float64)

    ca_l_np, ca_r_np = contact_angles_from_rho(rho_2d, _RHO_MEAN, wall_edge)
    ca_l_jx, ca_r_jx = compute_contact_angle(rho_5d, jnp.array(_RHO_MEAN), edge=wall_edge)
    np.testing.assert_allclose([ca_l_np, ca_r_np], [float(ca_l_jx), float(ca_r_jx)], atol=1e-9)

    cll_l_np, cll_r_np = contact_lines_from_rho(rho_2d, _RHO_MEAN, wall_edge)
    cll_l_jx, cll_r_jx = compute_contact_line_location(rho_5d, ca_l_jx, ca_r_jx, jnp.array(_RHO_MEAN), edge=wall_edge)
    # The numpy CLL reads row 1 while the JAX CLL reads row 0 and projects by
    # the contact angle — so compare only their ordering, which both must share.
    assert cll_l_np < cll_r_np
    assert float(cll_l_jx) < float(cll_r_jx)


# ---------------------------------------------------------------------------
# center_of_mass and avg_x_location
# ---------------------------------------------------------------------------


def test_center_of_mass_symmetric_droplet():
    rho_2d = _droplet_rho_2d(nx=30, ny=10, lo=10, hi=20)
    cm_x, cm_y = center_of_mass(rho_2d, _RHO_MEAN)
    # Symmetric droplet centred at x≈14.5
    assert 9 < cm_x < 21
    assert 0 <= cm_y < 10


def test_avg_x_location():
    rho_2d = _droplet_rho_2d(nx=30, ny=10, lo=10, hi=20)
    avg_x = avg_x_location(rho_2d, _RHO_MEAN, offset_x=15.0)
    # Should be close to 0 for a centred droplet with offset=15
    assert abs(avg_x) < 2.0


def _bubble_rho_2d(nx: int = 30, ny: int = 10, lo: int = 10, hi: int = 20) -> np.ndarray:
    """A vapour inclusion in a liquid ambient — the phase-inverted twin of :func:`_droplet_rho_2d`."""
    rho = np.full((nx, ny), _RHO_L)
    rho[lo:hi, :] = _RHO_V
    return rho


def test_inclusion_mask_selects_the_minority_phase_for_either_topology():
    """The whole point: `rho > rho_mean` would return the ambient for a bubble."""
    lo, hi = 10, 20
    droplet = inclusion_mask_2d(_droplet_rho_2d(nx=30, ny=10, lo=lo, hi=hi), _RHO_MEAN)
    bubble = inclusion_mask_2d(_bubble_rho_2d(nx=30, ny=10, lo=lo, hi=hi), _RHO_MEAN)
    # Both select exactly the inclusion columns, never the ambient.
    np.testing.assert_array_equal(droplet, bubble)
    assert droplet[lo:hi, :].all()
    assert not droplet[:lo, :].any()
    assert not droplet[hi:, :].any()


def test_inclusion_mask_follows_an_explicit_phase():
    """With the phase given, the mask is that phase even when it is the majority."""
    rho_2d = _bubble_rho_2d(nx=30, ny=10, lo=5, hi=25)  # vapour in 20 of 30 columns
    vapour = inclusion_mask_2d(rho_2d, _RHO_MEAN, DispersedPhase.VAPOUR)
    liquid = inclusion_mask_2d(rho_2d, _RHO_MEAN, DispersedPhase.LIQUID)
    assert vapour[5:25, :].all()
    assert not vapour[:5, :].any()
    np.testing.assert_array_equal(liquid, ~vapour)
    np.testing.assert_array_equal(inclusion_mask_2d(rho_2d, _RHO_MEAN), liquid)  # minority rule


def test_center_of_mass_tracks_a_bubble_not_its_ambient():
    """An off-centre bubble's CoM must sit in the bubble, not at the domain centroid."""
    rho_2d = _bubble_rho_2d(nx=40, ny=10, lo=4, hi=14)
    cm_x, _ = center_of_mass(rho_2d, _RHO_MEAN)
    assert 4 < cm_x < 14  # inside the inclusion; the liquid-ambient answer is ~22


def test_avg_x_location_tracks_a_bubble_not_its_ambient():
    rho_2d = _bubble_rho_2d(nx=40, ny=10, lo=4, hi=14)
    avg_x = avg_x_location(rho_2d, _RHO_MEAN, offset_x=9.0)
    assert abs(avg_x) < 1.0  # the inclusion is centred on the offset


def test_mean_velocity_averages_over_the_inclusion_not_the_liquid():
    """A bubble moving through still liquid must report its own velocity."""
    rho_2d = _bubble_rho_2d(nx=40, ny=10, lo=4, hi=14)
    u_x = np.where(rho_2d < _RHO_MEAN, 0.5, 0.0)
    u_y = np.zeros_like(u_x)
    avg_ux, avg_uy = mean_velocity_in_inclusion(u_x, u_y, rho_2d, _RHO_MEAN)
    assert avg_ux == pytest.approx(0.5)  # averaging over the liquid would give 0.0
    assert avg_uy == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# backward_diff
# ---------------------------------------------------------------------------


def test_backward_diff_unit_gaps():
    arr = np.array([0.0, 2.0, 4.0, 8.0])
    diff = backward_diff(arr, np.array([0, 1, 2, 3]), 1)
    np.testing.assert_allclose(diff, [0.0, 2.0, 2.0, 4.0])


def test_backward_diff_uniform_gaps_greater_than_one():
    arr = np.array([0.0, 10.0, 20.0, 30.0])
    diff = backward_diff(arr, np.array([0, 10, 20, 30]), 10)
    # Each step is 10 position / 10 iterations = 1.0
    np.testing.assert_allclose(diff[1:], [1.0, 1.0, 1.0])


def test_backward_diff_uses_actual_gap_not_nominal_interval():
    """A run whose snapshots were pruned must not report inflated velocities."""
    arr = np.array([0.0, 0.5, 1.0])
    iterations = np.array([0, 10, 50])

    diff = backward_diff(arr, iterations, 10)

    # Second gap is 40, not the nominal 10: 0.5/40, not 0.5/10.
    np.testing.assert_allclose(diff, [0.0, 0.05, 0.0125])


def test_backward_diff_repeated_iteration_yields_zero_not_inf():
    arr = np.array([0.0, 3.0, 6.0])

    diff = backward_diff(arr, np.array([0, 5, 5]), 5)

    np.testing.assert_allclose(diff, [0.0, 0.6, 0.0])


def test_backward_diff_leading_element_is_zero():
    diff = backward_diff(np.array([7.0, 9.0]), np.array([5, 10]), 5)

    assert diff[0] == 0.0


# ---------------------------------------------------------------------------
# parse_timestep_from_path
# ---------------------------------------------------------------------------


def test_parse_timestep_from_path_valid(tmp_path):
    p = tmp_path / "timestep_42.npz"
    assert parse_timestep_from_path(p) == 42


def test_parse_timestep_from_path_invalid_returns_minus_one(tmp_path):
    p = tmp_path / "bad_name.npz"
    assert parse_timestep_from_path(p) == -1


# ---------------------------------------------------------------------------
# _clean_dir_label
# ---------------------------------------------------------------------------


def test_clean_dir_label_strips_digit_prefix():
    assert _clean_dir_label("001_my_simulation") == "My simulation"


def test_clean_dir_label_no_digit_prefix():
    label = _clean_dir_label("my_simulation")
    assert "simulation" in label.lower()


# ---------------------------------------------------------------------------
# SimulationCsvExport — compute and render
# ---------------------------------------------------------------------------


def test_simulation_csv_export_compute_returns_empty_payload(tmp_path):
    cfg = _wetting_config()
    op = SimulationCsvExport(config=cfg)
    result = op.compute([])
    assert result["iters"].size == 0
    assert result["values"].size == 0


def test_simulation_csv_export_render_shows_placeholder():
    cfg = _wetting_config()
    op = SimulationCsvExport(config=cfg)
    fig, ax = plt.subplots()
    try:
        op.render(ax, {"iters": np.array([]), "values": np.array([])})
        assert "CSV export operator" in ax.get_title()
    finally:
        plt.close(fig)


# ---------------------------------------------------------------------------
# build_simulation_csv
# ---------------------------------------------------------------------------


def test_build_simulation_csv_skips_a_run_without_a_wetting_wall(tmp_path):
    cfg = SimulationConfig(
        multiphase={"eos": "double-well", "kappa": 0.02, "rho_l": 1.0, "rho_v": 0.5, "interface_width": 2},
        grid_shape=(8, 8),
        tau=0.8,
        nt=10,
    )
    result = build_simulation_csv(tmp_path, cfg)
    assert result is None


def test_build_simulation_csv_skips_missing_data_dir(tmp_path):
    cfg = SimulationConfig(
        multiphase={"eos": "double-well", "kappa": 0.02, "rho_l": _RHO_L, "rho_v": _RHO_V, "interface_width": 2},
        grid_shape=(8, 8),
        tau=0.8,
        nt=10,
    )
    result = build_simulation_csv(tmp_path, cfg)
    assert result is None


def test_build_simulation_csv_skips_empty_data_dir(tmp_path):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    cfg = SimulationConfig(
        multiphase={"eos": "double-well", "kappa": 0.02, "rho_l": _RHO_L, "rho_v": _RHO_V, "interface_width": 2},
        grid_shape=(8, 8),
        tau=0.8,
        nt=10,
    )
    result = build_simulation_csv(tmp_path, cfg)
    assert result is None


def test_build_simulation_csv_writes_file(tmp_path):
    pd = pytest.importorskip("pandas")

    data_dir = tmp_path / "data"
    data_dir.mkdir()

    rho_2d = _droplet_rho_2d(nx=30, ny=10)
    rho = rho_2d[:, :, np.newaxis, np.newaxis, np.newaxis]
    u = np.zeros((30, 10, 1, 1, 2))

    for step in (10, 20, 30):
        np.savez(data_dir / f"timestep_{step}.npz", rho=rho, u=u)

    cfg = SimulationConfig(
        multiphase={"eos": "double-well", "kappa": 0.02, "rho_l": _RHO_L, "rho_v": _RHO_V, "interface_width": 2},
        grid_shape=(30, 10),
        tau=0.8,
        nt=100,
        save_interval=10,
        initialisation={"radii": [0.3]},
        wetting={"phi_left": 1.0},
    )

    result = build_simulation_csv(tmp_path, cfg)
    assert result is not None
    assert result.exists()
    assert result.suffix == ".csv"

    df = pd.read_csv(result)
    assert "Re" in df.columns
    nu = (0.8 - 0.5) / 3.0
    r_zero = resolve_r_zero(cfg).value
    expected_re = df["avg_u_x"] * (2.0 * r_zero) / nu
    np.testing.assert_allclose(df["Re"].to_numpy(), expected_re.to_numpy())


# ---------------------------------------------------------------------------
# analyse_tree
# ---------------------------------------------------------------------------


def test_analyse_tree_returns_zero_zero_when_no_runs(tmp_path):
    n_runs, n_ok = _analyse_tree(tmp_path)
    assert (n_runs, n_ok) == (0, 0)


def test_analyse_tree_skips_init_dirs(tmp_path):
    init_dir = tmp_path / "init" / "run1"
    init_dir.mkdir(parents=True)
    (init_dir / "config.toml").write_text("[simulation_type]\nsim_type='single'\n", encoding="utf-8")
    n_runs, _ = _analyse_tree(tmp_path)
    assert n_runs == 0


def test_analyse_tree_counts_valid_run(tmp_path):
    pytest.importorskip("pandas")

    run_dir = tmp_path / "run1"
    data_dir = run_dir / "data"
    data_dir.mkdir(parents=True)

    rho_2d = _droplet_rho_2d()
    rho = rho_2d[:, :, np.newaxis, np.newaxis, np.newaxis]
    u = np.zeros((30, 10, 1, 1, 2))
    np.savez(data_dir / "timestep_10.npz", rho=rho, u=u)

    cfg = SimulationConfig(
        multiphase={"eos": "double-well", "kappa": 0.02, "rho_l": _RHO_L, "rho_v": _RHO_V, "interface_width": 2},
        grid_shape=(30, 10),
        tau=0.8,
        nt=100,
        save_interval=10,
        initialisation={"radii": [0.3]},
        simulation_name="test_run",
    )

    # Write a config.toml so the discovery loop finds the run
    (run_dir / "config.toml").write_text("", encoding="utf-8")
    with (
        patch("src.cli.analysis_routing._safe_load_config", return_value=cfg),
        patch("src.cli.analysis_routing.compare_runs"),
    ):
        n_runs, _ = _analyse_tree(tmp_path)

    assert n_runs == 1
