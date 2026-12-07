"""The model comparison: windows, fits, the two force-balance closures and path re-rooting."""

from __future__ import annotations
import math
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from src.config.analysis_options import InputVariable
from src.simulation_io.analysis.model_comparison._analysis import ModelOptions
from src.simulation_io.analysis.model_comparison._analysis import analyse_run
from src.simulation_io.analysis.model_comparison._analysis import compare_models
from src.simulation_io.analysis.model_comparison._derived import cap_base_length
from src.simulation_io.analysis.model_comparison._derived import pi_threshold
from src.simulation_io.analysis.model_comparison._derived import rise_distance
from src.simulation_io.analysis.model_comparison._force_balance import Balance
from src.simulation_io.analysis.model_comparison._force_balance import StageH
from src.simulation_io.analysis.model_comparison._force_balance import measured_trajectory
from src.simulation_io.analysis.model_comparison._force_balance import stage_values
from src.simulation_io.analysis.model_comparison._force_balance import stepwise_trajectory
from src.simulation_io.analysis.model_comparison._length_fit import exp_rise
from src.simulation_io.analysis.model_comparison._length_fit import fit_exponential
from src.simulation_io.analysis.model_comparison._report import build_report
from src.simulation_io.analysis.model_comparison._runs import RunRecord
from src.simulation_io.analysis.model_comparison._runs import StageAngles
from src.simulation_io.analysis.model_comparison._runs import build_frames
from src.simulation_io.analysis.model_comparison._runs import load_relocated_config
from src.simulation_io.analysis.model_comparison._runs import reroot
from src.simulation_io.analysis.model_comparison._tables import COLUMNS
from src.simulation_io.analysis.model_comparison._tables import curve_table
from src.simulation_io.analysis.model_comparison._tables import summary_table
from src.simulation_io.analysis.model_comparison._windows import crossing_window
from src.simulation_io.analysis.model_comparison._windows import overshoot
from src.simulation_io.analysis.model_comparison._windows import plateau_slice

REFERENCE_ANGLES = StageAngles(120.0, 100.0, 70.0, 50.0)
BALANCE = Balance(bo=0.83, oh=0.40, lam=4.65)


def test_stage_values_of_the_reference_windows():
    h = stage_values(REFERENCE_ANGLES)

    assert h.pre == pytest.approx(0.326, abs=5e-4)
    assert h.step == pytest.approx(-0.516, abs=5e-4)
    assert h.post == pytest.approx(0.301, abs=5e-4)


def _stepwise(lengths=(1.25, 1.25, 1.25)):
    t_eval = np.linspace(0.0, 12.0, 600)
    return stepwise_trajectory(
        BALANCE, stage_values(REFERENCE_ANGLES), lengths, x_lj=0.2, x_tj=0.5, ca0=0.05, x0=0.0, t_eval=t_eval
    )


def test_stepwise_switches_stage_at_the_boundaries():
    traj, stage = _stepwise()

    assert np.all(np.diff(stage) >= 0)
    assert set(np.unique(stage)) == {0, 1, 2}
    assert traj.X[stage == 0].max() <= 0.2
    assert traj.X[stage == 1].min() >= 0.2
    assert traj.X[stage == 2].min() >= 0.5


def test_stepwise_is_monotonic_within_each_stage():
    traj, stage = _stepwise(lengths=(1.25, 1.6, 2.0))

    for k in range(3):
        diff = np.diff(traj.Ca[stage == k])
        assert np.all(diff >= -1e-10) or np.all(diff <= 1e-10)


def test_measured_model_with_constant_inputs_matches_its_steady_state():
    t = np.linspace(0.0, 60.0, 600)
    h = np.full(t.size, 0.326)
    length = np.full(t.size, 1.25)

    traj = measured_trajectory(BALANCE, t, t * 0.1, h, length, ca0=0.0, x0=0.0, t_eval=t, input_var=InputVariable.T)

    expected = (BALANCE.bo - 0.326) / (BALANCE.lam * 1.25)
    assert traj.Ca[-1] == pytest.approx(expected, rel=1e-6)


def test_measured_model_equals_stepwise_within_one_stage():
    t = np.linspace(0.0, 2.0, 200)
    h = StageH(0.3, 0.3, 0.3)
    step, _ = stepwise_trajectory(BALANCE, h, (1.3, 1.3, 1.3), x_lj=9.0, x_tj=10.0, ca0=0.02, x0=0.0, t_eval=t)

    meas = measured_trajectory(
        BALANCE, t, t, np.full(t.size, 0.3), np.full(t.size, 1.3), ca0=0.02, x0=0.0, t_eval=t, input_var=InputVariable.T
    )

    np.testing.assert_allclose(meas.Ca, step.Ca, rtol=1e-6)


def test_exponential_fit_recovers_its_parameters():
    rng = np.random.default_rng(3)
    x = np.linspace(0.0, 1.4, 70)
    y = exp_rise(x, 1.65, 1.38, 0.18, 0.0) + 0.002 * rng.standard_normal(x.size)

    fit = fit_exponential(x, y, 0.0, 1.4)

    assert fit is not None
    assert fit.length == pytest.approx(0.18, rel=0.05)
    assert fit.y_inf == pytest.approx(1.65, abs=0.005)
    assert fit.r2 > 0.99


def test_exponential_fit_skips_backward_frames():
    x = np.array([0.0, 0.1, 0.05, 0.2, 0.3, 0.4, 0.5, 0.6])
    y = exp_rise(x, 2.0, 1.0, 0.2, 0.0)
    y[2] = 50.0  # a frame where the inclusion moved backward

    fit = fit_exponential(x, y, 0.0, 1.0)

    assert fit is not None
    assert fit.y_inf == pytest.approx(2.0, abs=1e-3)


def test_overshoot_against_a_hand_built_series():
    ca = np.concatenate([np.full(5, 0.1), [0.15, 0.2, 0.22, 0.21], np.full(16, 0.2)])

    result = overshoot(ca, 5, len(ca) - 1)

    assert result.plateau == pytest.approx(0.2)
    assert result.peak == pytest.approx((0.2 + 0.22 + 0.21) / 3)
    assert result.pct == pytest.approx(100.0 * (result.peak / 0.2 - 1.0))


def test_plateau_slice_is_the_last_30_percent_without_the_final_5():
    sl = plateau_slice(10, 109)

    assert (sl.start, sl.stop) == (80, 105)


def test_crossing_window_with_held_trailing_line():
    lead = np.array([70.0, 75.0, 80.0, 81.0, 85.0, 90.0])
    trail = np.array([40.0, 45.0, 60.0, 79.0, 79.37, 79.5])

    window = crossing_window(lead, trail, step_x=80.4, edge_width=1.0, travel=1.0)

    assert window is not None
    assert window.i_lj == 3
    assert window.i_tj == 4
    assert window.tj_reached


def test_rise_distance_of_an_exponential():
    x = np.linspace(0.0, 2.0, 2001)
    ca = 0.2 - 0.1 * np.exp(-x / 0.25)

    distance = rise_distance(x, ca, 0, x.size - 1, float(ca[0]), float(ca[-1]))

    assert distance == pytest.approx(0.25, rel=0.02)


def test_pi_threshold_separable_and_not():
    pi = np.array([0.5, 0.7, 1.4, 2.0])

    separable = pi_threshold(pi, np.array([True, True, False, False]))
    overlap = pi_threshold(pi, np.array([True, False, True, False]))

    assert separable.value == pytest.approx(math.sqrt(0.7 * 1.4))
    assert math.isnan(overlap.value)
    assert "not separable" in overlap.verdict


def test_cap_base_length_of_a_half_disc():
    assert cap_base_length(math.pi / 2, 90.0) == pytest.approx(2.0)


def test_reroot_replaces_the_part_before_the_date_folder(tmp_path):
    path = "/scratch/user/TUD_LBM_data/2026-10-01/00-08-52_init/data/timestep_50000.npz"

    moved = reroot(path, tmp_path)

    assert moved == tmp_path / "2026-10-01" / "00-08-52_init" / "data" / "timestep_50000.npz"
    assert reroot(path, None) == Path(path)
    assert reroot("/no/date/here", tmp_path) == Path("/no/date/here")


def test_load_relocated_config_leaves_the_run_directory_alone(tmp_path):
    run_dir = tmp_path / "2026-10-01" / "run"
    run_dir.mkdir(parents=True)
    text = (
        '[simulation_type]\ngrid_shape = [16, 16]\nnt = 10\ntau = 1.0\nsimulation_name = "r"\n'
        'init_type = "standard"\ninit_dir = "/scratch/x/2026-10-01/init/data/timestep_1.npz"\n'
    )
    (run_dir / "config.toml").write_text(text, encoding="utf-8")

    config = load_relocated_config(run_dir, tmp_path)

    assert config.init_dir == str(tmp_path / "2026-10-01" / "init" / "data" / "timestep_1.npz")
    assert (run_dir / "config.toml").read_text(encoding="utf-8") == text


# --- A synthetic run through the whole analysis -------------------------------------
def _synthetic_record(name: str = "synthetic", ca_scale: float = 1.0) -> RunRecord:
    """A droplet that depins, crosses a step at x = 80 and settles, sampled at 160 frames."""
    n = 160
    it = np.arange(n) * 200.0
    s = np.linspace(0.0, 1.0, n)
    centre = 50.0 + 70.0 * s
    half = 20.0 + np.where(centre > 72.0, 6.0 * (1.0 - np.exp(-(centre - 72.0) / 4.0)), 0.0)
    left, right = centre - half, centre + half
    left = np.where(centre < 52.0, left[0], left)
    right = np.where(centre < 52.0, right[0], right)
    ca_csv = ca_scale * np.interp(right, [0.0, 80.0, 81.0, 300.0], [0.08, 0.08, 0.15, 0.15]) / 1.0
    raw = pd.DataFrame(
        {
            "iteration": it,
            "avg_x_location": centre - 80.0,
            "cll_left": left,
            "cll_right": right,
            "ca_left": np.where(left > 79.0, 50.0, 100.0),
            "ca_right": np.where(right > 80.0, 70.0, 120.0),
            "Ca": ca_csv,
        }
    )
    frames = build_frames(raw, r0=32.0, rho_l=1.0, mu=0.16, gamma=0.005, nx=200, travel=1.0)
    return RunRecord(
        name=name,
        path=Path(f"/tmp/{name}"),
        sweeps=("sweep",),
        r0=32.0,
        alpha=60.0,
        tau=0.99,
        nu=0.16,
        gamma=0.005,
        rho_l=1.0,
        g=5e-6,
        nx=200,
        step_x=80.0,
        edge_width=1.0,
        travel=1.0,
        angles=REFERENCE_ANGLES,
        frames=frames,
    )


def test_analyse_run_fills_every_figure_quantity():
    analysis = analyse_run(_synthetic_record(), 4.65, ModelOptions())

    assert not analysis.pinned
    assert analysis.window is not None
    for key in ("X_LJ", "X_TJ", "Lambda_shape", "Lambda", "Pi", "dr_over_R0", "rms_step", "rms_meas"):
        assert math.isfinite(float(analysis.scalars[key])), key
    assert analysis.scalars["X_LJ"] == pytest.approx(-20.0 / 32.0, abs=0.05)
    assert set(curve_table(analysis).columns) >= {"X_step", "Ca_step", "X_meas", "Ca_meas", "l_fit"}


def test_compare_models_marks_duplicates_and_keeps_every_column():
    first, copy = _synthetic_record("a"), _synthetic_record("b")

    result = compare_models([first, copy], first, ModelOptions(), lambda_star=4.65)

    assert result.analyses[1].duplicate_of == "a"
    assert [a.plotted for a in result.analyses] == [True, False]
    assert list(summary_table(result).columns[: len(COLUMNS)]) == COLUMNS
    assert any(line.startswith("Duplicates") for line in build_report(result))
