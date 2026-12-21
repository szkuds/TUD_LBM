"""The model comparison: windows, fits, the two force-balance closures and path re-rooting."""

from __future__ import annotations
import math
from pathlib import Path
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.text import Annotation
import src.simulation_io.analysis.model_comparison as model_comparison_package
from src.config.analysis_options import InputVariable
from src.config.analysis_options import MeasuredFriction
from src.simulation_io.analysis.model_comparison import run_model_comparison
from src.simulation_io.analysis.model_comparison._analysis import ModelComparison
from src.simulation_io.analysis.model_comparison._analysis import ModelOptions
from src.simulation_io.analysis.model_comparison._analysis import analyse_run
from src.simulation_io.analysis.model_comparison._analysis import compare_models
from src.simulation_io.analysis.model_comparison._derived import cap_base_length
from src.simulation_io.analysis.model_comparison._derived import pi_threshold
from src.simulation_io.analysis.model_comparison._derived import rise_distance
from src.simulation_io.analysis.model_comparison._force_balance import Balance
from src.simulation_io.analysis.model_comparison._force_balance import StageH
from src.simulation_io.analysis.model_comparison._force_balance import measured_trajectory
from src.simulation_io.analysis.model_comparison._force_balance import quasi_steady_beta
from src.simulation_io.analysis.model_comparison._force_balance import stage_values
from src.simulation_io.analysis.model_comparison._force_balance import stepwise_trajectory
from src.simulation_io.analysis.model_comparison._length_fit import exp_rise
from src.simulation_io.analysis.model_comparison._length_fit import fit_exponential
from src.simulation_io.analysis.model_comparison._report import build_report
from src.simulation_io.analysis.model_comparison._runs import FRAME_COLUMNS
from src.simulation_io.analysis.model_comparison._runs import load_relocated_config
from src.simulation_io.analysis.model_comparison._runs import load_run
from src.simulation_io.analysis.model_comparison._runs import load_sweeps
from src.simulation_io.analysis.model_comparison._runs import reroot
from src.simulation_io.analysis.model_comparison._tables import COLUMNS
from src.simulation_io.analysis.model_comparison._tables import curve_table
from src.simulation_io.analysis.model_comparison._tables import summary_table
from src.simulation_io.analysis.model_comparison._windows import crossing_window
from src.simulation_io.analysis.model_comparison._windows import overshoot
from src.simulation_io.analysis.model_comparison._windows import plateau_slice
from src.simulation_io.plotting.figure_config import PRINT_STYLE
from src.simulation_io.plotting.model_comparison_figure import PRINT_RC
from src.simulation_io.plotting.model_comparison_figure import build_figure
from src.simulation_io.plotting.model_comparison_figure import diagnostic_paths
from src.simulation_io.plotting.model_comparison_figure import figure_paths
from src.simulation_io.plotting.model_comparison_figure import render_diagnostics
from src.simulation_io.plotting.model_comparison_figure import render_model_vs_simulation
from tests.support.model_comparison import REFERENCE_ANGLES
from tests.support.model_comparison import load_run_stub
from tests.support.model_comparison import load_sweeps_stub
from tests.support.model_comparison import make_sweep_dirs
from tests.support.model_comparison import sweep_records
from tests.support.model_comparison import synthetic_record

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
    beta = np.full(t.size, BALANCE.lam * 1.25)

    traj = measured_trajectory(BALANCE, t, t * 0.1, h, beta, ca0=0.0, x0=0.0, t_eval=t, input_var=InputVariable.T)

    expected = (BALANCE.bo - 0.326) / (BALANCE.lam * 1.25)
    assert traj.Ca[-1] == pytest.approx(expected, rel=1e-6)


def test_measured_model_equals_stepwise_within_one_stage():
    t = np.linspace(0.0, 2.0, 200)
    h = StageH(0.3, 0.3, 0.3)
    step, _ = stepwise_trajectory(BALANCE, h, (1.3, 1.3, 1.3), x_lj=9.0, x_tj=10.0, ca0=0.02, x0=0.0, t_eval=t)

    meas = measured_trajectory(
        BALANCE,
        t,
        t,
        np.full(t.size, 0.3),
        np.full(t.size, BALANCE.lam * 1.3),
        ca0=0.02,
        x0=0.0,
        t_eval=t,
        input_var=InputVariable.T,
    )

    np.testing.assert_allclose(meas.Ca, step.Ca, rtol=1e-6)


def test_quasi_steady_beta_is_the_steady_force_balance_and_fills_resting_frames():
    h = np.full(8, 0.2)
    ca = np.array([0.0, 0.0, 0.0, 0.1, 0.1, 0.1, 0.1, 0.1])

    beta = quasi_steady_beta(1.0, h, ca)

    np.testing.assert_allclose(beta, np.full(8, (1.0 - 0.2) / 0.1))


def test_quasi_steady_model_follows_a_simulated_steady_series():
    t = np.linspace(0.0, 30.0, 300)
    ca_sim = np.full(t.size, 0.08)
    h = np.full(t.size, 0.3)
    beta = quasi_steady_beta(BALANCE.bo, h, ca_sim)

    traj = measured_trajectory(BALANCE, t, t, h, beta, ca0=0.08, x0=0.0, t_eval=t, input_var=InputVariable.T)

    np.testing.assert_allclose(traj.Ca, ca_sim, rtol=1e-6)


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
def test_analyse_run_fills_every_figure_quantity():
    analysis = analyse_run(synthetic_record(), 4.65, ModelOptions())

    assert not analysis.pinned
    assert analysis.window is not None
    for key in ("X_LJ", "X_TJ", "Lambda_shape", "Lambda", "Pi", "dr_over_R0", "rms_step", "rms_meas"):
        assert math.isfinite(float(analysis.scalars[key])), key
    assert analysis.scalars["X_LJ"] == pytest.approx(-20.0 / 32.0, abs=0.05)
    assert set(curve_table(analysis).columns) >= {"X_step", "Ca_step", "X_meas", "Ca_meas", "l_fit"}


def test_compare_models_marks_duplicates_and_keeps_every_column():
    first, copy = synthetic_record("a"), synthetic_record("b")

    result = compare_models([first, copy], first, ModelOptions(), lambda_star=4.65)

    assert result.analyses[1].duplicate_of == "a"
    assert [a.plotted for a in result.analyses] == [True, False]
    assert list(summary_table(result).columns[: len(COLUMNS)]) == COLUMNS
    assert any(line.startswith("Duplicates") for line in build_report(result))


# --- The figure, the diagnostics and the whole command path ---------------------------
def _sweep_comparison(root: Path, options: ModelOptions | None = None) -> ModelComparison:
    records = sweep_records(root)
    return compare_models(records, records[0], options or ModelOptions(), lambda_star=4.65)


def test_sweep_kinds_and_the_overshoot_threshold_of_the_synthetic_sweeps(tmp_path):
    result = _sweep_comparison(tmp_path)

    assert {a.record.name: a.kind for a in result.analyses} == {"ref": "Oh", "bo2": "Bo", "oh2": "Oh", "r2": "R0"}
    assert [a.record.name for a in result.analyses if a.scalars["overshoot"]] == ["oh2"]
    assert math.isfinite(result.pi_c)


def test_figure_and_diagnostics_write_exactly_their_listed_files(tmp_path):
    result = _sweep_comparison(tmp_path)

    written = render_model_vs_simulation(result, tmp_path)
    written += render_diagnostics(result, tmp_path)

    expected = [*figure_paths(tmp_path), *diagnostic_paths(result, tmp_path)]
    assert sorted(written) == sorted(expected)
    assert all(path.stat().st_size > 0 for path in written)


def test_figure_is_four_panels_at_the_text_width_and_keeps_the_global_style(tmp_path):
    result = _sweep_comparison(tmp_path)
    style_before = mpl.rcParams["axes.labelsize"]

    with mpl.rc_context(PRINT_RC):
        fig = build_figure(result)
    width = fig.get_size_inches()[0]
    titles = [ax.get_title(loc="left") for ax in fig.axes]
    plt.close(fig)
    written = render_model_vs_simulation(result, tmp_path)

    assert titles == ["(a)", "(b)", "(c)", "(d)"]
    assert width == pytest.approx(PRINT_STYLE.text_width_in)
    assert sorted(path.name for path in written) == ["model_vs_simulation.pdf", "model_vs_simulation.png"]
    assert mpl.rcParams["axes.labelsize"] == style_before


def _arrow_lengths(ax) -> list[float]:
    return [abs(t.xyann[0] - t.xy[0]) for t in ax.texts if isinstance(t, Annotation)]


def test_theory_lambda_in_a_sits_above_the_fitted_shape_length_in_c(tmp_path):
    result = _sweep_comparison(tmp_path)
    ref = result.reference

    with mpl.rc_context(PRINT_RC):
        fig = build_figure(result)
    a_ca, _, a_l, _ = fig.axes
    in_a, in_c = _arrow_lengths(a_ca), _arrow_lengths(a_l)
    plt.close(fig)

    assert in_a == pytest.approx([float(ref.scalars["Lambda"])])
    assert ref.crossing_fit is not None
    assert in_c == pytest.approx([ref.crossing_fit.length])


def test_the_main_measured_curve_follows_the_friction_option(tmp_path):
    quasi_steady = _sweep_comparison(tmp_path / "qs").reference
    fixed = _sweep_comparison(tmp_path / "fixed", ModelOptions(meas_beta=MeasuredFriction.FIXED)).reference

    assert quasi_steady.curves["meas"] is quasi_steady.curves["meas_qs"]
    assert fixed.curves["meas"] is fixed.curves["meas_fixed"]
    assert math.isfinite(float(quasi_steady.scalars["os_pct_meas_closure"]))


def _stub_loaders(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(model_comparison_package, "load_sweeps", load_sweeps_stub)
    monkeypatch.setattr(model_comparison_package, "load_run", load_run_stub)


def test_run_model_comparison_writes_every_output_then_refuses_to_overwrite(tmp_path, monkeypatch):
    _stub_loaders(monkeypatch)
    runs = make_sweep_dirs(tmp_path / "runs")
    out_dir = tmp_path / "out"
    options = ModelOptions()
    reference = runs["var_inc"][0]

    result = run_model_comparison(
        runs, reference=reference, out_dir=out_dir, options=options, lambda_star=4.65, command_options={"sweeps": "all"}
    )

    assert result.written
    assert all(path.is_file() for path in result.written)
    header = (out_dir / "model_comparison.csv").read_text(encoding="utf-8")
    assert header.startswith("# lambda_star_global = 4.65 (given)")
    assert "# option sweeps = all" in header
    assert result.comparison.report
    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        run_model_comparison(runs, reference=reference, out_dir=out_dir, options=options, lambda_star=4.65)


def test_run_model_comparison_reads_a_reference_outside_the_sweeps(tmp_path, monkeypatch):
    _stub_loaders(monkeypatch)
    runs = make_sweep_dirs(tmp_path / "runs")
    reference = tmp_path / "runs" / "elsewhere"
    reference.mkdir()

    result = run_model_comparison(runs, reference=reference, out_dir=tmp_path / "out", options=ModelOptions())

    assert result.comparison.reference.record.path == reference
    assert result.comparison.lambda_source.startswith("calibrated over")


# --- Reading a real run directory -----------------------------------------------------
_CHEMICAL_STEP_CONFIG = Path(__file__).parents[1] / "config" / "fixtures" / "legacy_run_chemical_step" / "config.toml"


def _run_dir(root: Path, name: str, *, csv: bool = True) -> Path:
    run_dir = root / "2026-10-01" / name
    run_dir.mkdir(parents=True)
    (run_dir / "config.toml").write_text(_CHEMICAL_STEP_CONFIG.read_text(encoding="utf-8"), encoding="utf-8")
    if csv:
        n = 10
        table = pd.DataFrame(
            {
                "iteration": np.arange(n) * 50.0,
                "avg_x_location": np.linspace(-20.0, -10.0, n),
                "cll_left": np.linspace(30.0, 40.0, n),
                "cll_right": np.linspace(90.0, 100.0, n),
                "ca_left": np.full(n, 100.0),
                "ca_right": np.full(n, 120.0),
                "Ca": np.full(n, 0.01),
            }
        )
        table.to_csv(run_dir / "simulation_data.csv", index=False)
    return run_dir


def test_load_sweeps_reads_each_run_once_with_all_its_sweeps(tmp_path):
    shared, other = _run_dir(tmp_path, "shared"), _run_dir(tmp_path, "other")

    records = load_sweeps({"var_inc": [shared, other], "var_tau": [shared]}, None)

    assert [r.path for r in records] == [shared, other]
    assert records[0].sweeps == ("var_inc", "var_tau")
    first = records[0]
    assert first.angles == REFERENCE_ANGLES
    assert first.alpha == pytest.approx(60.0)
    assert first.travel == pytest.approx(1.0)
    assert first.nx == 256
    assert list(first.frames.columns) == list(FRAME_COLUMNS)
    assert first.frames["Ca"].to_numpy() == pytest.approx(first.rho_l * 0.01)
    assert first.mu == pytest.approx(first.rho_l * first.nu)


def test_load_run_without_its_csv_names_the_command_that_builds_it(tmp_path):
    run_dir = _run_dir(tmp_path, "bare", csv=False)

    with pytest.raises(ValueError, match="visualise analysis"):
        load_run(run_dir, (), None)


def test_load_run_refuses_a_run_without_a_chemical_step(tmp_path):
    run_dir = _run_dir(tmp_path, "flat")
    config = run_dir / "config.toml"
    text = config.read_text(encoding="utf-8")
    start = text.index("[chemical_step]")
    config.write_text(text[:start] + text[text.index("[gravity_masked_force]") :], encoding="utf-8")

    with pytest.raises(ValueError, match="needs gamma, rho_l, gravity and a chemical step"):
        load_run(run_dir, (), None)
