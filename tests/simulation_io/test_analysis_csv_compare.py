"""Branch-oriented tests for analysis CSV export and comparison helpers."""

from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from src.cli.analysis_routing import analyse_runs
from src.cli.analysis_routing import resolve_run_set
from src.config import SimulationConfig
from src.config.boundary import Edge
from src.config.initialisation import DispersedPhase
from src.simulation_io.analysis.droplet_metrics import DropletSeries
from src.simulation_io.analysis.droplet_metrics import MetricScales
from src.simulation_io.plotting._simulation_csv import build_simulation_csv
from src.simulation_io.plotting.run_comparison import _clean_dir_label
from src.simulation_io.plotting.run_comparison import _safe_load_config


def _analyse_tree(parent):
    """``(runs found, runs with a CSV)`` for every run under *parent*, as ``compare runs`` does it."""
    run_set = resolve_run_set(parent)
    return len(run_set.run_dirs), analyse_runs(run_set, Path(parent) / "comparison_analysis")


def _wetting_config() -> SimulationConfig:
    return SimulationConfig(
        multiphase={"eos": "double-well", "kappa": 0.02, "rho_l": 1.0, "rho_v": 0.2, "interface_width": 2},
        forces={"gravity_force": {"force_g": 1e-6, "inclination_angle_deg": 30.0}},
        grid_shape=(16, 12),
        tau=0.9,
        nt=20,
        save_interval=5,
        initialisation={"radii": [0.25], "centres": [[0.5, 0.5]]},
        wetting={"phi_left": 1.0},
    )


def _write_snapshot(path: Path, step: int, ux: float, uy: float) -> None:
    rho = np.full((16, 12, 1, 1, 1), 0.2)
    rho[4:12, 1:8, 0, 0, 0] = 1.0

    u = np.zeros((16, 12, 1, 1, 2))
    u[:, :, 0, 0, 0] = ux
    u[:, :, 0, 0, 1] = uy

    np.savez(
        path / f"timestep_{step}.npz",
        rho=rho,
        u=u,
        ca_left=np.array(80.0),
        ca_right=np.array(95.0),
        cll_left=np.array(3.0 + step * 0.1),
        cll_right=np.array(10.0 + step * 0.1),
    )


def test_build_simulation_csv_writes_expected_columns(tmp_path: Path):
    run_dir = tmp_path / "run"
    data_dir = run_dir / "data"
    data_dir.mkdir(parents=True)

    _write_snapshot(data_dir, 5, ux=0.02, uy=0.01)
    _write_snapshot(data_dir, 10, ux=0.03, uy=0.01)

    out = build_simulation_csv(run_dir, _wetting_config())

    assert out is not None
    assert out.exists()
    csv_path = Path(out)
    df = pd.read_csv(csv_path)
    assert {"iteration", "Ca", "Ca_norm", "ca_left", "ca_right", "v_left"}.issubset(df.columns)


def test_build_simulation_csv_skips_unsupported_sim_type(tmp_path: Path):
    run_dir = tmp_path / "run"
    (run_dir / "data").mkdir(parents=True)
    cfg = SimulationConfig(grid_shape=(8, 8), tau=0.8, nt=2)

    assert build_simulation_csv(run_dir, cfg) is None


def _series(*, incl_deg: float, travel: float = 1.0) -> DropletSeries:
    """A two-sample series with simple, hand-checkable scales."""
    scales = MetricScales(
        rho_mean=0.6,
        rho_l=1.0,
        sigma_measured=None,
        sigma_analytical=0.5,
        nu=0.1,
        r_zero=2.0,
        r_zero_is_fallback=False,
        offset_x=8.0,
        incl_deg=incl_deg,
        save_interval=5,
        wall_edge=Edge.BOTTOM,
        omega=10.0,
        dispersed=DispersedPhase.LIQUID,
    )
    return DropletSeries(
        iteration=np.array([5, 10]),
        avg_u_x=np.array([0.01, 0.02]),
        avg_u_y=np.array([0.0, 0.0]),
        avg_x_location=np.array([2.0, 3.0]),
        cll_left=np.array([1.0, 1.5]),
        cll_right=np.array([4.0, 5.0]),
        theta_left=np.array([80.0, 81.0]),
        theta_right=np.array([95.0, 94.0]),
        cm_x=np.array([5.0, 5.5]),
        cm_y=np.array([3.0, 3.2]),
        scales=scales,
        travel=travel,
    )


def test_ca_norm_divides_by_sine_of_inclination_when_positive():
    """At 30 degrees, Ca_norm is Ca / sin(30) = Ca / 0.5."""
    series = _series(incl_deg=30.0)

    assert np.allclose(series.ca_norm, series.ca / 0.5)


def test_ca_norm_keeps_the_travel_frame_sign_on_a_negative_inclination():
    """At -30 degrees the normalisation is by |sin|, so a forward Ca stays positive."""
    series = _series(incl_deg=-30.0, travel=-1.0)

    assert np.allclose(series.ca_norm, series.ca / 0.5)
    assert np.all(series.ca_norm < 0.0)  # avg_u_x > 0 against travel -1: moving backward


def test_ca_norm_equals_ca_when_not_inclined():
    """With no inclination there is nothing to normalise against."""
    series = _series(incl_deg=0.0)

    assert np.allclose(series.ca_norm, series.ca)


def test_contact_length_is_line_separation_over_initial_area():
    """L = |x_R - x_L| = 3.0, 3.5 and L/Omega_D with Omega_D = 10."""
    series = _series(incl_deg=0.0)

    assert np.allclose(series.contact_length, [3.0, 3.5])
    assert np.allclose(series.contact_length_norm, [0.3, 0.35])
    assert {"L", "L_over_Omega"}.issubset(series.to_dataframe().columns)


def test_weber_number_is_liquid_inertia_over_surface_tension():
    """We = rho_l * u^2 * 2R_0 / sigma: 1.0 * 0.01^2 * 4.0 / 0.5 = 8e-4 for the first sample."""
    series = _series(incl_deg=0.0)

    assert np.allclose(series.we, [8e-4, 3.2e-3])
    assert "We" in series.to_dataframe().columns


def test_safe_load_config_returns_none_on_parse_error(monkeypatch, tmp_path: Path):
    bad = tmp_path / "config.toml"
    bad.write_text("bad = [", encoding="utf-8")

    def _raise_load(_self, _path):
        msg = "broken config"
        raise ValueError(msg)

    monkeypatch.setattr("src.simulation_io.readers.TomlAdapter.load", _raise_load)

    assert _safe_load_config(bad) is None


def test_clean_dir_label_removes_numeric_prefix_and_underscores():
    assert _clean_dir_label("001_case_alpha") == "Case alpha"
    assert _clean_dir_label("plain_name") == "Plain name"


def test_analyse_tree_skips_special_folders(monkeypatch, tmp_path: Path):
    parent = tmp_path / "runs"
    run_ok = parent / "001_valid"
    run_skip_init = parent / "init" / "002_skip"
    run_skip_cmp = parent / "comparison_analysis" / "003_skip"

    run_ok.mkdir(parents=True)
    run_skip_init.mkdir(parents=True)
    run_skip_cmp.mkdir(parents=True)

    for rd in (run_ok, run_skip_init, run_skip_cmp):
        (rd / "config.toml").write_text("[simulation_type]\ntype='single_phase'\n", encoding="utf-8")

    cfg = _wetting_config()
    monkeypatch.setattr("src.cli.analysis_routing._safe_load_config", lambda _p: cfg)
    monkeypatch.setattr(
        "src.cli.analysis_routing.build_simulation_csv", lambda rd, _cfg: Path(rd) / "simulation_data.csv"
    )

    called = {"n": 0}

    def _fake_compare(_run_dirs, _out_dir, _label_keys=None, *, show_titles=True):
        called["n"] += 1

    monkeypatch.setattr("src.cli.analysis_routing.compare_runs", _fake_compare)

    n_runs, n_ok = _analyse_tree(parent)

    assert n_runs == 1
    assert n_ok == 1
    assert called["n"] == 1


@pytest.mark.parametrize("phase", ["vapour", "liquid"])
def test_comparison_ca_plot_keeps_the_fluid_ca(phase):
    """01/02 plot the fluid-velocity Ca for both phases; the centroid speed is 05/06 (Ca_cm)."""
    import matplotlib as mpl

    mpl.use("Agg")
    import matplotlib.pyplot as plt
    from src.simulation_io.plotting.run_comparison import _plot_comparison_entry

    frame = pd.DataFrame(
        {"x": [0.0, 1.0], "Ca": [1.0, 3.0], "Ca_kinematic": [2.0, 4.0], "dispersed_phase": [phase, phase]}
    )
    fig, ax = plt.subplots()
    _plot_comparison_entry(ax, frame, {"y": "Ca"}, "x", "C0", "o", "run")

    np.testing.assert_allclose(np.asarray(ax.collections[0].get_offsets())[:, 1], [1.0, 3.0])
    plt.close(fig)


@pytest.mark.parametrize(
    ("phases", "inclusion", "centre"),
    [
        (["vapour", "vapour"], "vapour", "area centroid"),
        (["liquid"], "liquid", "centre of mass"),
        (["vapour", "liquid"], "inclusion", "centre"),
        ([None], "inclusion", "centre"),
    ],
)
def test_comparison_titles_name_the_measured_region(phases, inclusion, centre):
    """The titles say which phase the speeds are measured on; a mixed or old set stays generic."""
    from src.simulation_io.plotting.run_comparison import _title_terms

    entries = [
        {"data": pd.DataFrame({"Ca": [1.0]} if phase is None else {"Ca": [1.0], "dispersed_phase": [phase]})}
        for phase in phases
    ]

    assert _title_terms(entries) == {"inclusion": inclusion, "centre": centre}
