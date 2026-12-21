"""``tud-lbm compare overview``: one Ca figure with a panel per sweep."""

from __future__ import annotations
import matplotlib.figure
import numpy as np
import pandas as pd
import pytest
from click.testing import CliRunner
from src.cli.commands import cli
from src.simulation_io.plotting.comparison_overview import X_COLUMN
from src.simulation_io.plotting.comparison_overview import OverviewPanel
from src.simulation_io.plotting.comparison_overview import legend_room
from src.simulation_io.plotting.comparison_overview import plot_comparison_overview
from src.simulation_io.plotting.comparison_overview import with_area_position
from src.simulation_io.readers import DictAdapter
from src.simulation_io.readers import TomlAdapter

_DATE = "2026-01-02"


def _series(peak: float, *, crosses: bool = True) -> pd.DataFrame:
    """A slow pre-step run, a plateau at *peak* over X in (-1, 1.4), then a slow post-step run."""
    x = np.linspace(-2.0, 3.0 if crosses else -1.5, 120)
    ca = np.where((x > -1.0) & (x < 1.4), peak, 0.3 * peak)
    return pd.DataFrame({X_COLUMN: x, "Ca": ca})


def _write_run(root, name: str, frame: pd.DataFrame, *, tau: float = 0.9, step: tuple[float, float] | None = None):
    raw = {
        "simulation_name": name,
        "grid_shape": (120, 60),
        "tau": tau,
        "multiphase": {"eos": "double-well", "kappa": 0.04, "rho_l": 1.0, "rho_v": 0.001, "interface_width": 4.0},
        "boundary_conditions": {"bottom": "wetting", "top": "bounce-back"},
        "initialisation": {"centres": [[0.3, 0.1]], "radii": [0.3], "dispersed": "liquid"},
        "wetting": {},
    }
    if step is not None:
        raw["hysteresis"] = {}
        raw["chemical_step"] = {
            "chemical_step_location": 0.5,
            "ca_advancing_pre_step": 120.0,
            "ca_receding_pre_step": 100.0,
            "ca_advancing_post_step": step[0],
            "ca_receding_post_step": step[1],
        }
    run_dir = root / _DATE / name
    run_dir.mkdir(parents=True)
    TomlAdapter().save(DictAdapter().load(raw), str(run_dir / "config.toml"))
    frame.to_csv(run_dir / "simulation_data.csv", index=False)
    return run_dir


@pytest.fixture
def figures(monkeypatch):
    """Every figure saved during the test, still holding its axes."""
    saved = []
    original = matplotlib.figure.Figure.savefig

    def _save(fig, *args, **kwargs):
        saved.append(fig)
        original(fig, *args, **kwargs)

    monkeypatch.setattr(matplotlib.figure.Figure, "savefig", _save)
    return saved


def test_legend_room_is_below_the_lowest_plateau():
    room = legend_room([_series(0.2), _series(0.12), _series(0.05, crosses=False)])

    assert room is not None
    assert room.left == pytest.approx(-1.0, abs=0.05)
    assert room.right == pytest.approx(1.4, abs=0.05)
    assert room.top == pytest.approx(0.12)


def test_no_legend_room_when_no_run_crosses_the_step():
    assert legend_room([_series(0.05, crosses=False)]) is None


def test_legends_fit_their_room_at_one_font_size(tmp_path, figures):
    by_oh = [_write_run(tmp_path, f"tau_{i}", _series(0.2 - 0.02 * i), tau=0.8 + 0.1 * i) for i in range(3)]
    windows = [(50.0, 30.0), (70.0, 50.0)]
    by_window = [_write_run(tmp_path, f"post_{i}", _series(0.15), step=window) for i, window in enumerate(windows)]

    out = plot_comparison_overview(
        [OverviewPanel(by_oh, ["oh"]), OverviewPanel(by_window, ["post_window"])], tmp_path / "out" / "overview.png"
    )

    assert out.is_file()
    axes = [ax for ax in figures[0].axes if ax.get_visible()]
    legends = [ax.get_legend() for ax in axes]
    for ax, legend in zip(axes, legends, strict=True):
        (x0, y0), (x1, y1) = ax.transData.inverted().transform(legend.get_window_extent().get_points())
        assert -1.0 < x0 < x1 < 1.4
        assert ax.get_ylim()[0] < y0 < y1 < 0.15
    assert len({legend.get_texts()[0].get_fontsize() for legend in legends}) == 1
    assert [text.get_text() for text in legends[1].get_texts()] == [
        r"$\theta_{A,post} = 50^\circ; \theta_{R,post} = 30^\circ$",
        r"$\theta_{A,post} = 70^\circ; \theta_{R,post} = 50^\circ$",
    ]


def test_three_panels_hide_the_fourth(tmp_path, figures):
    run_dir = _write_run(tmp_path, "pinned", _series(0.05, crosses=False))

    plot_comparison_overview([OverviewPanel([run_dir], ["oh"])] * 3, tmp_path / "overview.png")

    assert [ax.get_visible() for ax in figures[0].axes] == [True, True, True, False]


def test_post_window_label_needs_a_chemical_step(tmp_path):
    run_dir = _write_run(tmp_path, "plain", _series(0.1))

    with pytest.raises(ValueError, match="chemical_step"):
        plot_comparison_overview([OverviewPanel([run_dir], ["post_window"])], tmp_path / "overview.png")


def _sweep_folder(tmp_path, listed_root):
    sweep = tmp_path / "comparisons" / "var_tau"
    sweep.mkdir(parents=True)
    (sweep / "simulation_dirs.txt").write_text(f"{listed_root / _DATE / 'tau_a'}\n", encoding="utf-8")
    return sweep.parent


def test_command_reads_relocated_runs_and_leaves_them_alone(tmp_path):
    data_root, listed_root = tmp_path / "share", tmp_path / "gone"
    run_dir = _write_run(data_root, "tau_a", _series(0.2))
    before = {path: path.read_bytes() for path in run_dir.iterdir()}
    target = _sweep_folder(tmp_path, listed_root)
    args = ["compare", "overview", str(target), "--allowed-root", str(tmp_path), "--panel", "var_tau=oh"]

    result = CliRunner().invoke(cli, [*args, "--data-root", str(data_root)])

    assert result.exit_code == 0, result.output
    written = sorted(p.name for p in (target / "comparison_overview").iterdir())
    assert written == ["Ca_vs_x_avg_overview.pdf", "Ca_vs_x_avg_overview.png"]
    assert {path: path.read_bytes() for path in run_dir.iterdir()} == before

    missing = CliRunner().invoke(cli, args)
    assert missing.exit_code == 1
    assert "--data-root" in missing.output


@pytest.mark.parametrize("panel", ["var_tau", "var_tau=nonsense", "=oh"])
def test_command_rejects_a_malformed_panel(tmp_path, panel):
    result = CliRunner().invoke(cli, ["compare", "overview", str(tmp_path), "--panel", panel])

    assert result.exit_code == 2
    assert "SWEEP=KEY" in result.output


def test_an_older_csv_gets_its_position_over_the_area_length(tmp_path):
    run_dir = _write_run(tmp_path, "old", _series(0.1))
    config = TomlAdapter().load(str(run_dir / "config.toml"))
    old = pd.DataFrame({"avg_x_location": [-10.0, 0.0, 10.0], "travel_direction": [-1.0, -1.0, -1.0]})
    current = old.assign(**{X_COLUMN: [9.0, 9.0, 9.0]})

    derived = with_area_position(old, config)

    positions = derived[X_COLUMN].to_numpy()
    assert positions[0] == pytest.approx(-positions[2])
    assert positions[0] > 0.0
    assert with_area_position(current, config) is current
