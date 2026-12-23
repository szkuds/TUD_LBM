"""The paper's stage figure (``stage_figure``), its command and the print standard it keeps."""

from __future__ import annotations
from dataclasses import replace
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pytest
from click.testing import CliRunner
from matplotlib.collections import PathCollection

mpl.use("Agg")

from src.cli.commands import cli
from src.cli.commands.visualise import _load_run_config
from src.config import SimulationConfig
from src.simulation_io.plotting.figure_builder import FigureBuilder
from src.simulation_io.plotting.figure_config import PRINT_STYLE
from src.simulation_io.plotting.stage_figure import SweepPanel
from src.simulation_io.plotting.stage_figure import match_stages
from src.simulation_io.plotting.stage_figure import place_legend
from src.simulation_io.plotting.stage_figure import save_print_figure
from src.simulation_io.plotting.stage_figure import stage_figure
from src.simulation_io.readers import TomlAdapter
from tests.simulation_io.test_comparison_overview import _series
from tests.simulation_io.test_comparison_overview import _write_run

_DATE = "2026-01-02"
_STEPS = (0, 5, 10, 15)


def _config() -> SimulationConfig:
    return SimulationConfig(
        multiphase={"eos": "double-well", "kappa": 0.02, "rho_l": 1.0, "rho_v": 0.2, "interface_width": 2},
        grid_shape=(16, 12),
        tau=0.9,
        nt=20,
        save_interval=5,
        wetting={"phi_left": 1.0},
        initialisation={"radii": [0.25], "centres": [[0.5, 0.5]]},
    )


def _write_snapshots(data_dir) -> list:
    data_dir.mkdir(parents=True, exist_ok=True)
    for i, step in enumerate(_STEPS):
        rho = np.full((16, 12, 1, 1, 1), 0.2)
        rho[4 + i : 12 + i, 1:8, 0, 0, 0] = 1.0
        np.savez(
            data_dir / f"timestep_{step}.npz",
            rho=rho,
            u=np.zeros((16, 12, 1, 1, 2)),
            ca_left=np.array(85.0 + i),
            ca_right=np.array(95.0 + i),
            cll_left=np.array(3.0 + i),
            cll_right=np.array(10.0 + i),
        )
    return sorted(data_dir.glob("timestep_*.npz"))


def _reference_run(root):
    run_dir = root / _DATE / "reference"
    files = _write_snapshots(run_dir / "data")
    TomlAdapter().save(_config(), str(run_dir / "config.toml"))
    return run_dir, files


def test_stage_figure_is_drawn_at_the_print_size(tmp_path):
    fig = stage_figure(_config(), _write_snapshots(tmp_path), [0, 10])

    assert fig.get_figwidth() == pytest.approx(PRINT_STYLE.text_width_in)
    main = fig.axes[0]
    letters = [text for text in main.texts if text.get_text() in ("A", "B")]
    assert [text.get_fontsize() for text in letters] == [PRINT_STYLE.stage_letter_fontsize] * 2
    assert main.xaxis.label.get_fontsize() == PRINT_STYLE.axis_label_fontsize
    sizes = {
        float(size) for points in main.collections if isinstance(points, PathCollection) for size in points.get_sizes()
    }
    assert sizes == {PRINT_STYLE.contact_line_marker_size}
    assert {text.get_text() for text in fig.texts} == {"A", "B"}
    plt.close(fig)


def test_stage_figure_with_a_sweep_letters_its_panels(tmp_path):
    frames = [_series(0.2), _series(0.1)]
    sweep = SweepPanel(frames, ["one", "two"])

    fig = stage_figure(_config(), _write_snapshots(tmp_path), [5], sweep)

    assert {"(a)", "(b)", "(c)", "A"} <= {text.get_text() for text in fig.texts}
    sweep_ax = fig.axes[2]
    legend = sweep_ax.get_legend()
    assert legend is not None
    assert [text.get_text() for text in legend.get_texts()] == ["one", "two"]
    plt.close(fig)


def test_match_stages_takes_the_nearest_snapshot_once_each(tmp_path):
    files = _write_snapshots(tmp_path)

    matched = match_stages(files, [14, 4, 6])

    assert [step for step, _ in matched] == [5, 15]
    with pytest.raises(ValueError, match="at most 26"):
        match_stages(files, list(range(27)))
    assert match_stages([], [0]) == []


def test_stage_figure_without_snapshots_raises():
    with pytest.raises(ValueError, match="no snapshot"):
        stage_figure(_config(), [], [0])


def test_place_legend_keeps_clear_of_the_data():
    fig, ax = plt.subplots(figsize=(4, 3))
    x, y = np.meshgrid(np.linspace(0, 0.45, 20), np.linspace(0, 1, 20))
    ax.scatter(x.ravel(), y.ravel(), label="left half")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)

    assert place_legend(ax, (ax,), prefer=(0.0, 0.5))
    legend = ax.get_legend()
    assert legend is not None
    box = legend.get_window_extent()
    assert ax.transData.inverted().transform((box.x0, box.y0))[0] > 0.45

    ax.scatter(*np.meshgrid(np.linspace(0, 1, 40), np.linspace(0, 1, 40)))
    assert not place_legend(ax, (ax,))
    plt.close(fig)


def test_place_legend_larger_than_its_axes():
    fig, ax = plt.subplots(figsize=(0.5, 0.5))
    ax.scatter([0.5], [0.5], label="a label far wider than these axes")

    assert not place_legend(ax, (ax,))
    plt.close(fig)


def test_save_print_figure_writes_a_pdf_and_a_png(tmp_path):
    fig, _ = plt.subplots()

    paths = save_print_figure(fig, tmp_path / "out" / "figure")

    assert [path.name for path in paths] == ["figure.pdf", "figure.png"]
    assert all(path.is_file() for path in paths)
    plt.close(fig)


def test_snapshot_fig_is_saved_as_a_print_figure(tmp_path):
    run_dir, files = _reference_run(tmp_path)
    builder = FigureBuilder(config=_config(), run_dir=run_dir, fields=["snapshot_fig"])
    for operator in builder.analysis_operators:
        operator.timesteps = [0, 10]

    saved = builder.build_analysis(files)

    assert sorted(path.name for path in saved) == ["snapshot_fig.pdf", "snapshot_fig.png"]


def test_compare_stages_draws_the_run_alone_and_with_a_sweep(tmp_path):
    run_dir, _ = _reference_run(tmp_path)
    before = (run_dir / "config.toml").read_bytes()
    stages = ["--timestep", "0", "--timestep", "10"]

    alone = CliRunner().invoke(cli, ["compare", "stages", str(run_dir), *stages])

    assert alone.exit_code == 0, alone.output
    assert sorted(p.name for p in (run_dir / "plots" / "analysis").iterdir()) == [
        "stage_figure.pdf",
        "stage_figure.png",
    ]
    sweep_dirs = [
        _write_run(tmp_path / "sweep", f"tau_{i}", _series(0.2 - 0.05 * i), tau=0.8 + 0.2 * i) for i in (0, 1)
    ]
    listing = tmp_path / "sweep" / "simulation_dirs.txt"
    listing.write_text("\n".join(map(str, sweep_dirs)), encoding="utf-8")
    args = [*stages, "--sweep", str(listing), "--allowed-root", str(tmp_path)]

    paired = CliRunner().invoke(cli, ["compare", "stages", str(run_dir), *args])

    assert paired.exit_code == 0, paired.output
    assert (tmp_path / "sweep" / "stage_figure" / "stage_figure.pdf").is_file()
    assert (run_dir / "config.toml").read_bytes() == before


def test_compare_stages_needs_snapshots(tmp_path):
    run_dir = tmp_path / _DATE / "empty"
    run_dir.mkdir(parents=True)
    TomlAdapter().save(_config(), str(run_dir / "config.toml"))

    result = CliRunner().invoke(cli, ["compare", "stages", str(run_dir), "--timestep", "0"])

    assert result.exit_code == 2
    assert "no snapshots" in result.output


def test_visualise_data_root_re_roots_the_init_field(tmp_path):
    moved = f"/scratch/user/{_DATE}/init/data/timestep_0.npz"
    run_dir = tmp_path / _DATE / "run"
    run_dir.mkdir(parents=True)
    TomlAdapter().save(replace(_config(), init_dir=moved), str(run_dir / "config.toml"))

    kept = _load_run_config(run_dir).init_dir
    re_rooted = _load_run_config(run_dir, tmp_path / "archive").init_dir

    assert kept == moved
    assert re_rooted == str(tmp_path / "archive" / _DATE / "init" / "data" / "timestep_0.npz")
