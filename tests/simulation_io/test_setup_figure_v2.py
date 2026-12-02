"""The flat setup schematic (``plot_setup_v2``): outputs, content and labels."""

from __future__ import annotations
from typing import TYPE_CHECKING
import matplotlib as mpl
import numpy as np
import pytest
from src.config.run_config import ANALYSIS_DIRNAME
from src.config.run_config import DATA_DIRNAME
from src.config.run_config import PLOTS_DIRNAME
from src.config.run_config import SETUP_FIGURE_FILENAME
from src.config.run_config import SETUP_FIGURE_V2_FILENAME
from src.config.run_config import SETUP_PREVIEW_V2_FILENAME
from src.config.wetting import chemical_step_regions
from src.simulation_io.plotting.setup_figure_v2 import FLAT_STYLE
from src.simulation_io.plotting.setup_figure_v2 import plot_setup_v2
from tests.support.config import merge_overrides
from tests.support.run_dirs import build_run_dir
from tests.support.run_dirs import wetting

if TYPE_CHECKING:
    from pathlib import Path
    from src.config import SimulationConfig

mpl.use("Agg")


def step_config(**overrides: object) -> SimulationConfig:
    """A chemical-step run on an incline: 120/100 before the step, 70/50 after."""
    params: dict[str, object] = {
        "wetting": {"phi_left": 1.0, "phi_right": 1.0, "d_rho_left": 0.0, "d_rho_right": 0.0},
        "chemical_step": {
            "chemical_step_location": 0.75,
            "ca_advancing_pre_step": 120.0,
            "ca_receding_pre_step": 100.0,
            "ca_advancing_post_step": 70.0,
            "ca_receding_post_step": 50.0,
        },
        "boundary_conditions": {"bottom": "wetting", "top": "symmetry"},
        "plot_fields": ["density"],
        "initialisation": {"radii": [0.25], "centres": [[0.5, 0.5]], "dispersed": "liquid"},
    }
    merge_overrides(params, overrides)
    return wetting(**params)


def _attach_to_wall(run_dir: Path) -> None:
    """Extend each synthetic blob down to row 0, so the wall rows cross ``rho_mean`` twice."""
    for path in (run_dir / DATA_DIRNAME).glob("*.npz"):
        with np.load(path) as raw:
            payload = {key: np.array(raw[key]) for key in raw.files}
        rho = payload["rho"]
        rho[:, 0] = rho[:, 1]
        np.savez(path, **payload)  # ty: ignore[invalid-argument-type]


def _render(config: SimulationConfig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Write the figure and hand back the live matplotlib figure it was built on."""
    import matplotlib.pyplot as plt

    captured = []
    monkeypatch.setattr(plt, "close", captured.append)
    run_dir = build_run_dir(tmp_path, config=config)
    _attach_to_wall(run_dir)
    paths = plot_setup_v2(config, run_dir)
    return run_dir, paths, captured[0]


def _texts(fig) -> dict[str, list]:
    found: dict[str, list] = {}
    for text in fig.axes[0].texts:
        found.setdefault(text.get_text(), []).append(text)
    return found


def test_writes_pdf_and_png_beside_the_old_figure_without_writing_it(tmp_path, monkeypatch):
    run_dir, paths, _ = _render(step_config(), tmp_path, monkeypatch)

    folder = run_dir / PLOTS_DIRNAME / ANALYSIS_DIRNAME
    assert paths == (folder / SETUP_FIGURE_V2_FILENAME, folder / SETUP_PREVIEW_V2_FILENAME)
    assert all(path.stat().st_size > 0 for path in paths)
    assert not (folder / SETUP_FIGURE_FILENAME).exists()


def test_figure_is_the_paper_width(tmp_path, monkeypatch):
    _, _, fig = _render(step_config(), tmp_path, monkeypatch)

    assert fig.get_size_inches()[0] == pytest.approx(FLAT_STYLE.width_in)


def test_every_caption_label_is_on_the_drawing(tmp_path, monkeypatch):
    _, _, fig = _render(step_config(), tmp_path, monkeypatch)

    texts = _texts(fig)
    for label in (r"$F_g$", r"$\alpha$", r"$\theta_A$", r"$\theta_R$", "$W_1$", "$W_2$", "FS", "NS, W"):
        assert len(texts[label]) == 1, label
    assert len(texts["PBC"]) == len(("left", "right"))
    assert not fig.legends
    assert not fig.axes[0].get_title()


def test_symbols_stay_upright_and_edge_labels_follow_the_tilt(tmp_path, monkeypatch):
    _, _, fig = _render(step_config(), tmp_path, monkeypatch)

    texts = _texts(fig)
    for label in (r"$F_g$", r"$\alpha$", r"$\theta_A$", r"$\theta_R$"):
        assert texts[label][0].get_rotation() == pytest.approx(0.0)
    tilt = texts["FS"][0].get_rotation()
    assert tilt > 0.0
    assert texts["NS, W"][0].get_rotation() == pytest.approx(tilt)
    assert {round(text.get_rotation(), 6) for text in texts["PBC"]} == {round((tilt + 90.0) % 360.0, 6)}


def test_one_purple_interface_and_two_regions_split_at_the_step(tmp_path, monkeypatch):
    config = step_config()
    _, _, fig = _render(config, tmp_path, monkeypatch)

    ax = fig.axes[0]
    (interface,) = [line for line in ax.lines if line.get_gid() == "interface"]
    assert interface.get_color() == FLAT_STYLE.interface
    assert interface.get_linewidth() == pytest.approx(FLAT_STYLE.interface_width)
    patches = {patch.get_gid(): patch for patch in ax.patches if patch.get_gid() in {"W1", "W2"}}
    wall = chemical_step_regions(config)
    assert wall is not None
    assert patches["W1"].get_x() + patches["W1"].get_width() == pytest.approx(wall.step_x)
    assert patches["W2"].get_x() == pytest.approx(wall.step_x)
    assert mpl.colors.to_hex(patches["W1"].get_facecolor()) == FLAT_STYLE.hydrophobic.lower()
    assert mpl.colors.to_hex(patches["W2"].get_facecolor()) == FLAT_STYLE.hydrophilic.lower()


def test_gravity_free_run_has_no_arrow_and_no_incline(tmp_path, monkeypatch):
    _, paths, fig = _render(step_config(forces={}), tmp_path, monkeypatch)

    assert paths is not None
    gids = {text.get_gid() for text in fig.axes[0].texts}
    assert not gids & {"F_g", "alpha_label"}


def test_run_without_a_chemical_step_is_refused(tmp_path):
    config = wetting()

    with pytest.raises(ValueError, match="chemical step"):
        plot_setup_v2(config, tmp_path)


def test_run_without_snapshots_writes_nothing(tmp_path):
    assert plot_setup_v2(step_config(), tmp_path) is None
