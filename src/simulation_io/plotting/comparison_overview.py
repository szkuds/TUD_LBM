"""One figure with a ``Ca`` against ``X_CM/R_0`` panel per sweep, for the paper.

The panels hold the series of :mod:`src.simulation_io.plotting.run_comparison`'s
``02_Ca_vs_x_avg.png``, with the same colours and markers. Each legend sits in the
room below the plateau over the chemical step instead of in a corner. Reads each
run's existing ``simulation_data.csv`` and writes nothing into a run directory.
"""

from __future__ import annotations
import string
from pathlib import Path
from typing import TYPE_CHECKING
from typing import NamedTuple
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib import rc_context
from matplotlib.colors import TABLEAU_COLORS
from src.config.run_config import CONFIG_FILENAME
from src.config.run_config import SIMULATION_CSV_FILENAME
from src.simulation_io.analysis.droplet_metrics import initial_contact_angle
from src.simulation_io.analysis.model_comparison._runs import load_relocated_config
from src.simulation_io.analysis.model_comparison._runs import reroot
from src.simulation_io.analysis.physical_parameters import compute_dimensionless_numbers
from src.simulation_io.analysis.physical_parameters.physical_parameters import _resolve_length_for_dimensionless_numbers
from src.simulation_io.analysis.run_labels import NAME_KEY
from src.simulation_io.analysis.run_labels import POST_WINDOW_KEY
from src.simulation_io.plotting.figure_config import LABEL_CA
from src.simulation_io.plotting.figure_config import LABEL_X_AVG_NORM
from src.simulation_io.plotting.figure_config import PRINT_STYLE
from src.simulation_io.plotting.figure_config import cm_to_in
from src.simulation_io.plotting.run_comparison import _COMPARISON_MARKERS
from src.simulation_io.plotting.run_comparison import _label_and_sort
from src.simulation_io.plotting.stage_figure import save_print_figure

if TYPE_CHECKING:
    from collections.abc import Sequence
    import matplotlib.axes
    import matplotlib.figure
    import numpy as np
    from src.config import SimulationConfig

_NCOLS = 2
#: Height of one row of panels; two panels fill the text width of PRINT_STYLE.
_ROW_HEIGHT_CM = 5.6
#: A run is on its plateau while its ``Ca`` is above this fraction of its peak: above
#: the pre-step speed (0.55 of the peak at the highest ``Oh``), below the plateau's own sag.
_PLATEAU_FRACTION = 0.75
#: Legend font sizes tried, largest first, until every legend fits its room.
_LEGEND_FONTSIZES = (PRINT_STYLE.legend_fontsize, 6.0, 5.5, 5.0, 4.5)
#: Share of the room a legend may fill in each direction.
_ROOM_FILL = 0.94


class OverviewPanel(NamedTuple):
    """One panel: the runs of a sweep and the keys its legend shows."""

    run_dirs: Sequence[Path]
    label_keys: Sequence[str]


class LegendRoom(NamedTuple):
    """The empty rectangle below the plateaus, in data coordinates."""

    left: float
    right: float
    top: float


def _post_window(config: SimulationConfig) -> tuple[float, float]:
    """The advancing and receding contact angle of the post-step region."""
    if not config.chemical_step:
        msg = f"{config.simulation_name}: the label {POST_WINDOW_KEY!r} needs a [chemical_step]"
        raise ValueError(msg)
    step = config.chemical_step
    return float(step["ca_advancing_post_step"]), float(step["ca_receding_post_step"])


#: The position column of the paper figures: ``X_CM/R_0`` with ``R_0 = sqrt(Omega_D)``.
X_COLUMN = "avg_x_travel_area_norm"


def with_area_position(frame: pd.DataFrame, config: SimulationConfig) -> pd.DataFrame:
    """*frame* with :data:`X_COLUMN`, derived in memory when the CSV predates it.

    The same quantity as the column: ``travel * avg_x_location / sqrt(Omega_D)``, with the
    run's own inclusion area. Nothing is written back to the run directory.
    """
    if X_COLUMN in frame.columns:
        return frame
    length = _resolve_length_for_dimensionless_numbers(config)[0]
    travel = frame["travel_direction"] if "travel_direction" in frame.columns else 1.0
    return frame.assign(**{X_COLUMN: travel * frame["avg_x_location"] / length})


def _load_entry(run_dir: Path, label_keys: Sequence[str], data_root: Path | None) -> dict:
    """The series and label terms of one run."""
    run_dir = reroot(run_dir, data_root)
    for filename in (CONFIG_FILENAME, SIMULATION_CSV_FILENAME):
        if not (run_dir / filename).is_file():
            msg = f"{run_dir / filename} does not exist; if the runs have moved, name their new root with --data-root"
            raise FileNotFoundError(msg)
    config = load_relocated_config(run_dir, data_root)
    name, sort_key = config.simulation_name or run_dir.name, (0.0, 0.0)
    if POST_WINDOW_KEY in label_keys:
        sort_key = _post_window(config)
        advancing, receding = sort_key
        name = rf"$\theta_{{A,post}} = {advancing:.0f}^\circ; \theta_{{R,post}} = {receding:.0f}^\circ$"
    return {
        "name": name,
        "numbers": compute_dimensionless_numbers(config),
        "theta_init": initial_contact_angle(config),
        "sort_key": sort_key,
        "data": with_area_position(pd.read_csv(run_dir / SIMULATION_CSV_FILENAME), config),
    }


def load_sweep(run_dirs: Sequence[Path], label_keys: Sequence[str], data_root: Path | None = None) -> list[dict]:
    """The runs' CSVs, labelled by *label_keys* and ordered by them; reads each run only.

    Each entry holds ``data`` (the ``simulation_data.csv`` frame) and ``label``.
    *data_root* re-roots the listed paths and each config's ``init_dir``.
    """
    return _load_panel(OverviewPanel(run_dirs, label_keys), data_root)


def _load_panel(panel: OverviewPanel, data_root: Path | None) -> list[dict]:
    entries = [_load_entry(Path(run_dir), panel.label_keys, data_root) for run_dir in panel.run_dirs]
    # The window is not a number, so its label is carried as the run's name.
    keys = [NAME_KEY if key == POST_WINDOW_KEY else key for key in panel.label_keys]
    return _label_and_sort(entries, keys)


def legend_room(frames: Sequence[pd.DataFrame]) -> LegendRoom | None:
    """The room every run leaves below its plateau over the step.

    Only a run whose centre passes the step (``X > 0``) has such a plateau. The
    room is where all of them are on it, up to the lowest one. ``None`` when no
    run crosses, or when their plateaus do not overlap.
    """
    spans = []
    for frame in frames:
        x, ca = frame[X_COLUMN], frame["Ca"]
        if x.max() <= 0.0:
            continue
        plateau = ca >= _PLATEAU_FRACTION * ca.max()
        spans.append((x[plateau].min(), x[plateau].max(), ca[plateau].min()))
    if not spans:
        return None
    lefts, rights, tops = zip(*spans, strict=True)
    room = LegendRoom(float(max(lefts)), float(min(rights)), float(min(tops)))
    return room if room.left < room.right else None


def _add_legend(ax: matplotlib.axes.Axes, room: LegendRoom | None, fontsize: float) -> bool:
    """Put the legend in *room* and return whether it fits; ``loc="best"`` without a room."""
    if room is None:
        ax.legend(fontsize=fontsize, loc="best")
        return True
    bottom = ax.get_ylim()[0]
    legend = ax.legend(
        fontsize=fontsize,
        loc="center",
        bbox_to_anchor=(0.5 * (room.left + room.right), 0.5 * (bottom + room.top)),
        bbox_transform=ax.transData,
        handletextpad=0.1,
        borderaxespad=0.0,
    )
    box = legend.get_window_extent()
    (x0, y0), (x1, y1) = ax.transData.transform([(room.left, bottom), (room.right, room.top)])
    return bool(box.width <= _ROOM_FILL * (x1 - x0) and box.height <= _ROOM_FILL * (y1 - y0))


def _draw_panel(ax: matplotlib.axes.Axes, entries: Sequence[dict], letter: str) -> None:
    colors = list(TABLEAU_COLORS.values())
    for i, entry in enumerate(entries):
        ax.scatter(
            entry["data"][X_COLUMN],
            entry["data"]["Ca"],
            color=str(colors[i % len(colors)]),
            marker=_COMPARISON_MARKERS[i % len(_COMPARISON_MARKERS)],
            s=PRINT_STYLE.sweep_marker_size,
            linewidths=PRINT_STYLE.sweep_marker_width,
            label=entry["label"],
        )
    ax.tick_params(axis="both", labelsize=PRINT_STYLE.tick_label_fontsize)
    ax.set_title(f"({letter})", loc="left", fontsize=PRINT_STYLE.axis_label_fontsize)


def plot_comparison_overview(
    panels: Sequence[OverviewPanel], out_path: str | Path, *, data_root: Path | None = None
) -> Path:
    """Draw one ``Ca`` against ``X_CM/R_0`` panel per sweep, two to a row.

    A paper figure: drawn at the text width with ``PRINT_STYLE``, and written as a PDF
    beside *out_path* too.

    Args:
        panels: The sweeps, in reading order.
        out_path: The figure file; its folder is created when missing.
        data_root: Where the runs now live
            (:func:`~src.simulation_io.analysis.model_comparison._runs.reroot`).

    Returns:
        *out_path*.
    """
    loaded = [_load_panel(panel, data_root) for panel in panels]
    nrows = -(-len(loaded) // _NCOLS)
    size = (PRINT_STYLE.text_width_in, cm_to_in(_ROW_HEIGHT_CM) * nrows)
    with rc_context(PRINT_STYLE.rc):
        fig, axes = plt.subplots(nrows, _NCOLS, figsize=size, sharey=True, squeeze=False, layout="constrained")
        return _draw_overview(fig, axes, loaded, Path(out_path))


def _draw_overview(fig: matplotlib.figure.Figure, axes: np.ndarray, loaded: list[list[dict]], out_path: Path) -> Path:
    used, unused = axes.flat[: len(loaded)], axes.flat[len(loaded) :]
    for ax in unused:
        ax.set_visible(False)
    for ax, entries, letter in zip(used, loaded, string.ascii_lowercase, strict=False):
        _draw_panel(ax, entries, letter)
    fig.supxlabel(LABEL_X_AVG_NORM, fontsize=PRINT_STYLE.axis_label_fontsize)
    fig.supylabel(LABEL_CA, fontsize=PRINT_STYLE.axis_label_fontsize)

    # The room is measured on the final layout, which a legend must not move again.
    fig.canvas.draw()
    fig.set_layout_engine("none")
    rooms = [legend_room([entry["data"] for entry in entries]) for entries in loaded]
    for fontsize in _LEGEND_FONTSIZES:
        # Every panel gets its legend at this size, so the list is built before it is tested.
        fits = [_add_legend(ax, room, fontsize) for ax, room in zip(used, rooms, strict=True)]
        if all(fits):
            break

    save_print_figure(fig, out_path.with_suffix(""))
    plt.close(fig)
    return out_path
