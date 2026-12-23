"""The paper's stage figure: contact-line Ca and angle, stages A, B, ... and their snapshots.

One run's contact-line capillary number and contact angle against ``X_CM/R_0``, with a
dashed line and a bold letter at each chosen snapshot, and a row of density over velocity
snapshots at those stages along the bottom. With a sweep, the droplet ``Ca`` of its runs
sits beside the first panel and the panels are lettered (a), (b), (c).

The figure is drawn at the text width with :data:`PRINT_STYLE`, so it is included at that
width and every size is its printed size. Each legend goes where it covers no data
(:func:`place_legend`). Public on purpose: it registers nothing.
"""

from __future__ import annotations
import string
from typing import TYPE_CHECKING
from typing import NamedTuple
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import rc_context
from matplotlib.colors import TABLEAU_COLORS
from matplotlib.ticker import MaxNLocator
from src.simulation_io.analysis.droplet_metrics import parse_timestep
from src.simulation_io.plotting._analysis_common import load_snapshot
from src.simulation_io.plotting._ca_theta_plot import DualAxisStyle
from src.simulation_io.plotting._ca_theta_plot import _compute_ca_theta_arrays
from src.simulation_io.plotting._ca_theta_plot import _draw_dual_axis_on_ax
from src.simulation_io.plotting._density import DensityPlotOperator
from src.simulation_io.plotting._velocity import VelocityPlotOperator
from src.simulation_io.plotting.figure_config import LABEL_CA
from src.simulation_io.plotting.figure_config import LABEL_X_AVG_NORM
from src.simulation_io.plotting.figure_config import PRINT_STYLE
from src.simulation_io.plotting.figure_config import cm_to_in
from src.simulation_io.plotting.run_comparison import _COMPARISON_MARKERS

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path
    import matplotlib.axes
    import matplotlib.figure
    import pandas as pd
    from src.config import SimulationConfig

#: At most one letter per stage.
MAX_STAGES = len(string.ascii_uppercase)

# Layout, in centimetres: from the top, the stage letters, the plot, its x label, the
# panel letter (c) of the snapshots, the snapshot row, the bottom edge.
_TOP_CM = 0.5
_PLOT_CM = 4.4
_PLOT_WITH_SWEEP_CM = 4.45
_XLABEL_CM = 1.05
_PANEL_LABEL_CM = 0.45
_BOTTOM_CM = 0.1
# Fractions of the figure width: left edge of the plots, right edge of a lone plot
# (its angle axis needs room), the sweep panel's left edge, and the right edge.
_LEFT = 0.075
_LONE_RIGHT = 0.925
_FIRST_OF_TWO_RIGHT = 0.46
_SWEEP_LEFT = 0.615
_RIGHT = 0.995
# The snapshot row: room for each stage letter, and the margin at both ends.
_LETTER_ROOM = 0.026
_ROW_MARGIN = 0.004

# Legend placement: candidate centres on a grid in axes fractions, and the space kept
# clear round a data point, in points (about a marker's radius).
_LEGEND_GRID = np.linspace(0.08, 0.92, 22)
_LEGEND_CLEARANCE_PT = 2.0


class SweepPanel(NamedTuple):
    """The runs beside the first panel: one droplet-Ca series and legend label each."""

    frames: Sequence[pd.DataFrame]
    labels: Sequence[str]


def place_legend(
    ax: matplotlib.axes.Axes,
    data_axes: Sequence[matplotlib.axes.Axes],
    *,
    prefer: tuple[float, float] = (0.5, 0.5),
    **legend_kwargs: object,
) -> bool:
    """Put the legend of *ax* where it covers no data point of *data_axes*.

    Every centre of a grid over the axes is tried; of those where the legend lies inside
    the axes and covers no point, the one nearest *prefer* (axes fractions) wins. Without
    such a centre the legend goes where it covers the fewest points.

    Returns:
        Whether the legend covers no data point.
    """
    points = [ax_.transData.transform(c.get_offsets()) for ax_ in data_axes for c in ax_.collections]
    xy = np.concatenate(points) if points else np.empty((0, 2))
    clearance = _LEGEND_CLEARANCE_PT * ax.figure.dpi / 72.0
    frame = ax.get_window_extent()
    legend = ax.legend(loc="center", bbox_to_anchor=(0.5, 0.5), bbox_transform=ax.transAxes, **legend_kwargs)

    best: tuple[int, float, tuple[float, float]] | None = None
    for fx in _LEGEND_GRID:
        for fy in _LEGEND_GRID:
            legend.set_bbox_to_anchor((fx, fy), transform=ax.transAxes)
            box = legend.get_window_extent()
            if box.x0 < frame.x0 or box.x1 > frame.x1 or box.y0 < frame.y0 or box.y1 > frame.y1:
                continue
            inside = (
                (xy[:, 0] > box.x0 - clearance)
                & (xy[:, 0] < box.x1 + clearance)
                & (xy[:, 1] > box.y0 - clearance)
                & (xy[:, 1] < box.y1 + clearance)
            )
            score = (int(np.count_nonzero(inside)), float(np.hypot(fx - prefer[0], fy - prefer[1])), (fx, fy))
            if best is None or score[:2] < best[:2]:
                best = score
    if best is None:  # the legend is larger than the axes
        legend.set_bbox_to_anchor(prefer, transform=ax.transAxes)
        return False
    legend.set_bbox_to_anchor(best[2], transform=ax.transAxes)
    return best[0] == 0


def _contact_line_style() -> DualAxisStyle:
    return DualAxisStyle(
        legend_fontsize=PRINT_STYLE.legend_fontsize,
        axis_label_fontsize=PRINT_STYLE.axis_label_fontsize,
        tick_label_fontsize=PRINT_STYLE.tick_label_fontsize,
        ca_marker_size=PRINT_STYLE.contact_line_marker_size,
        ca_marker_width=PRINT_STYLE.contact_line_marker_width,
        theta_marker_size=PRINT_STYLE.contact_line_marker_size,
        theta_marker_width=PRINT_STYLE.contact_line_marker_width,
    )


def _contact_line_panel(ax: matplotlib.axes.Axes, data: dict[str, np.ndarray], stages: Sequence[int]) -> None:
    """Contact-line Ca and angle against X, a dashed line and a letter at each stage."""
    keys = ("x_pos", "ca_trailing", "ca_leading", "theta_trailing", "theta_leading")
    twin = _draw_dual_axis_on_ax(
        ax, *(data[key] for key in keys), x_label=LABEL_X_AVG_NORM, style=_contact_line_style()
    )
    ax.yaxis.set_major_locator(MaxNLocator(5))
    ax.yaxis.labelpad = twin.yaxis.labelpad = 2
    for letter, stage in zip(string.ascii_uppercase, stages, strict=False):
        x = data["x_pos"][int(np.argmin(np.abs(data["timesteps"] - stage)))]
        ax.axvline(x, color="grey", linestyle="--", linewidth=PRINT_STYLE.stage_line_width)
        ax.text(
            x,
            1.02,
            letter,
            transform=ax.get_xaxis_transform(),
            ha="center",
            fontweight="bold",
            fontsize=PRINT_STYLE.stage_letter_fontsize,
        )
    handles, labels = ax.get_legend_handles_labels()
    twin_handles, twin_labels = twin.get_legend_handles_labels()
    # Top right, as the user asked (2026-12-18); place_legend moves it in only where data would be covered.
    place_legend(
        ax,
        (ax, twin),
        prefer=(1.0, 1.0),
        handles=handles + twin_handles,
        labels=labels + twin_labels,
        fontsize=PRINT_STYLE.legend_fontsize,
        handletextpad=0.1,
        labelspacing=0.3,
    )


def _sweep_panel(ax: matplotlib.axes.Axes, sweep: SweepPanel) -> None:
    """Droplet Ca against X, one series per run, in the order of the comparison plots."""
    # Imported here: comparison_overview imports this module for the print helpers.
    from src.simulation_io.plotting.comparison_overview import X_COLUMN

    colours = list(TABLEAU_COLORS.values())
    for i, (frame, label) in enumerate(zip(sweep.frames, sweep.labels, strict=True)):
        ax.scatter(
            frame[X_COLUMN],
            frame["Ca"],
            marker=_COMPARISON_MARKERS[i % len(_COMPARISON_MARKERS)],
            s=PRINT_STYLE.sweep_marker_size,
            linewidths=PRINT_STYLE.sweep_marker_width,
            color=colours[i % len(colours)],
            label=label,
        )
    ax.set_xlabel(LABEL_X_AVG_NORM, fontsize=PRINT_STYLE.axis_label_fontsize)
    ax.set_ylabel(LABEL_CA, fontsize=PRINT_STYLE.axis_label_fontsize, labelpad=2)
    ax.tick_params(labelsize=PRINT_STYLE.tick_label_fontsize)
    # Below the plateau over the step, where the sweeps leave the most room.
    place_legend(
        ax, (ax,), prefer=(0.5, 0.2), fontsize=PRINT_STYLE.legend_fontsize, handletextpad=0.1, handlelength=1.4
    )


def _snapshot_row(
    fig: matplotlib.figure.Figure,
    config: SimulationConfig,
    snapshots: Sequence[tuple[int, Path]],
    *,
    image_height: float,
    panel_label: str | None,
) -> None:
    """Density over velocity at each stage, lettered, in one row along the bottom."""
    density, velocity = DensityPlotOperator(config), VelocityPlotOperator(config)
    width = (_RIGHT - _ROW_MARGIN) / len(snapshots) - _LETTER_ROOM
    bottom = cm_to_in(_BOTTOM_CM) / fig.get_figheight()
    if panel_label is not None:
        top = bottom + 2 * image_height + cm_to_in(0.1) / fig.get_figheight()
        fig.text(_ROW_MARGIN, top, panel_label, fontsize=PRINT_STYLE.axis_label_fontsize, va="bottom")
    for i, (letter, (step, path)) in enumerate(zip(string.ascii_uppercase, snapshots, strict=False)):
        left = _ROW_MARGIN + i * (width + _LETTER_ROOM) + _LETTER_ROOM
        snapshot = load_snapshot(path)
        for j, operator in enumerate((density, velocity)):
            ax = fig.add_axes((left, bottom + (1 - j) * image_height, width, image_height))
            if operator.is_available(snapshot):
                operator(ax, snapshot, step)
            _strip_panel_chrome(ax)
            if j == 0:
                ax.set_label(letter)
        fig.text(
            left - 0.005,
            bottom + image_height,
            letter,
            ha="right",
            va="center",
            fontweight="bold",
            fontsize=PRINT_STYLE.stage_letter_fontsize,
        )


def _strip_panel_chrome(ax: matplotlib.axes.Axes) -> None:
    """A bare image: no colour bar, labels, ticks or title; a thin frame."""
    for image in ax.images:
        if image.colorbar is not None:
            image.colorbar.remove()
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title("")
    for spine in ax.spines.values():
        spine.set_linewidth(PRINT_STYLE.frame_line_width * 0.8)


def match_stages(files: Sequence[Path], timesteps: Sequence[int]) -> list[tuple[int, Path]]:
    """The snapshot nearest to each requested timestep, without repeats, earliest first."""
    if len(timesteps) > MAX_STAGES:
        msg = f"a stage figure takes at most {MAX_STAGES} timesteps (A-Z)."
        raise ValueError(msg)
    by_step = {step: path for path in files if (step := parse_timestep(path.stem)) is not None}
    if not by_step:
        return []
    steps = np.array(sorted(by_step))
    matched = {int(steps[int(np.argmin(np.abs(steps - requested)))]) for requested in timesteps}
    return [(step, by_step[step]) for step in sorted(matched)]


def stage_figure(
    config: SimulationConfig,
    files: Sequence[Path],
    timesteps: Sequence[int],
    sweep: SweepPanel | None = None,
) -> matplotlib.figure.Figure:
    """Draw the stage figure of one run, with the *sweep* beside it when given.

    Args:
        config: The run's configuration. Its ``init_dir`` must resolve, or ``X`` is
            divided by a nominal length (``--data-root`` re-roots a moved run).
        files: The run's snapshots.
        timesteps: The stages; each takes the nearest snapshot.
        sweep: Runs whose droplet ``Ca`` goes in panel (b).

    Returns:
        The figure, at the text width of :data:`PRINT_STYLE`.
    """
    stages = match_stages(files, timesteps)
    if not stages:
        msg = "no snapshot to draw a stage from"
        raise ValueError(msg)
    data = _compute_ca_theta_arrays(list(files), config)
    if data["timesteps"].size == 0:
        msg = "the run has no contact-line series"
        raise ValueError(msg)

    with rc_context(PRINT_STYLE.rc):
        width = PRINT_STYLE.text_width_in
        nx, ny = config.grid_shape[0], config.grid_shape[1]
        image_in = ((_RIGHT - _ROW_MARGIN) / len(stages) - _LETTER_ROOM) * width * ny / nx
        plot_cm = _PLOT_CM if sweep is None else _PLOT_WITH_SWEEP_CM
        label_cm = 0.0 if sweep is None else _PANEL_LABEL_CM
        height = cm_to_in(_TOP_CM + plot_cm + _XLABEL_CM + label_cm + _BOTTOM_CM) + 2 * image_in
        fig = plt.figure(figsize=(width, height))
        plot_bottom = 1.0 - cm_to_in(_TOP_CM + plot_cm) / height
        plot_height = cm_to_in(plot_cm) / height
        right = _LONE_RIGHT if sweep is None else _FIRST_OF_TWO_RIGHT
        ax_main = fig.add_axes((_LEFT, plot_bottom, right - _LEFT, plot_height))
        _contact_line_panel(ax_main, data, [step for step, _ in stages])
        if sweep is not None:
            ax_sweep = fig.add_axes((_SWEEP_LEFT, plot_bottom, _RIGHT - _SWEEP_LEFT, plot_height))
            _sweep_panel(ax_sweep, sweep)
            for x, letter in ((_ROW_MARGIN, "(a)"), (0.545, "(b)")):
                fig.text(x, 0.995, letter, fontsize=PRINT_STYLE.axis_label_fontsize, va="top")
        _snapshot_row(
            fig,
            config,
            stages,
            image_height=image_in / height,
            panel_label=None if sweep is None else "(c)",
        )
    return fig


def save_print_figure(fig: matplotlib.figure.Figure, path_without_suffix: Path) -> list[Path]:
    """Write *fig* as a vector PDF and a PNG at the print resolution; return both paths."""
    path_without_suffix.parent.mkdir(parents=True, exist_ok=True)
    paths = [path_without_suffix.with_suffix(suffix) for suffix in (".pdf", ".png")]
    for path in paths:
        fig.savefig(path, dpi=PRINT_STYLE.dpi)
    return paths
