"""Setup figure, flat style: the inclined, chemically stepped domain as a minimal schematic.

The same content as :mod:`setup_figure` (which stays as it is), redrawn for a
paper figure in a flat style: no shading, legend, title or frame, every label on
the drawing. The domain, the substrate band and the droplet are one group,
rotated by the schematic slope angle with one ``Affine2D``; text stays upright
and only takes the tilt where it labels an edge.

Each droplet is the ``rho_mean`` contour of one snapshot. By default two are
drawn (:func:`select_setup_timesteps`): the first snapshot at which the contact
angles have reached the pre-step hysteresis window, so the shape shows
``theta_A > theta_R``, and the last one, on the hydrophilic post-step region. A key
under the drawing writes out the boundary conditions and both wetting windows.

The substrate pair is a vermillion and a bluish green (after Okabe and Ito): they
read as red and green, stay apart for protan, deutan and tritan readers, and
differ in lightness, so they also stay apart in greyscale.

Public module: it registers no operator, so the auto-discovery scan of this
package must not pick it up. Matplotlib is imported function-locally.
"""

from __future__ import annotations
import math
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING
import numpy as np
from src.config.boundary import Edge
from src.config.boundary import boundary_edges
from src.config.initialisation import DispersedPhase
from src.config.initialisation import dispersed_phase
from src.config.run_config import ANALYSIS_DIRNAME
from src.config.run_config import PLOTS_DIRNAME
from src.config.run_config import SETUP_FIGURE_V2_FILENAME
from src.config.run_config import SETUP_PREVIEW_V2_FILENAME
from src.config.wetting import ContactLine
from src.config.wetting import TangentialSide
from src.config.wetting import chemical_step_regions
from src.simulation_io.analysis.droplet_metrics import extract_rho_2d
from src.simulation_io.analysis.droplet_metrics import resolve_dispersed_phase
from src.simulation_io.analysis.droplet_metrics import travel_sign
from src.simulation_io.analysis.interface_contour import config_rho_mean
from src.simulation_io.analysis.interface_contour import interface_lines
from src.simulation_io.analysis.wetting_overlay import contact_angles
from src.simulation_io.plotting.setup_figure import BC_ABBREVIATIONS
from src.simulation_io.plotting.setup_figure import page_rotation_deg
from src.simulation_io.plotting.setup_figure import rotate
from src.simulation_io.plotting.setup_figure import select_setup_timesteps
from src.simulation_io.plotting.setup_figure import snapshot_files

if TYPE_CHECKING:
    from collections.abc import Sequence
    import matplotlib.axes
    import matplotlib.transforms
    from numpy.typing import ArrayLike
    from src.config import SimulationConfig
    from src.config.wetting import ChemicalStepRegions
    from src.simulation_io.analysis.wetting_overlay import ContactAngles


@dataclass(frozen=True)
class FlatStyle:
    """Colours, line widths and sizes of the flat setup figure (points and inches)."""

    width_in: float = 5.6
    fontsize: float = 10.0
    #: The ``W_1``/``W_2`` region labels, a step above the other text.
    region_fontsize: float = 11.0
    text: str = "#5E4B2B"
    outline: str = "#A08A5F"
    outline_width: float = 1.0
    gas: str = "#FFFFFF"
    #: One flat, fully opaque blue: a gradient read as see-through.
    droplet: str = "#5F8FE6"
    hydrophobic: str = "#C1440E"
    hydrophilic: str = "#3FB59A"
    #: Stripes of opposite direction either side of the step: a cue that needs no colour.
    hatch_pre: str = "////"
    hatch_post: str = "\\\\\\\\"
    hatch_colour: str = "#FFFFFF"
    hatch_width: float = 1.0
    annotation_width: float = 0.8
    #: Contact-angle arcs and tangents: bold, drawn above the droplet.
    angle_width: float = 1.6
    #: White halo behind the contact-angle labels, in points.
    halo_width: float = 2.5
    #: The force and motion arrows: heavier than the annotation lines.
    vector_width: float = 1.5
    vector_head: float = 0.7
    #: Substrate band thickness, as a fraction of the domain height.
    band_fraction: float = 0.07
    preview_dpi: int = 300


FLAT_STYLE = FlatStyle()

#: Schematic slope angle on the page (the run's own 60 degrees is unreadable).
DEFAULT_DRAW_ANGLE_DEG = 22.0
#: Label gap from the line it labels, in cells.
_GAP = 2.0
_ARC_POINTS = 32
#: Bold contact-angle labels.
THETA_A_LABEL = r"$\boldsymbol{\theta}_{\boldsymbol{A}}$"
THETA_R_LABEL = r"$\boldsymbol{\theta}_{\boldsymbol{R}}$"
#: Draw order: the contact-angle markers sit in front of everything else.
_ANGLE_ZORDER = 7
#: Gap of a horizontal edge label from its tilted edge, in cells.
_EDGE_LABEL_GAP = 4.0


@dataclass(frozen=True)
class _Scene:
    """Everything one drawing needs, in the domain frame (cells)."""

    nx: int
    ny: int
    rotation_deg: float
    band: float
    step: ChemicalStepRegions
    pre_is_hydrophobic: bool

    def page(self, points: ArrayLike) -> np.ndarray:
        """Domain-frame points in page coordinates."""
        return rotate(np.atleast_2d(np.asarray(points, dtype=float)), self.rotation_deg)

    @property
    def surface(self) -> float:
        """The solid surface of the bottom edge, half a cell below row 0."""
        return -0.5


# --- Scene -------------------------------------------------------------------


def _scene(config: SimulationConfig, draw_angle_deg: float) -> _Scene:
    step = chemical_step_regions(config)
    chem = config.chemical_step
    if step is None or chem is None or step.edge != Edge.BOTTOM:
        msg = "plot_setup_v2 draws a chemical step on the bottom edge; this run has none"
        raise ValueError(msg)
    nx, ny = int(config.grid_shape[0]), int(config.grid_shape[1])
    # Dispersed-frame windows: a high angle repels a droplet's liquid but a bubble's vapour.
    pre_repels = float(chem["ca_advancing_pre_step"]) > float(chem["ca_advancing_post_step"])
    return _Scene(
        nx=nx,
        ny=ny,
        rotation_deg=page_rotation_deg(config, draw_angle_deg),
        band=FLAT_STYLE.band_fraction * ny,
        step=step,
        pre_is_hydrophobic=pre_repels == (dispersed_phase(config) != DispersedPhase.VAPOUR),
    )


def _regions(scene: _Scene) -> list[tuple[float, float, int, str]]:
    """``(start, stop, index, colour)`` per substrate region, ascending in ``x``."""
    pre_low = scene.step.pre_side == TangentialSide.LOW
    low, high = ("pre", "post") if pre_low else ("post", "pre")
    edges = (-0.5, scene.step.step_x, scene.nx - 0.5)
    regions = []
    for (start, stop), region in zip(((edges[0], edges[1]), (edges[1], edges[2])), (low, high), strict=True):
        hydrophobic = (region == "pre") == scene.pre_is_hydrophobic
        colour = FLAT_STYLE.hydrophobic if hydrophobic else FLAT_STYLE.hydrophilic
        regions.append((start, stop, 1 if region == "pre" else 2, colour))
    return regions


def _droplet_outline(rho_2d: np.ndarray, rho_mean: float, surface: float) -> np.ndarray | None:
    """The longest ``rho_mean`` contour, closed along the solid surface."""
    lines = interface_lines(rho_2d, rho_mean)
    if not lines:
        return None
    line = max(lines, key=len)
    if line[0, 0] > line[-1, 0]:
        line = line[::-1]
    return np.vstack(([line[0, 0], surface], line, [line[-1, 0], surface]))


def _front_side(config: SimulationConfig, rho_2d: np.ndarray, rho_mean: float) -> ContactLine:
    phase = resolve_dispersed_phase(config, rho_2d, rho_mean)
    return ContactLine.RIGHT if travel_sign(config, phase) > 0.0 else ContactLine.LEFT


# --- Drawing -----------------------------------------------------------------


def _text(
    ax: matplotlib.axes.Axes,
    xy: np.ndarray,
    label: str,
    *,
    rotation: float = 0.0,
    ha: str = "center",
    va: str = "center",
    gid: str | None = None,
    fontsize: float | None = None,
    zorder: float = 3.0,
    halo: bool = False,
) -> None:
    text = ax.text(
        float(xy[0]),
        float(xy[1]),
        label,
        rotation=rotation,
        rotation_mode="anchor",
        ha=ha,
        va=va,
        fontsize=fontsize if fontsize is not None else FLAT_STYLE.fontsize,
        color=FLAT_STYLE.text,
        gid=gid,
        zorder=zorder,
    )
    if halo:
        from matplotlib import patheffects

        text.set_path_effects([patheffects.withStroke(linewidth=FLAT_STYLE.halo_width, foreground=FLAT_STYLE.gas)])


def _vector_arrowprops() -> dict[str, object]:
    """The ``F_g`` and motion arrows: thick, with a large filled head."""
    head = FLAT_STYLE.vector_head
    return {
        "arrowstyle": f"-|>,head_length={head * 1.6},head_width={head}",
        # The dark gold-brown of the text: the outline tone fades over the droplet in greyscale.
        "color": FLAT_STYLE.text,
        "linewidth": FLAT_STYLE.vector_width,
        "shrinkA": 0.0,
        "shrinkB": 0.0,
    }


def _draw_domain(ax: matplotlib.axes.Axes, scene: _Scene, group: matplotlib.transforms.Transform) -> None:
    from matplotlib.patches import Rectangle

    ax.add_patch(
        Rectangle(
            (-0.5, scene.surface),
            scene.nx,
            scene.ny,
            facecolor=FLAT_STYLE.gas,
            edgecolor=FLAT_STYLE.outline,
            linewidth=FLAT_STYLE.outline_width,
            transform=group,
            zorder=1,
            gid="domain",
        )
    )


def _draw_substrate(ax: matplotlib.axes.Axes, scene: _Scene, group: matplotlib.transforms.Transform) -> None:
    """One band per region under the domain, the dashed step tick and the region labels."""
    from matplotlib.patches import Rectangle

    below = scene.surface - scene.band
    for start, stop, index, colour in _regions(scene):
        ax.add_patch(
            Rectangle(
                (start, below),
                stop - start,
                scene.band,
                facecolor=colour,
                # The hatch takes the edge colour; a zero width keeps the edge itself undrawn.
                edgecolor=FLAT_STYLE.hatch_colour,
                hatch=FLAT_STYLE.hatch_pre if index == 1 else FLAT_STYLE.hatch_post,
                linewidth=0,
                transform=group,
                zorder=2,
                gid=f"W{index}",
            )
        )
        centre = scene.page([0.5 * (start + stop), below - _GAP])[0]
        _text(ax, centre, rf"$W_{index}$", rotation=scene.rotation_deg, va="top", fontsize=FLAT_STYLE.region_fontsize)
    x_step = scene.step.step_x
    ax.plot(
        [x_step, x_step],
        [below - 1.2 * scene.band, scene.surface + 0.8 * scene.band],
        color=FLAT_STYLE.text,
        linewidth=0.6,
        linestyle=(0, (2.5, 1.5)),
        transform=group,
        zorder=3,
        gid="step",
    )


def _draw_droplet(ax: matplotlib.axes.Axes, outline: np.ndarray, group: matplotlib.transforms.Transform) -> None:
    """Opaque flat fill inside the outline, with no stroke round it."""
    from matplotlib.patches import Polygon

    ax.add_patch(
        Polygon(
            outline,
            closed=True,
            facecolor=FLAT_STYLE.droplet,
            edgecolor="none",
            alpha=1.0,
            transform=group,
            zorder=3,
            gid="droplet",
        )
    )


def _draw_contact_angles(
    ax: matplotlib.axes.Axes,
    scene: _Scene,
    angles: ContactAngles,
    front: ContactLine,
    group: matplotlib.transforms.Transform,
) -> None:
    """Tangent stub and arc inside the liquid at both contact lines, the label outside the inclusion.

    The label sits on the bisector of the gas-side angle (between the tangent and the
    wall beyond the contact line), so it never covers the droplet.
    """
    radius = 0.11 * scene.ny
    for side in ContactLine:
        cll = angles.cll_left if side == ContactLine.LEFT else angles.cll_right
        theta = math.radians(angles.theta_left if side == ContactLine.LEFT else angles.theta_right)
        # The wall direction into the inclusion: +x from the left line, -x from the right.
        sign = 1.0 if side == ContactLine.LEFT else -1.0
        origin = np.array([cll, scene.surface])
        sweep = np.linspace(0.0, theta, _ARC_POINTS)
        arc = origin + radius * np.column_stack((sign * np.cos(sweep), np.sin(sweep)))
        tangent = origin + np.outer([0.0, 1.9 * radius], [sign * math.cos(theta), math.sin(theta)])
        for points in (arc, tangent):
            ax.plot(
                points[:, 0],
                points[:, 1],
                color=FLAT_STYLE.text,
                linewidth=FLAT_STYLE.angle_width,
                solid_capstyle="round",
                transform=group,
                zorder=_ANGLE_ZORDER,
                gid="contact_angle",
            )
        outside = 0.5 * (theta + math.pi)
        anchor = origin + 1.9 * radius * np.array([sign * math.cos(outside), math.sin(outside)])
        label = THETA_A_LABEL if side == front else THETA_R_LABEL
        _text(ax, scene.page(anchor)[0], label, zorder=_ANGLE_ZORDER + 1, halo=True)


def _draw_edge_labels(ax: matplotlib.axes.Axes, config: SimulationConfig, scene: _Scene) -> None:
    """Horizontal ``PBC`` beside each side, ``FS`` above the top, ``NS, W`` off the substrate's end.

    Each label sits on the outward normal of its edge, rotated with the domain, and is
    aligned on the side that faces the edge, so the upright text box never crosses it.
    """
    names = {entry.edge: entry.name for entry in boundary_edges(config)}

    def abbreviation(edge: Edge) -> str:
        # The wetting edge reads "NS, W" in the paper's caption, not the key's "NS+W".
        return BC_ABBREVIATIONS.get(names[edge], (names[edge], ""))[0].replace("+", ", ")

    nx, top, middle = scene.nx, scene.surface + scene.ny, scene.surface + 0.5 * scene.ny
    below = scene.surface - scene.band
    # (edge, a point on the edge, outward normal), in the domain frame.
    placements = (
        (Edge.TOP, (0.5 * (nx - 1), top), (0.0, 1.0)),
        (Edge.LEFT, (-0.5, middle), (-1.0, 0.0)),
        (Edge.RIGHT, (nx - 0.5, middle), (1.0, 0.0)),
        # Off the substrate's uphill end, clear of the region labels under the band.
        (Edge.BOTTOM, (-0.5, below), (-math.sqrt(0.5), -math.sqrt(0.5))),
    )
    for edge, point, normal in placements:
        outward = scene.page(normal)[0]
        anchor = scene.page(point)[0] + _EDGE_LABEL_GAP * outward
        if abs(outward[0]) > abs(outward[1]):
            ha, va = ("left" if outward[0] > 0.0 else "right"), "center"
        else:
            ha, va = "center", ("bottom" if outward[1] > 0.0 else "top")
        _text(ax, anchor, abbreviation(edge), ha=ha, va=va)


def _draw_gravity(ax: matplotlib.axes.Axes, scene: _Scene, outline: np.ndarray) -> np.ndarray:
    """``F_g`` straight down the page through the droplet's centre; returns the arrow tip.

    The arrow runs from near the top of the droplet to below its centre, so its head
    stays clear of the substrate and the contact-angle arcs.
    """
    centre = scene.page(outline.mean(axis=0))[0]
    tail = centre + np.array([0.0, 0.28 * scene.ny])
    head = centre - np.array([0.0, 0.12 * scene.ny])
    ax.annotate("", xy=tuple(head), xytext=tuple(tail), arrowprops=_vector_arrowprops(), zorder=6).set_gid("gravity")
    _text(ax, 0.5 * (tail + head) + np.array([-2.5 * _GAP, 0.0]), r"$F_g$", ha="right", gid="F_g", zorder=6)
    return head


def _draw_motion(ax: matplotlib.axes.Axes, scene: _Scene, droplet: _Droplet) -> np.ndarray:
    """An arrow parallel to the substrate, above the droplet, toward its leading line; returns its points."""
    sign = 1.0 if droplet.front == ContactLine.RIGHT else -1.0
    start = np.array([droplet.outline[:, 0].mean(), scene.surface + 0.8 * scene.ny])
    end = start + np.array([sign * 0.3 * scene.nx, 0.0])
    tail, head = scene.page(np.vstack((start, end)))
    ax.annotate("", xy=tuple(head), xytext=tuple(tail), arrowprops=_vector_arrowprops(), zorder=6).set_gid("motion")
    return np.vstack((tail, head))


def _draw_inclination(ax: matplotlib.axes.Axes, scene: _Scene) -> np.ndarray:
    """Thin horizontal reference from the downhill corner and the ``alpha`` arc; returns its points."""
    below = scene.surface - scene.band
    corners = scene.page([[-0.5, below], [scene.nx - 0.5, below]])
    low, high = (corners[0], corners[1]) if corners[0, 1] <= corners[1, 1] else (corners[1], corners[0])
    uphill = math.atan2(*(high - low)[::-1])
    span = float(np.hypot(*(high - low)))
    horizontal = 0.0 if high[0] > low[0] else math.pi
    reference = np.array([low, low + 0.25 * span * np.array([math.cos(horizontal), 0.0])])
    ax.plot(reference[:, 0], reference[:, 1], color=FLAT_STYLE.outline, linewidth=0.6, gid="horizontal")
    radius = 0.1 * span
    sweep = np.linspace(horizontal, uphill, _ARC_POINTS)
    ax.plot(
        low[0] + radius * np.cos(sweep),
        low[1] + radius * np.sin(sweep),
        color=FLAT_STYLE.text,
        linewidth=FLAT_STYLE.annotation_width,
        gid="alpha",
    )
    middle = 0.5 * (horizontal + uphill)
    _text(ax, low + 0.75 * radius * np.array([math.cos(middle), math.sin(middle)]), r"$\alpha$", gid="alpha_label")
    return reference


def _fit_limits(ax: matplotlib.axes.Axes, scene: _Scene, extra: list[np.ndarray]) -> tuple[float, float]:
    """Axis limits around the rotated group and *extra* page points; returns the page extent."""
    margin = 6.0 * _GAP
    box = [[-0.5, scene.surface - scene.band], [scene.nx - 0.5, scene.surface + scene.ny]]
    corners = scene.page([[x, y] for x in (box[0][0], box[1][0]) for y in (box[0][1], box[1][1])])
    points = np.vstack([corners, *extra])
    (x_lo, y_lo), (x_hi, y_hi) = points.min(axis=0) - margin, points.max(axis=0) + margin
    ax.set_xlim(x_lo, x_hi)
    ax.set_ylim(y_lo, y_hi)
    ax.set_aspect("equal")
    ax.axis("off")
    return x_hi - x_lo, y_hi - y_lo


@dataclass(frozen=True)
class _Droplet:
    """One snapshot's inclusion: outline in the domain frame, contact angles and leading side."""

    outline: np.ndarray
    angles: ContactAngles
    front: ContactLine


def _load_droplet(config: SimulationConfig, path: Path, rho_mean: float, surface: float) -> _Droplet | None:
    """The droplet of the snapshot at *path*, or ``None`` when it has no outline or no contact angles."""
    from src.simulation_io.plotting._analysis_common import load_snapshot

    data = load_snapshot(path)
    rho_2d = extract_rho_2d(data["rho"])
    outline = _droplet_outline(rho_2d, rho_mean, surface)
    angles = contact_angles(data, rho_2d, config)
    if outline is None or angles is None:
        return None
    return _Droplet(outline, angles, _front_side(config, rho_2d, rho_mean))


def key_lines(config: SimulationConfig) -> list[str]:
    """The key under the drawing: each boundary condition written out, then both wetting windows.

    A combined tag such as ``NS+W`` is split into its parts (``NS: no-slip``,
    ``W: wetting``), since the drawing labels that edge ``NS, W``.
    """
    entries: dict[str, str] = {}
    for name in dict.fromkeys(entry.name for entry in boundary_edges(config)):
        abbreviations, text = BC_ABBREVIATIONS.get(name, (name, name))
        for abbreviation, words in zip(abbreviations.split("+"), text.split(" + "), strict=False):
            entries.setdefault(abbreviation, words)
    lines = ["    ".join(f"{abbreviation}: {words}" for abbreviation, words in entries.items())]
    chem = config.chemical_step
    if chem is not None:
        lines.append(
            "    ".join(
                rf"$W_{index}$: $\theta_A = {float(chem[f'ca_advancing_{region}_step']):g}^\circ$, "
                rf"$\theta_R = {float(chem[f'ca_receding_{region}_step']):g}^\circ$"
                for index, region in ((1, "pre"), (2, "post"))
            )
        )
    return lines


def _draw_key(ax: matplotlib.axes.Axes, config: SimulationConfig) -> None:
    ax.text(
        0.5,
        0.0,
        "\n".join(key_lines(config)),
        transform=ax.transAxes,
        ha="center",
        va="top",
        linespacing=1.7,
        fontsize=FLAT_STYLE.fontsize,
        color=FLAT_STYLE.text,
        gid="key",
    )


def _chosen_timesteps(run_dir: Path, config: SimulationConfig, timesteps: Sequence[int] | None) -> tuple[int, ...]:
    """The requested snapshots, else the default pair; raises for a requested one that is missing."""
    if timesteps is None:
        return select_setup_timesteps(config, run_dir).timesteps
    files = snapshot_files(run_dir)
    if missing := [step for step in timesteps if step not in files]:
        msg = f"No snapshot for timestep(s) {missing}"
        raise ValueError(msg)
    return tuple(timesteps)


def plot_setup_v2(
    config: SimulationConfig,
    run_dir: str | Path,
    *,
    timesteps: Sequence[int] | None = None,
    draw_angle_deg: float = DEFAULT_DRAW_ANGLE_DEG,
    out_dir: str | Path | None = None,
) -> tuple[Path, Path] | None:
    """Write the flat setup schematic of the run in *run_dir* as a PDF and a PNG preview.

    Args:
        config: The run's configuration; needs a chemical step on the bottom edge.
        run_dir: Run directory holding ``data/timestep_*.npz``.
        timesteps: Snapshots whose ``rho_mean`` contours are drawn. Defaults to
            the pair of :func:`select_setup_timesteps`: the hysteresis snapshot on
            the hydrophobic region and the last one, on the hydrophilic region.
        draw_angle_deg: Schematic slope angle on the page.
        out_dir: Destination folder. Defaults to ``plots/analysis/`` in *run_dir*.

    Returns:
        ``(pdf, png)``, or ``None`` when the run has no snapshot, no ``rho_mean``,
        or a snapshot without an outline or measurable contact angles.

    Raises:
        ValueError: If the run has no chemical step on the bottom edge, or a
            requested timestep has no snapshot.
    """
    run_dir = Path(run_dir)
    scene = _scene(config, draw_angle_deg)
    rho_mean = config_rho_mean(config)
    chosen = _chosen_timesteps(run_dir, config, timesteps)
    if not chosen or rho_mean is None:
        return None
    files = snapshot_files(run_dir)
    loaded = [_load_droplet(config, files[step], rho_mean, scene.surface) for step in chosen]
    droplets = [droplet for droplet in loaded if droplet is not None]
    if len(droplets) < len(loaded):
        return None

    import matplotlib as mpl

    mpl.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.transforms import Affine2D

    rc = {
        "font.family": "serif",
        "font.serif": ["cmr10"],
        "mathtext.fontset": "cm",
        "axes.unicode_minus": False,
        "axes.formatter.use_mathtext": True,
        "hatch.linewidth": FLAT_STYLE.hatch_width,
    }
    with mpl.rc_context(rc):
        fig, ax = plt.subplots(figsize=(FLAT_STYLE.width_in, FLAT_STYLE.width_in))
        fig.subplots_adjust(0, 0, 1, 1)
        group = Affine2D().rotate_deg(scene.rotation_deg) + ax.transData
        _draw_domain(ax, scene, group)
        _draw_substrate(ax, scene, group)
        for droplet in droplets:
            _draw_droplet(ax, droplet.outline, group)
            _draw_contact_angles(ax, scene, droplet.angles, droplet.front, group)
        _draw_edge_labels(ax, config, scene)
        extra = []
        if any(name.startswith("gravity") for name in config.forces):
            extra.append(_draw_gravity(ax, scene, droplets[0].outline)[None, :])
        extra.append(_draw_motion(ax, scene, droplets[0]))
        if abs(scene.rotation_deg) > 0.0:
            extra.append(_draw_inclination(ax, scene))
        width, height = _fit_limits(ax, scene, extra)
        fig.set_size_inches(FLAT_STYLE.width_in, FLAT_STYLE.width_in * height / width)
        _draw_key(ax, config)

        dest = Path(out_dir) if out_dir is not None else run_dir / PLOTS_DIRNAME / ANALYSIS_DIRNAME
        dest.mkdir(parents=True, exist_ok=True)
        paths = (dest / SETUP_FIGURE_V2_FILENAME, dest / SETUP_PREVIEW_V2_FILENAME)
        for path in paths:
            fig.savefig(path, dpi=FLAT_STYLE.preview_dpi, bbox_inches="tight", pad_inches=0.03)
        plt.close(fig)
    return paths
