"""Setup figure, flat style: the inclined, chemically stepped domain as a minimal schematic.

The same content as :mod:`setup_figure` (which stays as it is), redrawn for a
paper figure in a flat style: no shading, legend, title or frame, every label on
the drawing. The domain, the substrate band and the droplet are one group,
rotated by the schematic slope angle with one ``Affine2D``; text stays upright
and only takes the tilt where it labels an edge.

The droplet is the ``rho_mean`` contour of one snapshot: by default the first one
at which the contact angles have reached the pre-step hysteresis window
(:func:`select_setup_timesteps`), so the drawn shape shows ``theta_A > theta_R``.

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
    fontsize: float = 9.0
    text: str = "#5E4B2B"
    outline: str = "#A08A5F"
    outline_width: float = 1.0
    gas: str = "#FFFFFF"
    droplet_top: str = "#A8C5F2"
    droplet_bottom: str = "#8DB2EE"
    interface: str = "#8E6BA0"
    interface_width: float = 2.5
    hydrophobic: str = "#D9695F"
    hydrophilic: str = "#62A86B"
    annotation_width: float = 0.8
    arrow_head: float = 0.35
    #: Substrate band thickness, as a fraction of the domain height.
    band_fraction: float = 0.07
    preview_dpi: int = 300


FLAT_STYLE = FlatStyle()

#: Schematic slope angle on the page (the run's own 60 degrees is unreadable).
DEFAULT_DRAW_ANGLE_DEG = 22.0
#: Label gap from the line it labels, in cells.
_GAP = 2.0
_ARC_POINTS = 32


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
) -> None:
    ax.text(
        float(xy[0]),
        float(xy[1]),
        label,
        rotation=rotation,
        rotation_mode="anchor",
        ha=ha,
        va=va,
        fontsize=FLAT_STYLE.fontsize,
        color=FLAT_STYLE.text,
        gid=gid,
    )


def _arrowprops() -> dict[str, object]:
    head = FLAT_STYLE.arrow_head
    return {
        "arrowstyle": f"-|>,head_length={head * 1.6},head_width={head}",
        "color": FLAT_STYLE.outline,
        "linewidth": FLAT_STYLE.annotation_width,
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
                linewidth=0,
                transform=group,
                zorder=2,
                gid=f"W{index}",
            )
        )
        centre = scene.page([0.5 * (start + stop), below - _GAP])[0]
        _text(ax, centre, rf"$W_{index}$", rotation=scene.rotation_deg, va="top")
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
    """Gradient fill clipped to the outline, and the interface stroke (without the wetted base)."""
    from matplotlib.colors import to_rgb
    from matplotlib.patches import Polygon

    clip = Polygon(outline, closed=True, facecolor="none", edgecolor="none", transform=group)
    ax.add_patch(clip)
    top, bottom = np.array(to_rgb(FLAT_STYLE.droplet_top)), np.array(to_rgb(FLAT_STYLE.droplet_bottom))
    fraction = np.linspace(0.0, 1.0, 256)[:, None, None]
    gradient = bottom + fraction * (top - bottom)
    (x_lo, y_lo), (x_hi, y_hi) = outline.min(axis=0), outline.max(axis=0)
    image = ax.imshow(
        gradient,
        extent=(x_lo, x_hi, y_lo, y_hi),
        origin="lower",
        interpolation="bilinear",
        aspect="auto",
        transform=group,
        zorder=3,
    )
    image.set_clip_path(clip)
    interface = outline[1:-1]
    ax.plot(
        interface[:, 0],
        interface[:, 1],
        color=FLAT_STYLE.interface,
        linewidth=FLAT_STYLE.interface_width,
        solid_capstyle="butt",
        solid_joinstyle="round",
        transform=group,
        zorder=4,
        gid="interface",
    )


def _draw_contact_angles(
    ax: matplotlib.axes.Axes,
    scene: _Scene,
    angles: ContactAngles,
    front: ContactLine,
    group: matplotlib.transforms.Transform,
) -> None:
    """Tangent stub, arc inside the liquid and ``theta_A``/``theta_R`` label at both contact lines."""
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
                linewidth=FLAT_STYLE.annotation_width,
                transform=group,
                zorder=5,
            )
        middle = 0.5 * theta
        anchor = origin + 2.1 * radius * np.array([sign * math.cos(middle), math.sin(middle)])
        label = r"$\theta_A$" if side == front else r"$\theta_R$"
        _text(ax, scene.page(anchor)[0], label)


def _draw_edge_labels(ax: matplotlib.axes.Axes, config: SimulationConfig, scene: _Scene) -> None:
    """``PBC`` along each side, ``FS`` along the top, ``NS, W`` along the substrate."""
    names = {entry.edge: entry.name for entry in boundary_edges(config)}

    def abbreviation(edge: Edge) -> str:
        # The wetting edge reads "NS, W" in the paper's caption, not the key's "NS+W".
        return BC_ABBREVIATIONS.get(names[edge], (names[edge], ""))[0].replace("+", ", ")

    rot = scene.rotation_deg
    nx, ny, top = scene.nx, scene.ny, scene.surface + scene.ny
    middle = scene.surface + 0.5 * ny
    _text(ax, scene.page([0.5 * (nx - 1), top + _GAP])[0], abbreviation(Edge.TOP), rotation=rot, va="bottom")
    _text(ax, scene.page([-0.5 - _GAP, middle])[0], abbreviation(Edge.LEFT), rotation=rot + 90.0, va="bottom")
    _text(ax, scene.page([nx - 0.5 + _GAP, middle])[0], abbreviation(Edge.RIGHT), rotation=rot + 90.0, va="top")
    below = scene.surface - scene.band - _GAP
    _text(ax, scene.page([-0.5, below])[0], abbreviation(Edge.BOTTOM), rotation=rot, ha="left", va="top")


def _draw_gravity(ax: matplotlib.axes.Axes, scene: _Scene, outline: np.ndarray) -> np.ndarray:
    """``F_g`` straight down the page from the droplet's centre; returns the arrow tip."""
    tail = scene.page(outline.mean(axis=0))[0]
    head = tail - np.array([0.0, 0.3 * scene.ny])
    ax.annotate("", xy=tuple(head), xytext=tuple(tail), arrowprops=_arrowprops(), zorder=6).set_gid("gravity")
    _text(ax, 0.5 * (tail + head) + np.array([-_GAP, 0.0]), r"$F_g$", ha="right", gid="F_g")
    return head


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
    radius = 0.16 * span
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


def plot_setup_v2(
    config: SimulationConfig,
    run_dir: str | Path,
    *,
    timestep: int | None = None,
    draw_angle_deg: float = DEFAULT_DRAW_ANGLE_DEG,
    out_dir: str | Path | None = None,
) -> tuple[Path, Path] | None:
    """Write the flat setup schematic of the run in *run_dir* as a PDF and a PNG preview.

    Args:
        config: The run's configuration; needs a chemical step on the bottom edge.
        run_dir: Run directory holding ``data/timestep_*.npz``.
        timestep: Snapshot whose ``rho_mean`` contour is the droplet. Defaults to
            the hysteresis snapshot of :func:`select_setup_timesteps`.
        draw_angle_deg: Schematic slope angle on the page.
        out_dir: Destination folder. Defaults to ``plots/analysis/`` in *run_dir*.

    Returns:
        ``(pdf, png)``, or ``None`` when the run has no snapshot, no ``rho_mean``,
        or no measurable contact angles.

    Raises:
        ValueError: If the run has no chemical step on the bottom edge, or
            *timestep* has no snapshot.
    """
    run_dir = Path(run_dir)
    scene = _scene(config, draw_angle_deg)
    files = snapshot_files(run_dir)
    rho_mean = config_rho_mean(config)
    chosen = timestep if timestep is not None else next(iter(select_setup_timesteps(config, run_dir).timesteps), None)
    if chosen is None or rho_mean is None:
        return None
    if chosen not in files:
        msg = f"No snapshot for timestep {chosen}"
        raise ValueError(msg)

    import matplotlib as mpl

    mpl.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.transforms import Affine2D
    from src.simulation_io.plotting._analysis_common import load_snapshot

    data = load_snapshot(files[chosen])
    rho_2d = extract_rho_2d(data["rho"])
    outline = _droplet_outline(rho_2d, rho_mean, scene.surface)
    angles = contact_angles(data, rho_2d, config)
    if outline is None or angles is None:
        return None

    rc = {
        "font.family": "serif",
        "font.serif": ["cmr10"],
        "mathtext.fontset": "cm",
        "axes.unicode_minus": False,
        "axes.formatter.use_mathtext": True,
    }
    with mpl.rc_context(rc):
        fig, ax = plt.subplots(figsize=(FLAT_STYLE.width_in, FLAT_STYLE.width_in))
        fig.subplots_adjust(0, 0, 1, 1)
        group = Affine2D().rotate_deg(scene.rotation_deg) + ax.transData
        _draw_domain(ax, scene, group)
        _draw_substrate(ax, scene, group)
        _draw_droplet(ax, outline, group)
        _draw_contact_angles(ax, scene, angles, _front_side(config, rho_2d, rho_mean), group)
        _draw_edge_labels(ax, config, scene)
        extra = []
        if any(name.startswith("gravity") for name in config.forces):
            extra.append(_draw_gravity(ax, scene, outline)[None, :])
        if abs(scene.rotation_deg) > 0.0:
            extra.append(_draw_inclination(ax, scene))
        width, height = _fit_limits(ax, scene, extra)
        fig.set_size_inches(FLAT_STYLE.width_in, FLAT_STYLE.width_in * height / width)

        dest = Path(out_dir) if out_dir is not None else run_dir / PLOTS_DIRNAME / ANALYSIS_DIRNAME
        dest.mkdir(parents=True, exist_ok=True)
        paths = (dest / SETUP_FIGURE_V2_FILENAME, dest / SETUP_PREVIEW_V2_FILENAME)
        for path in paths:
            fig.savefig(path, dpi=FLAT_STYLE.preview_dpi, bbox_inches="tight", pad_inches=0.03)
        plt.close(fig)
    return paths
