"""Figure ``fig:model_vs_sim``: the simulations against the reduced force balance.

Public library module (registers nothing). A paper figure: drawn at the text width with
:data:`PRINT_STYLE` (as ``compare stages`` and ``compare overview``), so every size is its
printed size. Row 1 is the reference run against ``X_CM/R0``: (a) ``Ca`` with both
models (the measured-angle model with the quasi-steady friction ``(Bo - H)/Ca`` of each
frame by default) and the theoretical length ``Lambda`` from ``X_L``, (b) ``H``; row 2 is
(c) ``l/R0`` of the reference run with its exponential fits and ``Lambda_shape`` from
``X_L``, directly below ``Lambda``,
and (d) ``beta_f^k`` of every plotted moving run at the steady states against ``l/R0``,
the sweep identity as the marker shape.

The diagnostics (per-sweep checks, ``Lambda`` parity, the regime extensions) keep the
draft style. Every style is set only inside :func:`matplotlib.rc_context`, so importing
or calling this leaves the global style alone.
"""

from __future__ import annotations
import math
from typing import TYPE_CHECKING
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import TABLEAU_COLORS
from matplotlib.lines import Line2D
from matplotlib.text import Annotation
from matplotlib.ticker import FixedLocator
from matplotlib.ticker import FuncFormatter
from matplotlib.ticker import NullFormatter
from src.config.analysis_options import RegimeAxis
from src.simulation_io.analysis.model_comparison._analysis import STAGES
from src.simulation_io.analysis.model_comparison._force_balance import stepwise_h
from src.simulation_io.plotting.figure_config import LABEL_CA
from src.simulation_io.plotting.figure_config import LABEL_X_AVG_NORM
from src.simulation_io.plotting.figure_config import PRINT_STYLE
from src.simulation_io.plotting.figure_config import cm_to_in
from src.simulation_io.plotting.stage_figure import place_legend
from src.simulation_io.plotting.stage_figure import save_print_figure

if TYPE_CHECKING:
    from pathlib import Path
    from matplotlib.axes import Axes
    from matplotlib.axis import Axis
    from matplotlib.figure import Figure
    from src.simulation_io.analysis.model_comparison._analysis import ModelComparison
    from src.simulation_io.analysis.model_comparison._analysis import RunAnalysis
    from src.simulation_io.analysis.model_comparison._length_fit import ExpFit

#: The draft style of the diagnostics.
STYLE = {
    "font.family": "STIXGeneral",
    "mathtext.fontset": "stix",
    "font.size": 8,
    "axes.labelsize": 8.5,
    "axes.titlesize": 8.5,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.5,
    "axes.linewidth": 0.7,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
    "pdf.fonttype": 42,
    "savefig.dpi": 300,
}
# The Tableau colours of the other paper figures (compare overview, compare stages).
C_SIM = TABLEAU_COLORS["tab:blue"]
C_STEP = TABLEAU_COLORS["tab:orange"]  # always dashed
C_MEAS = TABLEAU_COLORS["tab:green"]
C_FIT = TABLEAU_COLORS["tab:purple"]
C_REF = "#222222"
C_NOTE = "#c62828"
C_WIN = "#f0f0f0"
C_GUIDE = "#9a9a9a"
C_TEXT = "#444444"
C_SOFT = "#555555"
C_DARK = "#333333"
LABEL_X = LABEL_X_AVG_NORM
DASH = (0, (4, 2))
KIND_MARKER = {"Bo": "o", "Oh": "s", "R0": "D"}
KIND_COLOUR = {"Bo": TABLEAU_COLORS["tab:blue"], "Oh": TABLEAU_COLORS["tab:orange"], "R0": TABLEAU_COLORS["tab:green"]}
KIND_LABEL = {"Bo": r"$\mathrm{Bo}_\parallel$ sweep", "Oh": r"$\mathrm{Oh}$ sweep", "R0": r"$R_0$ sweep"}
LOG_TICKS = (0.02, 0.03, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0, 2.0, 3.0, 5.0)
X_BEFORE, X_AFTER = 1.9, 2.5
MAIN_STEM = "model_vs_simulation"
#: Height of the four-panel figure; its width is the text width of PRINT_STYLE.
FIGURE_HEIGHT_CM = 11.0
#: Lines of the models and fits, points.
MODEL_LINE_WIDTH = 1.0
#: Text inside a panel (H^pre, l_LJ, ...): the tick-label size.
ANNOTATION_FONTSIZE = PRINT_STYLE.tick_label_fontsize
#: The print sizes as rcParams, so every label and tick inherits them.
PRINT_RC = {
    **PRINT_STYLE.rc,
    "axes.labelsize": PRINT_STYLE.axis_label_fontsize,
    "axes.titlesize": PRINT_STYLE.axis_label_fontsize,
    "xtick.labelsize": PRINT_STYLE.tick_label_fontsize,
    "ytick.labelsize": PRINT_STYLE.tick_label_fontsize,
    "legend.fontsize": PRINT_STYLE.legend_fontsize,
}
_FIT_TITLE = r"$l/R_0$ with exponential fits; dotted: $X_\mathrm{L}$, $X_\mathrm{L}+\Lambda_\mathrm{shape}$"
_PLAIN = FuncFormatter(lambda v, _: f"{v:g}")


# --- helpers ------------------------------------------------------------------------
def _v(a: RunAnalysis, key: str) -> float:
    return float(a.scalars.get(key, math.nan))


def _panel_label(ax: Axes, label: str) -> None:
    ax.set_title(label, loc="left", pad=3)


def _step_guides(ax: Axes, x_lj: float, x_tj: float) -> None:
    for xv in (x_lj, x_tj):
        ax.axvline(xv, color="grey", lw=PRINT_STYLE.stage_line_width, ls="--", zorder=1)


def _panel_legend(ax: Axes) -> None:
    """A framed legend where it covers no data point and no model line.

    :func:`place_legend` avoids the points of scatter collections, so the lines are
    added for the search as an invisible scatter of their vertices and removed after it.
    """
    vertices = [line.get_xydata() for line in ax.get_lines() if not str(line.get_label()).startswith("_")]
    to_data = ax.transData.inverted()
    for text in ax.texts:
        if text.get_transform() == ax.transData and text.get_text():
            box = text.get_window_extent()
            corners = [
                (box.x0, box.y0),
                (box.x1, box.y0),
                (box.x0, box.y1),
                (box.x1, box.y1),
                ((box.x0 + box.x1) / 2, (box.y0 + box.y1) / 2),
            ]
            vertices.append(to_data.transform(corners))
        if isinstance(text, Annotation):
            vertices.append(np.array([text.xy], dtype=float))
    probe = ax.scatter(*np.concatenate(vertices).T, s=0, alpha=0.0) if vertices else None
    place_legend(
        ax, (ax,), prefer=(0.5, 0.5), fontsize=PRINT_STYLE.legend_fontsize, handletextpad=0.3, handlelength=1.8
    )
    if probe is not None:
        probe.remove()


def _length_arrow(ax: Axes, x0: float, length: float, y: float, label: str, *, tick_from: float) -> None:
    """A ``<->`` arrow over ``[x0, x0 + length]`` at height *y*, an end tick down to *tick_from*, and *label*."""
    ax.annotate(
        "",
        xy=(x0, y),
        xytext=(x0 + length, y),
        arrowprops={
            "arrowstyle": "<->",
            "lw": 0.7,
            "color": C_DARK,
            "mutation_scale": 6,
            "shrinkA": 0,
            "shrinkB": 0,
        },
    )
    ax.plot([x0 + length] * 2, [tick_from, y], color=C_DARK, lw=0.5)
    lo, hi = ax.get_ylim()
    ax.text(x0 + 0.03, y + 0.04 * (hi - lo), label, ha="left", va="bottom", fontsize=ANNOTATION_FONTSIZE)


def _log_axis(axis: Axis, lo: float, hi: float) -> None:
    ticks = [t for t in LOG_TICKS if lo <= t <= hi]
    axis.set_major_locator(FixedLocator(ticks))
    axis.set_major_formatter(_PLAIN)
    axis.set_minor_formatter(NullFormatter())


def _sim_dots(ax: Axes, x: np.ndarray, y: np.ndarray) -> None:
    ax.scatter(x, y, s=PRINT_STYLE.sweep_marker_size, c=C_SIM, edgecolors="none", zorder=3, label="simulation")


def _window_centre(a: RunAnalysis, stage: str) -> float:
    sl = a.windows.get(stage)
    x = a.record.frames["X"].to_numpy()
    return float(np.mean(x[sl])) if sl is not None else math.nan


def _pre_label_x(a: RunAnalysis) -> float:
    """Centre of the visible pre-step stretch."""
    return 0.5 * (_x_limits(a)[0] + _v(a, "X_LJ"))


def _post_label_x(a: RunAnalysis) -> float:
    """Two thirds into the visible post-step stretch, clear of the receding transient."""
    return _v(a, "X_TJ") + 0.65 * (_x_limits(a)[1] - _v(a, "X_TJ"))


def _x_limits(a: RunAnalysis) -> tuple[float, float]:
    x = a.record.frames["X"].to_numpy()
    return max(_v(a, "X_LJ") - X_BEFORE, float(x.min())), min(_v(a, "X_TJ") + X_AFTER, float(x.max()))


def _scatter_run(ax: Axes, x: float, y: float, a: RunAnalysis, *, filled: bool) -> None:
    """One run's marker: its sweep's shape, filled or open, lighter without a plateau."""
    edge = KIND_COLOUR.get(a.kind, C_SIM)
    ax.scatter(
        [x],
        [y],
        marker=KIND_MARKER.get(a.kind, "D"),
        s=4 * PRINT_STYLE.sweep_marker_size,
        linewidths=PRINT_STYLE.contact_line_marker_width,
        edgecolors=edge,
        facecolors=edge if filled else "none",
        zorder=3,
    )


# --- panels ------------------------------------------------------------------------
def _panel_ca(ax: Axes, ref: RunAnalysis) -> None:
    f = ref.record.frames
    x_lj, x_tj = _v(ref, "X_LJ"), _v(ref, "X_TJ")
    _step_guides(ax, x_lj, x_tj)
    _sim_dots(ax, f["X"].to_numpy(), f["Ca"].to_numpy())
    step, meas = ref.curves["step"], ref.curves["meas"]
    ax.plot(step.X, step.Ca, color=C_STEP, ls=DASH, lw=MODEL_LINE_WIDTH, zorder=4, label="stepwise model")
    ax.plot(meas.X, meas.Ca, color=C_MEAS, lw=MODEL_LINE_WIDTH, zorder=5, label="measured-angle model")
    lo, hi = _x_limits(ref)
    top = 1.18 * float(np.nanmax(np.concatenate([f["Ca"].to_numpy(), step.Ca, meas.Ca])))
    ax.set_xlim(lo, hi)
    ax.set_ylim(0.0, top)
    ax.set_xlabel(LABEL_X)
    ax.set_ylabel(LABEL_CA)
    lam = _v(ref, "Lambda")
    if math.isfinite(lam) and lam > 0.0:
        _length_arrow(ax, x_lj, lam, 0.25 * top, r"$\Lambda$", tick_from=0.2 * top)
    positions = {
        "A": _pre_label_x(ref),
        "B": x_lj + 0.1,
        "C": _window_centre(ref, "C"),
        "D": x_tj + 0.15,
        "E": _window_centre(ref, "E"),
    }
    for letter, xs in positions.items():
        if math.isfinite(xs) and lo < xs < hi:
            ax.text(
                xs,
                0.975 * top,
                letter,
                ha="center",
                va="top",
                fontsize=PRINT_STYLE.stage_letter_fontsize,
                fontweight="bold",
            )
    _panel_label(ax, "(a)")


def _panel_h(ax: Axes, ref: RunAnalysis) -> None:
    f = ref.record.frames
    h = ref.h
    x_lj, x_tj = _v(ref, "X_LJ"), _v(ref, "X_TJ")
    lo, hi = _x_limits(ref)
    _step_guides(ax, x_lj, x_tj)
    ax.axhline(0.0, color="#d5d5d5", lw=0.6, zorder=1)
    _sim_dots(ax, f["X"].to_numpy(), f["H"].to_numpy())
    grid = np.linspace(lo, hi, 2000)
    ax.plot(
        grid,
        stepwise_h(grid, h, x_lj, x_tj),
        color=C_STEP,
        ls=DASH,
        lw=MODEL_LINE_WIDTH,
        zorder=4,
        label="stepwise model",
    )
    ymin, ymax = min(h) - 0.24, max(h) + 0.30
    ax.set_xlim(lo, hi)
    ax.set_ylim(ymin, ymax)
    ax.set_xlabel(LABEL_X)
    ax.set_ylabel(r"$H=\cos\theta_\mathrm{t}-\cos\theta_\mathrm{l}$")
    ax.text(_pre_label_x(ref), h.pre - 0.07, r"$H^\mathrm{pre}$", ha="center", va="top", fontsize=ANNOTATION_FONTSIZE)
    ax.text(0.5 * (x_lj + x_tj), h.step - 0.16, r"$H^\mathrm{step}$", ha="center", fontsize=ANNOTATION_FONTSIZE)
    ax.text(
        _post_label_x(ref), h.post + 0.06, r"$H^\mathrm{post}$", ha="center", va="bottom", fontsize=ANNOTATION_FONTSIZE
    )
    label_y = ymax - 0.09 * (ymax - ymin)
    ax.text(
        x_lj - 0.05, label_y, r"$X_\mathrm{L}$", ha="right", va="center", fontsize=ANNOTATION_FONTSIZE, color="#777777"
    )
    ax.text(
        x_tj + 0.06, label_y, r"$X_\mathrm{T}$", ha="left", va="center", fontsize=ANNOTATION_FONTSIZE, color="#777777"
    )
    _panel_label(ax, "(b)")


def _panel_length(ax: Axes, ref: RunAnalysis) -> None:
    f = ref.record.frames
    x_lj, x_tj = _v(ref, "X_LJ"), _v(ref, "X_TJ")
    lo, hi = _x_limits(ref)
    _step_guides(ax, x_lj, x_tj)
    length = f["l"].to_numpy()
    _sim_dots(ax, f["X"].to_numpy(), length)
    l_pre = _v(ref, "l_pre")
    ax.plot([lo, hi], [l_pre, l_pre], color=C_STEP, ls=DASH, lw=MODEL_LINE_WIDTH, zorder=4, label="stepwise model")
    span = float(np.nanmax(length) - np.nanmin(length))
    fits = [(fit, end) for fit, end in ((ref.crossing_fit, x_tj), (ref.post_fit, hi)) if fit is not None]
    for i, (fit, end) in enumerate(fits):
        xf = np.linspace(fit.x0, end, 200)
        ax.plot(
            xf,
            fit.y_inf - (fit.y_inf - fit.y0) * np.exp(-(xf - fit.x0) / fit.length),
            color=C_FIT,
            lw=MODEL_LINE_WIDTH,
            zorder=5,
            label="exponential fit" if i == 0 else None,
        )
    ax.text(
        _pre_label_x(ref), l_pre - 0.09 * span, r"$l_\mathrm{LJ}$", ha="center", va="top", fontsize=ANNOTATION_FONTSIZE
    )
    if ref.post_fit is not None:
        ax.text(
            hi - 0.02 * (hi - lo),
            ref.post_fit.y_inf - 0.6 * span,
            r"$l_\infty^\mathrm{post}$",
            ha="right",
            va="top",
            fontsize=ANNOTATION_FONTSIZE,
        )
    ax.set_xlim(lo, hi)
    ax.set_ylim(float(np.nanmin(length)) - 0.25 * span, float(np.nanmax(length)) + 0.2 * span)
    fit = ref.crossing_fit
    if fit is not None:
        y63 = fit.y0 + 0.632 * (fit.y_inf - fit.y0)
        _length_arrow(ax, x_lj, fit.length, y63 + 0.10 * span, r"$\Lambda_\mathrm{shape}$", tick_from=y63)
    ax.set_xlabel(LABEL_X)
    ax.set_ylabel(r"$l/R_0$")
    _panel_label(ax, "(c)")


def _panel_friction(ax: Axes, plotted: list[RunAnalysis]) -> None:
    by_stage: dict[str, list[tuple[float, float]]] = {k: [] for k in STAGES}
    for a in plotted:
        for k in STAGES:
            lk, bk = _v(a, f"l_{k}"), _v(a, f"beta_{k}")
            if math.isfinite(lk) and math.isfinite(bk):
                _scatter_run(ax, lk, bk, a, filled=True)
                by_stage[k].append((lk, bk))
    points = np.array([p for pts in by_stage.values() for p in pts])
    xlo, xhi = 0.92 * points[:, 0].min(), 1.06 * points[:, 0].max()
    ylo, yhi = 0.0, 1.12 * float(points[:, 1].max())
    for k, pts in by_stage.items():
        if pts:
            arr = np.array(pts)
            ax.text(
                float(np.median(arr[:, 0])),
                float(arr[:, 1].min()) - 0.07 * yhi,
                k,
                ha="center",
                va="top",
                fontsize=PRINT_STYLE.stage_letter_fontsize,
                fontweight="bold",
            )
    ax.set_xlim(xlo, xhi)
    ax.set_ylim(ylo, yhi)
    ax.set_xlabel(r"$l/R_0$ at steady state")
    ax.set_ylabel(r"$\beta_f^k$")
    _panel_label(ax, "(d)")


def _panel_lambda(ax: Axes, plotted: list[RunAnalysis]) -> None:
    pairs = [(a, _v(a, "Lambda"), _v(a, "Lambda_sim")) for a in plotted]
    pairs = [p for p in pairs if p[1] > 0 and p[2] > 0]
    values = np.array([v for _, x, y in pairs for v in (x, y)])
    lo, hi = 0.75 * values.min(), 1.35 * values.max()
    ax.plot([lo, hi], [lo, hi], color=C_REF, lw=0.7, ls=(0, (3, 2)), zorder=1)
    for a, x, y in pairs:
        _scatter_run(ax, x, y, a, filled=bool(a.scalars["overshoot"]))
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    _log_axis(ax.xaxis, lo, hi)
    _log_axis(ax.yaxis, lo, hi)
    ax.set_xlabel(r"$\Lambda$ predicted, Eq. (Lambda)")
    ax.set_ylabel(r"$\Lambda_\mathrm{sim}$ observed")
    ax.text(
        0.30,
        0.36,
        "theory = simulation",
        fontsize=ANNOTATION_FONTSIZE,
        color=C_SOFT,
        rotation=45,
        transform=ax.transAxes,
        ha="center",
        va="center",
        rotation_mode="anchor",
    )


def _panel_regime(ax: Axes, result: ModelComparison, plotted: list[RunAnalysis], axis: RegimeAxis) -> None:
    def y_of(a: RunAnalysis) -> float:
        return _v(a, "dr_over_R0") if axis == RegimeAxis.DR else a.record.r0

    pts = [(a, _v(a, "Pi"), y_of(a)) for a in plotted if _v(a, "Pi") > 0 and math.isfinite(y_of(a))]
    pi = np.array([p[1] for p in pts])
    ys = np.array([p[2] for p in pts])
    lo, hi = 0.8 * pi.min(), 1.25 * pi.max()
    ytop = 1.3 * ys.max()
    if math.isfinite(result.pi_c):
        ax.axvspan(lo, result.pi_c, color="#f3f3f3", zorder=0, lw=0)
        ax.axvline(result.pi_c, color=C_REF, lw=0.7, ls=(0, (3, 2)))
        ax.text(result.pi_c * 1.05, 0.75 * ytop, r"$\Pi_c$", fontsize=ANNOTATION_FONTSIZE)
        ax.text(result.pi_c / 1.08, 0.93 * ytop, "overshoot", ha="right", fontsize=ANNOTATION_FONTSIZE, color=C_SOFT)
        ax.text(result.pi_c * 1.08, 0.93 * ytop, "none", ha="left", fontsize=ANNOTATION_FONTSIZE, color=C_SOFT)
    for a, x, y in pts:
        _scatter_run(ax, x, y, a, filled=bool(a.scalars["overshoot"]))
    ax.set_xscale("log")
    ax.set_xlim(lo, hi)
    ax.set_ylim(0.0, ytop)
    _log_axis(ax.xaxis, lo, hi)
    ax.set_xlabel(r"$\Lambda/\Lambda_\mathrm{shape}$")
    if axis == RegimeAxis.DR:
        ax.set_ylabel(r"$\Delta r/R_0=(l_\infty-l_\mathrm{LJ})/2R_0$")
    else:
        ax.set_ylabel(r"$R_0$ (LU)")
    ax.legend(
        handles=[
            Line2D([], [], ls="none", marker="o", ms=4, mfc=C_SIM, mec=C_SIM, label="overshoot"),
            Line2D([], [], ls="none", marker="o", ms=4, mfc="none", mec=C_SIM, label="no overshoot"),
        ],
        loc="lower left",
        frameon=False,
        handletextpad=0.3,
        borderaxespad=0.3,
        fontsize=ANNOTATION_FONTSIZE,
    )


def _sweep_handles(kinds: list[str]) -> list[Line2D]:
    return [
        Line2D(
            [],
            [],
            ls="none",
            marker=KIND_MARKER[k],
            ms=3.5,
            mfc=KIND_COLOUR[k],
            mec=KIND_COLOUR[k],
            label=KIND_LABEL[k],
        )
        for k in ("Bo", "Oh", "R0")
        if k in kinds
    ]


def build_figure(result: ModelComparison) -> Figure:
    """The four-panel figure at the text width; call it inside ``rc_context(PRINT_RC)``."""
    plotted = [a for a in result.analyses if a.plotted]
    size = (PRINT_STYLE.text_width_in, cm_to_in(FIGURE_HEIGHT_CM))
    fig, axes = plt.subplots(2, 2, figsize=size, layout="constrained")
    (a_ca, a_h), (a_l, a_beta) = axes
    ref = result.reference
    _panel_ca(a_ca, ref)
    _panel_h(a_h, ref)
    _panel_length(a_l, ref)
    _panel_friction(a_beta, plotted)
    # The legends are placed on the final layout, which they must not move again.
    fig.canvas.draw()
    fig.set_layout_engine("none")
    for ax in (a_ca, a_h, a_l):
        _panel_legend(ax)
    place_legend(
        a_beta,
        (a_beta,),
        prefer=(0.0, 1.0),
        handles=_sweep_handles(sorted({a.kind for a in plotted})),
        fontsize=PRINT_STYLE.legend_fontsize,
        handletextpad=0.3,
        handlelength=1.8,
    )
    return fig


def figure_paths(out_dir: Path) -> list[Path]:
    """Every file :func:`render_model_vs_simulation` writes."""
    return [out_dir / f"{MAIN_STEM}.{ext}" for ext in ("pdf", "png")]


def render_model_vs_simulation(result: ModelComparison, out_dir: Path) -> list[Path]:
    """Write the figure as a PDF and a PNG at the print resolution."""
    with mpl.rc_context(PRINT_RC):
        fig = build_figure(result)
        written = save_print_figure(fig, out_dir / MAIN_STEM)
    plt.close(fig)
    return written


# --- diagnostics -------------------------------------------------------------------
def _sweeps(result: ModelComparison) -> dict[str, list[RunAnalysis]]:
    sweeps: dict[str, list[RunAnalysis]] = {}
    for a in result.analyses:
        if a.moving:
            for sweep in a.record.sweeps:
                sweeps.setdefault(sweep, []).append(a)
    return sweeps


def _run_label(a: RunAnalysis) -> str:
    return rf"$Bo_\parallel$={a.record.bo:.2f}, $Oh$={a.record.oh:.2f}, $R_0$={a.record.r0:.1f}"


def _diag_axes() -> tuple[Figure, Axes]:
    fig, ax = plt.subplots(figsize=(7.0, 4.6))
    return fig, ax


def diagnostic_paths(result: ModelComparison, out_dir: Path) -> list[Path]:
    """Every file :func:`render_diagnostics` writes."""
    names = [f"diag_Ca_models_{s}.png" for s in _sweeps(result)]
    names += [f"diag_l_fits_{s}.png" for s in _sweeps(result)]
    names += ["diag_meas_l_vs_fixed.png", "lambda_parity.pdf", "regime_extension_dr.pdf", "regime_extension_R0.pdf"]
    return [out_dir / n for n in names]


def _exp_curve(ax: Axes, fit: ExpFit, end: float, colour: object) -> None:
    xf = np.linspace(fit.x0, end, 100)
    ax.plot(xf, fit.y_inf - (fit.y_inf - fit.y0) * np.exp(-(xf - fit.x0) / fit.length), color=colour, lw=1.0)


def _diag_run(ax_ca: Axes, ax_l: Axes, a: RunAnalysis, colour: object) -> None:
    """One run on the two per-sweep diagnostics."""
    f = a.record.frames
    ax_ca.scatter(f["X"], f["Ca"], s=6, color=colour, alpha=0.7, edgecolors="none", label=_run_label(a))
    ax_ca.plot(a.curves["step"].X, a.curves["step"].Ca, color=colour, ls=DASH, lw=1.0)
    ax_ca.plot(a.curves["meas"].X, a.curves["meas"].Ca, color=colour, lw=1.0)
    ax_l.scatter(f["X"], f["l"], s=6, color=colour, alpha=0.7, edgecolors="none", label=_run_label(a))
    if a.post_fit is not None:
        _exp_curve(ax_l, a.post_fit, float(f["X"].max()), colour)
    if a.crossing_fit is not None:
        _exp_curve(ax_l, a.crossing_fit, _v(a, "X_TJ"), colour)
        for xv in (_v(a, "X_LJ"), _v(a, "X_LJ") + a.crossing_fit.length):
            ax_l.axvline(xv, color=colour, lw=0.5, ls=":")


def _diag_sweep(sweep: str, members: list[RunAnalysis], out_dir: Path) -> list[Path]:
    """``diag_Ca_models_<sweep>.png`` and ``diag_l_fits_<sweep>.png``."""
    cmap = plt.get_cmap("tab10")
    fig, ax = _diag_axes()
    fig2, ax2 = _diag_axes()
    ordered = sorted(members, key=lambda a: (a.record.bo, a.record.oh, a.record.r0))
    for i, a in enumerate(ordered):
        _diag_run(ax, ax2, a, cmap(i % 10))
    ax.set_title(f"{sweep}: simulation (markers), stepwise (dashed), measured-angle (solid)")
    ax2.set_title(f"{sweep}: " + _FIT_TITLE)
    for axis, ylabel in ((ax, r"$Ca$"), (ax2, r"$l/R_0$")):
        axis.set_xlabel(LABEL_X)
        axis.set_ylabel(ylabel)
        axis.legend(fontsize=6, frameon=False)
    written = []
    for figure, name in ((fig, f"diag_Ca_models_{sweep}.png"), (fig2, f"diag_l_fits_{sweep}.png")):
        figure.tight_layout()
        figure.savefig(out_dir / name)
        plt.close(figure)
        written.append(out_dir / name)
    return written


def _regime_extension(result: ModelComparison, axis: RegimeAxis, out_dir: Path) -> Path:
    fig, ax = plt.subplots(figsize=(3.4, 2.8))
    _panel_regime(ax, result, [a for a in result.analyses if a.plotted], axis)
    fig.tight_layout()
    path = out_dir / f"regime_extension_{axis.value}.pdf"
    fig.savefig(path)
    plt.close(fig)
    return path


def _lambda_parity(result: ModelComparison, out_dir: Path) -> Path:
    """``Lambda_sim`` against ``Lambda``, filled where the run overshoots."""
    fig, ax = plt.subplots(figsize=(3.4, 2.8))
    _panel_lambda(ax, [a for a in result.analyses if a.plotted])
    fig.tight_layout()
    path = out_dir / "lambda_parity.pdf"
    fig.savefig(path)
    plt.close(fig)
    return path


def render_diagnostics(result: ModelComparison, out_dir: Path) -> list[Path]:
    """Per-sweep model and fit checks, the fixed-``l`` diagnostic and both regime extensions."""
    written: list[Path] = []
    with mpl.rc_context(STYLE):
        for sweep, members in _sweeps(result).items():
            written += _diag_sweep(sweep, members, out_dir)
        written.append(_diag_fixed_length(result, out_dir))
        written.append(_lambda_parity(result, out_dir))
        written += [_regime_extension(result, axis, out_dir) for axis in RegimeAxis]
    return written


def _diag_fixed_length(result: ModelComparison, out_dir: Path) -> Path:
    cmap = plt.get_cmap("tab10")
    fig, ax = _diag_axes()
    members = sorted((a for a in result.analyses if a.moving and a.kind == "Oh"), key=lambda a: a.record.oh)
    for i, a in enumerate(members):
        colour = cmap(i % 10)
        f = a.record.frames
        ax.scatter(f["X"], f["Ca"], s=6, color=colour, alpha=0.7, edgecolors="none", label=_run_label(a))
        ax.plot(a.curves["meas_T"].X, a.curves["meas_T"].Ca, color=colour, lw=1.0)
        ax.plot(a.curves["meas_fixed"].X, a.curves["meas_fixed"].Ca, color=colour, lw=1.0, ls=DASH)
        ax.plot(a.curves["meas_qs"].X, a.curves["meas_qs"].Ca, color=colour, lw=1.0, ls=":")
    ax.set_title(
        r"Measured-angle model: $\lambda^* l$ measured (solid), $l=l_\mathrm{pre}$ (dashed), $(Bo-H)/Ca$ (dotted)"
    )
    ax.set_xlabel(LABEL_X)
    ax.set_ylabel(r"$Ca$")
    ax.legend(fontsize=6, frameon=False)
    fig.tight_layout()
    path = out_dir / "diag_meas_l_vs_fixed.png"
    fig.savefig(path)
    plt.close(fig)
    return path
