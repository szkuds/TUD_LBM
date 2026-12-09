"""Figure ``fig:model_vs_sim``: the simulations against the reduced force balance.

Public library module (registers nothing). Row 1 is the reference run against
``X_CM/R0``: (a) ``Ca``, (b) ``H``, (c) ``l/R0`` with its exponential fits. Row 2 is
every plotted moving run: (d) ``beta_f`` at the steady states against ``l/R0``,
(e) ``Lambda_sim`` against ``Lambda``, (f) ``Delta r/R0`` (or ``R0``) against
``Pi = Lambda/Lambda_shape``. Sweep identity is the marker shape; in (e) and (f) a
filled marker is a run with an overshoot.

The style is the manuscript's (revtex/mathptmx) and is set only inside
:func:`matplotlib.rc_context`, so importing or calling this leaves the global style alone.
"""

from __future__ import annotations
import math
from typing import TYPE_CHECKING
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import FixedLocator
from matplotlib.ticker import FuncFormatter
from matplotlib.ticker import NullFormatter
from src.config.analysis_options import RegimeAxis
from src.simulation_io.analysis.model_comparison._analysis import STAGES
from src.simulation_io.analysis.model_comparison._force_balance import stepwise_h

if TYPE_CHECKING:
    from pathlib import Path
    from matplotlib.axes import Axes
    from matplotlib.axis import Axis
    from matplotlib.figure import Figure
    from src.simulation_io.analysis.model_comparison._analysis import ModelComparison
    from src.simulation_io.analysis.model_comparison._analysis import RunAnalysis
    from src.simulation_io.analysis.model_comparison._length_fit import ExpFit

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
C_SIM = "#5c5c5c"
C_STEP = "#f47230"  # below 3:1 contrast: always dashed and in the legend
C_MEAS = "#257de0"
C_FIT = "#6a4ce2"
C_REF = "#222222"
C_NOTE = "#c62828"
C_WIN = "#f0f0f0"
C_GUIDE = "#9a9a9a"
C_TEXT = "#444444"
C_SOFT = "#555555"
C_DARK = "#333333"
LABEL_X = r"$X_\mathrm{CM}/R_0$"
DASH = (0, (4, 2))
KIND_MARKER = {"Bo": "o", "Oh": "s", "R0": "^"}
KIND_LABEL = {"Bo": r"$Bo_\parallel$ sweep", "Oh": r"$Oh$ sweep", "R0": r"$R_0$ sweep"}
LOG_TICKS = (0.02, 0.03, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0, 2.0, 3.0, 5.0)
X_BEFORE, X_AFTER = 1.9, 2.5
MAIN_STEM = "model_vs_simulation"
NOTES_STEM = "model_vs_simulation_notes"
NOTES = (
    (
        1,
        (
            r"Fit an exponential to the length curves, "
            r"$l=l_\infty-(l_\infty-l_\mathrm{LJ})\,e^{-(X-X_\mathrm{LJ})/\Lambda_\mathrm{shape}}$ (panel c)."
        ),
    ),
    (
        2,
        (
            r"The contact length $l$ needs to be in the paper: definition, $l(X)$ curves, and "
            r"$l_\mathrm{LJ}$, $l_\infty$ per run (panel c)."
        ),
    ),
    (
        3,
        (
            r"Add a section that shows the length-scale proof ($\Lambda$ against $\Lambda_\mathrm{shape}$); "
            r"this figure complements that section (panels c, e, f)."
        ),
    ),
    (
        4,
        (
            r"Expand the regime map to also show the overshoot: add the change in radius as an axis "
            r"(here $\Delta r=\Delta l/2$; or $R_0$?), and"
            "\n"
            r"compare the distance predicted by the theory with what is observed in the simulation (panels e, f)."
        ),
    ),
)
_FIT_TITLE = r"$l/R_0$ with exponential fits; dotted: $X_\mathrm{LJ}$, $X_\mathrm{LJ}+\Lambda_\mathrm{shape}$"
_PLAIN = FuncFormatter(lambda v, _: f"{v:g}")


# --- helpers ------------------------------------------------------------------------
def _v(a: RunAnalysis, key: str) -> float:
    return float(a.scalars.get(key, math.nan))


def _note_tag(ax: Axes, x: float, y: float, n: int) -> None:
    ax.text(
        x,
        y,
        str(n),
        transform=ax.transAxes,
        ha="center",
        va="center",
        color="white",
        fontsize=6.8,
        fontweight="bold",
        zorder=20,
        bbox={"boxstyle": "circle,pad=0.18", "fc": C_NOTE, "ec": "none"},
    )


def _panel_label(ax: Axes, label: str) -> None:
    ax.set_title(label, loc="left", pad=3, fontsize=8.5)


def _step_guides(ax: Axes, x_lj: float, x_tj: float) -> None:
    ax.axvspan(x_lj, x_tj, color=C_WIN, zorder=0, lw=0)
    for xv in (x_lj, x_tj):
        ax.axvline(xv, color=C_GUIDE, lw=0.6, ls=":", zorder=1)


def _log_axis(axis: Axis, lo: float, hi: float) -> None:
    ticks = [t for t in LOG_TICKS if lo <= t <= hi]
    axis.set_major_locator(FixedLocator(ticks))
    axis.set_major_formatter(_PLAIN)
    axis.set_minor_formatter(NullFormatter())


def _sim_dots(ax: Axes, x: np.ndarray, y: np.ndarray) -> None:
    ax.scatter(x, y, s=2.4**2, c=C_SIM, edgecolors="none", zorder=3)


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
    edge = C_GUIDE if a.scalars.get("no_plateau") else C_SIM
    ax.scatter(
        [x],
        [y],
        marker=KIND_MARKER.get(a.kind, "D"),
        s=16,
        linewidths=0.7,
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
    ax.plot(step.X, step.Ca, color=C_STEP, ls=DASH, lw=1.4, zorder=4)
    ax.plot(meas.X, meas.Ca, color=C_MEAS, lw=1.3, zorder=5)
    lo, hi = _x_limits(ref)
    top = 1.18 * float(np.nanmax(np.concatenate([f["Ca"].to_numpy(), step.Ca, meas.Ca])))
    ax.set_xlim(lo, hi)
    ax.set_ylim(0.0, top)
    ax.set_xlabel(LABEL_X)
    ax.set_ylabel(r"$Ca$")
    positions = {
        "A": _pre_label_x(ref),
        "B": x_lj + 0.1,
        "C": _window_centre(ref, "C"),
        "D": x_tj + 0.15,
        "E": _window_centre(ref, "E"),
    }
    for letter, xs in positions.items():
        if math.isfinite(xs) and lo < xs < hi:
            ax.text(xs, 0.975 * top, letter, ha="center", va="top", fontsize=7.3, color=C_TEXT)
    window = (x_lj < meas.X) & (x_tj > meas.X) & np.isfinite(meas.Ca)
    if window.any():
        ipk = int(np.argmax(np.where(window, meas.Ca, -np.inf)))
        ax.annotate(
            "overshoot",
            xy=(float(meas.X[ipk]) + 0.03, float(meas.Ca[ipk])),
            xytext=(0.5 * (x_lj + x_tj), 0.35 * top),
            ha="center",
            fontsize=7,
            color=C_TEXT,
            arrowprops={"arrowstyle": "-|>", "lw": 0.6, "color": C_TEXT, "mutation_scale": 6, "shrinkB": 1},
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
    ax.plot(grid, stepwise_h(grid, h, x_lj, x_tj), color=C_STEP, ls=DASH, lw=1.4, zorder=4)
    ymin, ymax = min(h) - 0.24, max(h) + 0.30
    ax.set_xlim(lo, hi)
    ax.set_ylim(ymin, ymax)
    ax.set_xlabel(LABEL_X)
    ax.set_ylabel(r"$H=\cos\theta_\mathrm{t}-\cos\theta_\mathrm{l}$")
    ax.text(_pre_label_x(ref), h.pre - 0.07, r"$H^\mathrm{pre}$", ha="center", va="top", fontsize=7.5)
    ax.text(0.5 * (x_lj + x_tj), h.step - 0.16, r"$H^\mathrm{step}$", ha="center", fontsize=7.5)
    ax.text(_post_label_x(ref), h.post - 0.07, r"$H^\mathrm{post}$", ha="center", va="top", fontsize=7.5)
    label_y = ymax - 0.09 * (ymax - ymin)
    ax.text(x_lj - 0.05, label_y, r"$X_\mathrm{LJ}$", ha="right", va="center", fontsize=7, color="#777777")
    ax.text(x_tj + 0.06, label_y, r"$X_\mathrm{TJ}$", ha="left", va="center", fontsize=7, color="#777777")
    _panel_label(ax, "(b)")


def _panel_length(ax: Axes, ref: RunAnalysis, *, notes: bool) -> None:
    f = ref.record.frames
    x_lj, x_tj = _v(ref, "X_LJ"), _v(ref, "X_TJ")
    lo, hi = _x_limits(ref)
    _step_guides(ax, x_lj, x_tj)
    length = f["l"].to_numpy()
    _sim_dots(ax, f["X"].to_numpy(), length)
    l_pre = _v(ref, "l_pre")
    ax.plot([lo, hi], [l_pre, l_pre], color=C_STEP, ls=DASH, lw=1.4, zorder=4)
    span = float(np.nanmax(length) - np.nanmin(length))
    for fit, end in ((ref.crossing_fit, x_tj), (ref.post_fit, hi)):
        if fit is None:
            continue
        xf = np.linspace(fit.x0, end, 200)
        ax.plot(
            xf, fit.y_inf - (fit.y_inf - fit.y0) * np.exp(-(xf - fit.x0) / fit.length), color=C_FIT, lw=1.4, zorder=5
        )
    fit = ref.crossing_fit
    if fit is not None:
        y63 = fit.y0 + 0.632 * (fit.y_inf - fit.y0)
        lift = 0.10 * span
        ax.annotate(
            "",
            xy=(x_lj, y63 + lift),
            xytext=(x_lj + fit.length, y63 + lift),
            arrowprops={
                "arrowstyle": "<->",
                "lw": 0.7,
                "color": C_DARK,
                "mutation_scale": 6,
                "shrinkA": 0,
                "shrinkB": 0,
            },
        )
        ax.plot([x_lj + fit.length] * 2, [y63, y63 + lift], color=C_DARK, lw=0.5)
        ax.text(x_lj + 0.5 * fit.length, y63 + 1.4 * lift, r"$\Lambda_\mathrm{shape}$", ha="center", fontsize=7.5)
    ax.text(_pre_label_x(ref), l_pre - 0.09 * span, r"$l_\mathrm{LJ}$", ha="center", va="top", fontsize=7.5)
    if ref.post_fit is not None:
        ax.text(
            _post_label_x(ref),
            ref.post_fit.y_inf - 0.2 * span,
            r"$l_\infty^\mathrm{post}$",
            ha="center",
            va="top",
            fontsize=7.5,
        )
    ax.set_xlim(lo, hi)
    ax.set_ylim(float(np.nanmin(length)) - 0.25 * span, float(np.nanmax(length)) + 0.2 * span)
    ax.set_xlabel(LABEL_X)
    ax.set_ylabel(r"$l/R_0$")
    _panel_label(ax, "(c)")
    if notes:
        _note_tag(ax, 0.07, 0.90, 2)
        _note_tag(ax, 0.44, 0.56, 1)


def _panel_friction(ax: Axes, result: ModelComparison, plotted: list[RunAnalysis]) -> None:
    by_stage: dict[str, list[tuple[float, float]]] = {k: [] for k in STAGES}
    for a in plotted:
        for k in STAGES:
            lk, bk = _v(a, f"l_{k}"), _v(a, f"beta_{k}")
            if math.isfinite(lk) and math.isfinite(bk):
                _scatter_run(ax, lk, bk, a, filled=False)
                by_stage[k].append((lk, bk))
    points = np.array([p for pts in by_stage.values() for p in pts])
    xlo, xhi = 0.92 * points[:, 0].min(), 1.06 * points[:, 0].max()
    ylo, yhi = 0.0, 1.12 * max(points[:, 1].max(), result.lambda_star * xhi)
    lx = np.linspace(0.0, xhi * 1.1, 10)
    ax.plot(lx, result.lambda_star * lx, color=C_REF, lw=0.8, zorder=2)
    for k, pts in by_stage.items():
        if pts:
            arr = np.array(pts)
            ax.text(
                float(np.median(arr[:, 0])),
                float(arr[:, 1].min()) - 0.07 * yhi,
                k,
                ha="center",
                va="top",
                fontsize=7.3,
                color=C_TEXT,
            )
    x_arrow = xlo + 0.35 * (xhi - xlo)
    ax.text(xlo + 0.04 * (xhi - xlo), 0.9 * yhi, r"$\beta_f=\lambda^*\,l/R_0$", ha="left", fontsize=7.5)
    ax.annotate(
        "",
        xy=(x_arrow, result.lambda_star * x_arrow + 0.01 * yhi),
        xytext=(xlo + 0.2 * (xhi - xlo), 0.87 * yhi),
        arrowprops={"arrowstyle": "-|>", "lw": 0.6, "color": C_TEXT, "mutation_scale": 6},
    )
    ax.set_xlim(xlo, xhi)
    ax.set_ylim(ylo, yhi)
    ax.set_xlabel(r"$l/R_0$ at steady state")
    ax.set_ylabel(r"$\beta_f^k=(Bo_\parallel-H^k)/Ca_\infty^k$")
    _panel_label(ax, "(d)")


def _panel_lambda(ax: Axes, plotted: list[RunAnalysis], *, notes: bool) -> None:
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
        fontsize=6.5,
        color=C_SOFT,
        rotation=45,
        transform=ax.transAxes,
        ha="center",
        va="center",
        rotation_mode="anchor",
    )
    _panel_label(ax, "(e)")
    if notes:
        _note_tag(ax, 0.90, 0.10, 4)
        _note_tag(ax, 0.78, 0.10, 3)


def _panel_regime(
    ax: Axes, result: ModelComparison, plotted: list[RunAnalysis], axis: RegimeAxis, *, notes: bool
) -> None:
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
        ax.text(result.pi_c * 1.05, 0.75 * ytop, r"$\Pi_c$", fontsize=7.5)
        ax.text(result.pi_c / 1.08, 0.93 * ytop, "overshoot", ha="right", fontsize=7, color=C_SOFT)
        ax.text(result.pi_c * 1.08, 0.93 * ytop, "none", ha="left", fontsize=7, color=C_SOFT)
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
        fontsize=7,
    )
    _panel_label(ax, "(f)")
    if notes:
        _note_tag(ax, 0.07, 0.90, 4)
        _note_tag(ax, 0.19, 0.90, 3)


def _legend_handles(kinds: list[str]) -> list[Line2D]:
    handles = [
        Line2D([], [], ls="none", marker="o", ms=3.2, mfc=C_SIM, mec="none", label="simulation"),
        Line2D([], [], color=C_STEP, ls=DASH, lw=1.5, label="stepwise model"),
        Line2D([], [], color=C_MEAS, lw=1.5, label="measured-angle model"),
        Line2D([], [], color=C_FIT, lw=1.5, label="exponential fit"),
    ]
    handles += [
        Line2D([], [], ls="none", marker=KIND_MARKER[k], ms=4, mfc="none", mec=C_SIM, label=KIND_LABEL[k])
        for k in ("Bo", "Oh", "R0")
        if k in kinds
    ]
    return handles


def _notes_box(fig: Figure) -> None:
    ax = fig.add_axes((0.078, 0.012, 0.907, 0.165))
    ax.axis("off")
    ax.add_patch(
        FancyBboxPatch(
            (0, 0),
            1,
            1,
            boxstyle="round,pad=0,rounding_size=0.03",
            transform=ax.transAxes,
            fc="#fdecea",
            ec=C_NOTE,
            lw=0.6,
        )
    )
    ax.text(0.012, 0.88, "Notes", transform=ax.transAxes, fontsize=8, color=C_NOTE, fontweight="bold", va="center")
    for (n, text), y in zip(NOTES, (0.69, 0.52, 0.35, 0.14), strict=True):
        _note_tag(ax, 0.024, y + (0.04 if "\n" in text else 0.0), n)
        ax.text(0.042, y, text, transform=ax.transAxes, fontsize=7.2, color="#5a1a1a", va="center", linespacing=1.25)


def build_figure(result: ModelComparison, *, notes: bool) -> Figure:
    """The six-panel figure; *notes* adds the numbered draft notes."""
    plotted = [a for a in result.analyses if a.plotted]
    if notes:
        fig = plt.figure(figsize=(7.0, 5.9))
        grid = fig.add_gridspec(2, 3, left=0.078, right=0.985, bottom=0.255, top=0.875, hspace=0.50, wspace=0.40)
        legend_y = 0.932
    else:
        fig = plt.figure(figsize=(7.0, 4.9))
        grid = fig.add_gridspec(2, 3, left=0.078, right=0.985, bottom=0.10, top=0.85, hspace=0.50, wspace=0.40)
        legend_y = 0.93
    a_ca, a_h, a_l, a_beta, a_lam, a_reg = (fig.add_subplot(grid[r, c]) for r in range(2) for c in range(3))
    fig.legend(
        handles=_legend_handles(sorted({a.kind for a in plotted})),
        loc="center",
        bbox_to_anchor=(0.53, legend_y),
        ncol=7,
        frameon=False,
        handlelength=1.9,
        columnspacing=1.1,
        handletextpad=0.45,
    )
    ref = result.reference
    _panel_ca(a_ca, ref)
    _panel_h(a_h, ref)
    _panel_length(a_l, ref, notes=notes)
    _panel_friction(a_beta, result, plotted)
    _panel_lambda(a_lam, plotted, notes=notes)
    _panel_regime(a_reg, result, plotted, result.options.regime_y, notes=notes)
    if notes:
        _notes_box(fig)
    return fig


def figure_paths(out_dir: Path, *, draft_notes: bool) -> list[Path]:
    """Every file :func:`render_model_vs_simulation` writes."""
    stems = (MAIN_STEM, NOTES_STEM) if draft_notes else (MAIN_STEM,)
    return [out_dir / f"{stem}.{ext}" for stem in stems for ext in ("pdf", "png")]


def render_model_vs_simulation(result: ModelComparison, out_dir: Path, *, draft_notes: bool) -> list[Path]:
    """Write the clean figure and, with *draft_notes*, the one with the notes layer."""
    written = []
    with mpl.rc_context(STYLE):
        for notes, stem in ((False, MAIN_STEM), (True, NOTES_STEM)):
            if notes and not draft_notes:
                continue
            fig = build_figure(result, notes=notes)
            for ext in ("pdf", "png"):
                path = out_dir / f"{stem}.{ext}"
                fig.savefig(path)
                written.append(path)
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
    names += ["diag_meas_l_vs_fixed.png", "regime_extension_dr.pdf", "regime_extension_R0.pdf"]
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
    _panel_regime(ax, result, [a for a in result.analyses if a.plotted], axis, notes=False)
    fig.tight_layout()
    path = out_dir / f"regime_extension_{axis.value}.pdf"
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
    ax.set_title(r"Measured-angle model: measured $l$ (solid) against fixed $l=l_\mathrm{pre}$ (dashed)")
    ax.set_xlabel(LABEL_X)
    ax.set_ylabel(r"$Ca$")
    ax.legend(fontsize=6, frameon=False)
    fig.tight_layout()
    path = out_dir / "diag_meas_l_vs_fixed.png"
    fig.savefig(path)
    plt.close(fig)
    return path
