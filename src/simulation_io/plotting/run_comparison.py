"""Cross-run comparison plots over per-run ``simulation_data.csv`` files.

These plots overlay N runs. Per-run history plots are registered ``analysis``
operators; this module is deliberately not one of them.
"""

from __future__ import annotations
from pathlib import Path
from typing import TYPE_CHECKING
from typing import TypedDict
from matplotlib.colors import TABLEAU_COLORS
from src.config.run_config import CONFIG_FILENAME
from src.config.run_config import SIMULATION_CSV_FILENAME
from src.simulation_io.analysis.run_labels import NAME_KEY
from src.simulation_io.analysis.run_labels import THETA_INIT_KEY
from src.simulation_io.analysis.run_labels import build_run_labels
from src.simulation_io.analysis.run_labels import label_sort_key
from src.simulation_io.analysis.run_labels import resolve_label_keys
from src.simulation_io.plotting.figure_config import DEFAULT_STYLE
from src.simulation_io.plotting.figure_config import LABEL_CA
from src.simulation_io.plotting.figure_config import LABEL_L_OMEGA
from src.simulation_io.plotting.figure_config import LABEL_RE
from src.simulation_io.plotting.figure_config import LABEL_T_VISC
from src.simulation_io.plotting.figure_config import LABEL_WE
from src.simulation_io.plotting.figure_config import LABEL_X_AVG_HALF_BASE

if TYPE_CHECKING:
    from collections.abc import Sequence
    import matplotlib.axes
    import pandas as pd
    from src.config import SimulationConfig

_DIR_SPLIT_PARTS = 2


class _PlotConfig(TypedDict, total=False):
    filename: str
    x: str
    y: str
    y_pair: tuple[str, str]
    pair_labels: tuple[str, str]
    xlabel: str
    ylabel: str
    title: str


#: What each speed is measured on. ``{inclusion}`` is the dispersed phase of the
#: plotted runs and ``{centre}`` its centre (see :func:`_title_terms`).
_TITLE_FLUID = "Speed: mean fluid $u_x$ inside the {inclusion} (mask: {inclusion} cells)"
_TITLE_CONTACT_LINE = "Speed: contact-line displacement per step on the wetting wall"
_TITLE_CENTRE = "Speed: displacement per step of the {inclusion} {centre}"

_COMPARISON_PLOT_CONFIGS: list[_PlotConfig] = [
    {
        "filename": "01_Ca_vs_iteration.png",
        "title": _TITLE_FLUID,
        "x": "viscous_capillary_time",
        "y": "Ca",
        "xlabel": LABEL_T_VISC,
        "ylabel": LABEL_CA,
    },
    {
        "filename": "02_Ca_vs_x_avg.png",
        "title": _TITLE_FLUID,
        "x": "avg_x_travel_norm",
        "y": "Ca",
        "xlabel": LABEL_X_AVG_HALF_BASE,
        "ylabel": LABEL_CA,
    },
    {
        "filename": "03_Ca_contact_line_vs_iteration.png",
        "title": _TITLE_CONTACT_LINE,
        "x": "viscous_capillary_time",
        "y_pair": ("Ca_cll_trailing", "Ca_cll_leading"),
        "pair_labels": ("Trailing", "Leading"),
        "xlabel": LABEL_T_VISC,
        "ylabel": LABEL_CA,
    },
    {
        "filename": "04_Ca_contact_line_vs_x_avg.png",
        "title": _TITLE_CONTACT_LINE,
        "x": "avg_x_travel_norm",
        "y_pair": ("Ca_cll_trailing", "Ca_cll_leading"),
        "pair_labels": ("Trailing", "Leading"),
        "xlabel": LABEL_X_AVG_HALF_BASE,
        "ylabel": LABEL_CA,
    },
    {
        "filename": "05_Ca_cm_vs_iteration.png",
        "title": _TITLE_CENTRE,
        "x": "viscous_capillary_time",
        "y": "Ca_cm",
        "xlabel": LABEL_T_VISC,
        "ylabel": LABEL_CA,
    },
    {
        "filename": "06_Ca_cm_vs_x_avg.png",
        "title": _TITLE_CENTRE,
        "x": "avg_x_travel_norm",
        "y": "Ca_cm",
        "xlabel": LABEL_X_AVG_HALF_BASE,
        "ylabel": LABEL_CA,
    },
    {
        "filename": "07_contact_angles_vs_iteration.png",
        "x": "viscous_capillary_time",
        "y_pair": ("ca_trailing", "ca_leading"),
        "pair_labels": ("Trailing", "Leading"),
        "xlabel": LABEL_T_VISC,
        "ylabel": "Contact angle (degrees)",
    },
    {
        "filename": "08_contact_angles_vs_x_avg.png",
        "x": "avg_x_travel_norm",
        "y_pair": ("ca_trailing", "ca_leading"),
        "pair_labels": ("Trailing", "Leading"),
        "xlabel": LABEL_X_AVG_HALF_BASE,
        "ylabel": r"$\theta$ (degrees)",
    },
    {
        "filename": "10_Re_vs_iteration.png",
        "title": _TITLE_FLUID,
        "x": "viscous_capillary_time",
        "y": "Re",
        "xlabel": LABEL_T_VISC,
        "ylabel": LABEL_RE,
    },
    {
        "filename": "11_Re_vs_x_avg.png",
        "title": _TITLE_FLUID,
        "x": "avg_x_travel_norm",
        "y": "Re",
        "xlabel": LABEL_X_AVG_HALF_BASE,
        "ylabel": LABEL_RE,
    },
    {
        "filename": "12_We_vs_iteration.png",
        "title": _TITLE_FLUID,
        "x": "viscous_capillary_time",
        "y": "We",
        "xlabel": LABEL_T_VISC,
        "ylabel": LABEL_WE,
    },
    {
        "filename": "13_We_vs_x_avg.png",
        "title": _TITLE_FLUID,
        "x": "avg_x_travel_norm",
        "y": "We",
        "xlabel": LABEL_X_AVG_HALF_BASE,
        "ylabel": LABEL_WE,
    },
    {
        "filename": "14_contact_length_vs_iteration.png",
        "x": "viscous_capillary_time",
        "y": "L_over_Omega",
        "xlabel": LABEL_T_VISC,
        "ylabel": LABEL_L_OMEGA,
    },
    {
        "filename": "15_contact_length_vs_x_avg.png",
        "x": "avg_x_travel_norm",
        "y": "L_over_Omega",
        "xlabel": LABEL_X_AVG_HALF_BASE,
        "ylabel": LABEL_L_OMEGA,
    },
]

_COMPARISON_MARKERS = ["o", "s", "D", "^", "v", "<", ">", "p", "*", "h", "H", "+", "x"]


def _safe_load_config(toml_path: Path) -> SimulationConfig | None:
    from src.simulation_io.readers import TomlAdapter

    try:
        return TomlAdapter().load(str(toml_path))
    except Exception as exc:  # noqa: BLE001
        print(f"  Skipped {toml_path.parent}: {exc}")
        return None


def _load_comparison_entries(run_dirs: Sequence[Path], label_keys: Sequence[str] | None = None) -> list[dict]:
    """Collect the processed CSVs of *run_dirs*, labelled and ordered.

    A run without ``simulation_data.csv`` or a readable ``config.toml`` is left
    out. Legend labels come from the dimensionless numbers that differ across the
    collected runs (see :mod:`src.simulation_io.analysis.run_labels`), which is a
    property of the whole set — so they are assigned once, after every run has
    been read, rather than per run inside the loop. *label_keys* overrides that
    selection. Runs are ordered by the labelled quantities when there are any,
    and by advancing contact angle otherwise, so the legend reads monotonically.
    """
    try:
        import pandas as pd
    except ImportError:
        return []

    from src.simulation_io.analysis.droplet_metrics import initial_contact_angle
    from src.simulation_io.analysis.physical_parameters import compute_dimensionless_numbers

    wants_theta = THETA_INIT_KEY in (label_keys or ())
    entries = []
    for run_dir in run_dirs:
        csv_path = run_dir / SIMULATION_CSV_FILENAME
        toml_path = run_dir / CONFIG_FILENAME
        if not (csv_path.is_file() and toml_path.is_file()):
            continue
        config = _safe_load_config(toml_path)
        if config is None:
            continue

        entries.append(
            {
                "name": config.simulation_name or _clean_dir_label(run_dir.name),
                "numbers": compute_dimensionless_numbers(config),
                "theta_init": initial_contact_angle(config) if wants_theta else None,
                "sort_key": 0,
                "data": pd.read_csv(csv_path),
            }
        )

    return _label_and_sort(entries, label_keys)


def _label_and_sort(entries: list[dict], label_keys: Sequence[str] | None) -> list[dict]:
    """Attach a legend label to every entry and order the set for the legend."""
    names = [entry["name"] for entry in entries]
    numbers = [entry["numbers"] for entry in entries]
    keys = resolve_label_keys(numbers, label_keys)
    angles = [entry.get("theta_init") for entry in entries]
    for entry, label in zip(entries, build_run_labels(names, numbers, keys, angles), strict=True):
        entry["label"] = label

    numeric_keys = [key for key in keys if key != NAME_KEY]
    if numeric_keys:
        return sorted(entries, key=lambda e: label_sort_key(e["numbers"], numeric_keys, e.get("theta_init")))
    return sorted(entries, key=lambda e: e["sort_key"])


def _title_terms(entries: list[dict]) -> dict[str, str]:
    """The inclusion and centre names for the plot titles, from the CSVs' ``dispersed_phase``.

    A vapour inclusion's centre is its area centroid; a liquid one's is the
    density-weighted centre of mass. A mixed set, or CSVs written before the
    column existed, read "inclusion" and "centre".
    """
    phases = {
        str(phase)
        for entry in entries
        if "dispersed_phase" in entry["data"].columns
        for phase in entry["data"]["dispersed_phase"].dropna().unique()
    }
    if phases == {"vapour"}:
        return {"inclusion": "vapour", "centre": "area centroid"}
    if phases == {"liquid"}:
        return {"inclusion": "liquid", "centre": "centre of mass"}
    return {"inclusion": "inclusion", "centre": "centre"}


def _clean_dir_label(dir_name: str) -> str:
    parts = dir_name.split("_", 1)
    name = parts[1] if len(parts) == _DIR_SPLIT_PARTS and parts[0].replace("-", "").isdigit() else dir_name
    return name.replace("_", " ").capitalize()


def _scatter_series(
    ax: matplotlib.axes.Axes,
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    *,
    color: str,
    marker: str,
    alpha: float,
    label: str,
) -> None:
    """Scatter one x/y series when both columns exist in *df*."""
    if x_col in df.columns and y_col in df.columns:
        ax.scatter(
            df[x_col],
            df[y_col],
            marker=marker,
            s=DEFAULT_STYLE.scatter_marker_size,
            color=color,
            alpha=alpha,
            label=label,
        )


def _plot_comparison_entry(
    ax: matplotlib.axes.Axes,
    df: pd.DataFrame,
    pc: _PlotConfig,
    x_col: str,
    color: str,
    marker: str,
    label: str,
) -> None:
    """Plot one entry from _COMPARISON_PLOT_CONFIGS for a single run."""
    if "y_pair" not in pc:
        _scatter_series(ax, df, x_col, pc["y"], color=color, marker=marker, alpha=1.0, label=label)
        return

    y1, y2 = pc["y_pair"]
    l1, l2 = pc["pair_labels"]
    _scatter_series(ax, df, x_col, y1, color=color, marker=marker, alpha=1.0, label=f"{label} ({l1})")
    _scatter_series(ax, df, x_col, y2, color=color, marker=marker, alpha=0.5, label=f"{label} ({l2})")


def compare_runs(
    run_dirs: Sequence[str | Path],
    out_dir: str | Path,
    label_keys: Sequence[str] | None = None,
    *,
    show_titles: bool = True,
) -> None:
    """Overlay the ``simulation_data.csv`` series of *run_dirs* in one set of plots.

    Each run's CSV is the one :func:`build_simulation_csv` wrote; a run without
    one is left out. The plots go to *out_dir*.

    Args:
        run_dirs: The run directories to overlay.
        out_dir: Directory for the comparison plots, created when missing.
        label_keys: Legend-label keys from :data:`LABEL_PARAM_CHOICES`. ``None``
            labels the runs with whichever dimensionless numbers differ between
            them, falling back to the run names when none do.
        show_titles: Title the speed plots with what the speed is measured on.
            ``False`` leaves the title out, for a figure with a caption.
    """
    import matplotlib.pyplot as plt

    entries = _load_comparison_entries([Path(run_dir).resolve() for run_dir in run_dirs], label_keys)
    if not entries:
        print("No processed simulation data found for comparison.")
        return

    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    colors = list(TABLEAU_COLORS.values())
    terms = _title_terms(entries)

    for pc in _COMPARISON_PLOT_CONFIGS:
        fig, ax = plt.subplots(figsize=DEFAULT_STYLE.comparison_figsize)
        for i, entry in enumerate(entries):
            color = str(colors[i % len(colors)])
            marker = _COMPARISON_MARKERS[i % len(_COMPARISON_MARKERS)]
            x_col = pc["x"]
            if x_col not in entry["data"].columns:
                continue
            _plot_comparison_entry(ax, entry["data"], pc, x_col, color, marker, entry["label"])

        ax.set_xlabel(pc["xlabel"], fontsize=DEFAULT_STYLE.comparison_axis_label_fontsize)
        ax.set_ylabel(pc["ylabel"], fontsize=DEFAULT_STYLE.comparison_axis_label_fontsize)
        ax.tick_params(axis="both", labelsize=DEFAULT_STYLE.comparison_tick_label_fontsize)
        if show_titles and "title" in pc:
            ax.set_title(pc["title"].format(**terms), fontsize=DEFAULT_STYLE.comparison_legend_fontsize + 4)
        handles, labels = ax.get_legend_handles_labels()
        if handles:
            ax.legend(handles, labels, fontsize=DEFAULT_STYLE.comparison_legend_fontsize, loc="best")
        ax.grid(False)
        plt.tight_layout()
        out_path = out_dir / pc["filename"]
        fig.savefig(out_path, dpi=DEFAULT_STYLE.dpi, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved {out_path}")
