"""The ``tud-lbm compare`` and ``tud-lbm analyse`` groups.

``compare runs``       overlay the ``simulation_data.csv`` series of several runs;
``compare regime-map`` classify several runs and plot any pair of dimensionless numbers;
``compare model-comparison`` the chemical-step sweeps against the reduced force balance;
``compare overview``   one figure with a ``Ca`` panel per sweep;
``analyse ...``        standalone physics diagnostics of one configuration.

Both ``compare`` subcommands name their runs the same way: a directory, whose run
directories are found at any depth, or a ``.txt`` file listing run directories.
"""

from __future__ import annotations
import sys
from pathlib import Path
from typing import TYPE_CHECKING
import click
from src.cli._console import cli_command
from src.cli._console import console
from src.cli._console import success
from src.cli.app import cli
from src.cli.config_loading import _load_single_config
from src.cli.config_loading import _validate_run_dir_has_config
from src.config.analysis_options import AxisScale
from src.config.analysis_options import InputVariable
from src.config.analysis_options import MeasuredFriction
from src.config.analysis_options import Smoothing
from src.config.analysis_options import StepwiseBeta
from src.config.multiphase import is_multiphase
from src.config.run_config import ANALYSIS_DIRNAME
from src.config.run_config import COMPARISON_DIRNAME
from src.config.run_config import COMPARISON_OVERVIEW_DIRNAME
from src.config.run_config import COMPARISON_OVERVIEW_FILENAME
from src.config.run_config import DATA_DIRNAME
from src.config.run_config import MODEL_COMPARISON_DIRNAME
from src.config.run_config import PHYSICAL_PARAMETERS_FILENAME
from src.config.run_config import PLOTS_DIRNAME
from src.config.run_config import REGIME_MAP_DIRNAME
from src.config.run_config import SNAPSHOT_GLOB
from src.config.run_config import STAGE_FIGURE_DIRNAME
from src.config.run_config import STAGE_FIGURE_NAME

# Imported for its registration side effect: both choice lists below are read
# off the ``dimensionless`` registry at import time, and click evaluates them
# when the commands are defined.
from src.simulation_io.analysis.physical_parameters import dimensionless_keys
from src.simulation_io.analysis.run_labels import LABEL_PARAM_CHOICES
from src.simulation_io.analysis.run_labels import POST_WINDOW_KEY

if TYPE_CHECKING:
    import pandas as pd
    from src.cli.analysis_routing import RunSet
    from src.config import SimulationConfig

_AXIS_CHOICES = dimensionless_keys()
_SMOOTHING_CHOICES = [choice.value for choice in Smoothing]
_SCALE_CHOICES = [choice.value for choice in AxisScale]

_run_set_argument = click.argument("target", metavar="TARGET", type=click.Path(exists=True))
_allowed_root_option = click.option(
    "--allowed-root",
    "allowed_roots",
    multiple=True,
    type=click.Path(exists=True, file_okay=False),
    help="With a .txt list: an additional directory that a listed run directory may resolve within, beyond "
    "the default results root (repeatable, e.g. one per HPC mount).",
)


_comparison_out_dir_option = click.option(
    "--out-dir",
    "out_dir",
    type=click.Path(file_okay=False),
    default=None,
    help=f"Output directory (default: TARGET/{COMPARISON_DIRNAME}, or beside a .txt list).",
)
_regime_map_out_dir_option = click.option(
    "--out-dir",
    "out_dir",
    type=click.Path(file_okay=False),
    default=None,
    help=f"Output directory (default: TARGET/{REGIME_MAP_DIRNAME}, or beside a .txt list).",
)

_data_root_option = click.option(
    "--data-root",
    "data_root",
    type=click.Path(exists=True, file_okay=False),
    default=None,
    help="Directory the runs now live under: the part of every listed path (and of each config's init_dir) "
    "before its YYYY-MM-DD folder is replaced by it.",
)


def _resolve_runs(target: str, allowed_roots: tuple[str, ...]) -> RunSet:
    """Resolve TARGET into its runs, printing what was found."""
    from src.cli.analysis_routing import resolve_run_set

    run_set = resolve_run_set(target, allowed_roots)
    console.print(f"[dim]Runs          : {len(run_set.run_dirs)} from {target}[/dim]")
    return run_set


@cli.group()
def compare() -> None:
    """Build figures over several runs, given as a directory or a .txt list of run directories."""


@compare.command("runs")
@_run_set_argument
@_allowed_root_option
@_comparison_out_dir_option
@click.option(
    "--label-param",
    "label_params",
    multiple=True,
    type=click.Choice(LABEL_PARAM_CHOICES),
    help="Dimensionless number(s) to put in the legend labels, repeatable and rendered in the order "
    "given (default: whichever of Bo/Bo_parallel, Oh and Re differ across the runs). Use "
    "'theta_init' for the contact angle of the init field and 'name' for the run name.",
)
@click.option("--no-title", is_flag=True, default=False, help="Leave out the plot titles, for figures with a caption.")
@cli_command(title="Comparison", interrupt_message="Comparison interrupted by user.")
def compare_runs_command(
    target: str,
    allowed_roots: tuple[str, ...],
    out_dir: str | None,
    label_params: tuple[str, ...],
    no_title: bool,
) -> None:
    """Export each run's simulation_data.csv and overlay the runs of TARGET.

    Per-run figures are `tud-lbm visualise analysis RUN_DIR`.
    """
    from src.cli.analysis_routing import analyse_runs

    run_set = _resolve_runs(target, allowed_roots)
    if label_params:
        console.print(f"[dim]Legend labels : {', '.join(label_params)}[/dim]")
    console.print()

    if not run_set.run_dirs:
        console.print("[yellow]No simulation run directories found.[/yellow]")
        return
    destination = Path(out_dir) if out_dir is not None else run_set.out_root / COMPARISON_DIRNAME
    n_ok = analyse_runs(run_set, destination, label_keys=list(label_params) or None, show_titles=not no_title)
    if n_ok == 0:
        console.print("[yellow]No runs produced CSV data. Check the [wetting] section and snapshot files.[/yellow]")
        return

    success(f"Comparison complete!  {n_ok}/{len(run_set.run_dirs)} run(s) processed")
    console.print(f"[bold green]Plots saved to:[/bold green] {destination}")


@compare.command("regime-map")
@_run_set_argument
@_allowed_root_option
@_regime_map_out_dir_option
@click.option(
    "--smoothing",
    "smoothing",
    type=click.Choice(_SMOOTHING_CHOICES),
    default=Smoothing.RAW.value,
    help="Acceleration-curve smoothing for peak detection: 'raw' (default, unsmoothed) or "
    "'savgol' (Savitzky-Golay filtered, reduces spikiness).",
)
@click.option(
    "--x",
    "x_key",
    type=click.Choice(_AXIS_CHOICES),
    default=None,
    help="Dimensionless number on the x axis (default: bo_parallel).",
)
@click.option(
    "--y",
    "y_key",
    type=click.Choice(_AXIS_CHOICES),
    default=None,
    help="Dimensionless number on the y axis (default: oh).",
)
@click.option(
    "--xscale",
    "xscale",
    type=click.Choice(_SCALE_CHOICES),
    default=AxisScale.LINEAR.value,
    help="Scale of the x axis. Use 'log' for a quantity spanning decades, e.g. La.",
)
@click.option(
    "--yscale",
    "yscale",
    type=click.Choice(_SCALE_CHOICES),
    default=AxisScale.LINEAR.value,
    help="Scale of the y axis.",
)
@cli_command(title="Regime Map", interrupt_message="Regime map analysis interrupted by user.")
def regime_map(
    target: str,
    allowed_roots: tuple[str, ...],
    out_dir: str | None,
    smoothing: str,
    x_key: str | None,
    y_key: str | None,
    xscale: str,
    yscale: str,
) -> None:
    """Classify the runs of TARGET and plot any pair of dimensionless numbers.

    Regimes are pinning / dissipative / capillary / steady / unknown.
    """
    # Imported lazily so the CLI does not pull in the plotting stack to define
    # its options, and so tests can patch ``build_regime_map`` at this seam. The
    # axis defaults come from the same module for the same reason.
    from src.simulation_io.plotting.regime_map_plot import DEFAULT_X_KEY
    from src.simulation_io.plotting.regime_map_plot import DEFAULT_Y_KEY
    from src.simulation_io.plotting.regime_map_plot import build_regime_map

    run_set = _resolve_runs(target, allowed_roots)
    x_key = x_key or DEFAULT_X_KEY
    y_key = y_key or DEFAULT_Y_KEY
    console.print(f"[dim]Axes          : {x_key} ({xscale}) vs {y_key} ({yscale})[/dim]")
    console.print()

    out_path = build_regime_map(
        run_set.run_dirs,
        Path(out_dir) if out_dir is not None else run_set.out_root / REGIME_MAP_DIRNAME,
        smoothing=Smoothing(smoothing),
        x_key=x_key,
        y_key=y_key,
        xscale=AxisScale(xscale),
        yscale=AxisScale(yscale),
    )
    if out_path is None:
        console.print("[yellow]No runs produced a usable classification for these axes.[/yellow]")
        sys.exit(1)

    success("Regime map complete!")
    console.print(f"[bold green]Plot saved to:[/bold green] {out_path}")


_DEFAULT_SWEEPS = ("var_inc", "var_tau", "var_r")
_SWEEP_LIST_FILENAME = "simulation_dirs.txt"
_TABLE_COLUMNS = (
    ("run", "run"),
    ("Bo", "Bo"),
    ("Oh", "Oh"),
    ("pinned", "pinned"),
    ("X_LJ", "X_LJ"),
    ("X_TJ", "X_TJ"),
    ("Λ_shape", "Lambda_shape"),
    ("Λ", "Lambda"),
    ("Λ_sim", "Lambda_sim"),
    ("Π", "Pi"),
    ("os %", "overshoot_pct"),
    ("os step", "os_pct_step"),
    ("os meas", "os_pct_meas"),
    ("os fixed l", "os_pct_meas_fixed_l"),
    ("rms step", "rms_step"),
    ("rms meas", "rms_meas"),
)


def _model_comparison_runs(
    target: str, sweeps: tuple[str, ...], allowed_roots: tuple[str, ...]
) -> dict[str, list[Path]]:
    """The run directories of each sweep, from ``TARGET/<sweep>/simulation_dirs.txt``."""
    from src.cli.analysis_routing import parse_run_dir_list

    runs: dict[str, list[Path]] = {}
    for sweep in sweeps:
        listing = Path(target) / sweep / _SWEEP_LIST_FILENAME
        if not listing.is_file():
            msg = f"no run list for sweep {sweep!r}: {listing} does not exist"
            raise click.UsageError(msg)
        runs[sweep] = parse_run_dir_list(listing, allowed_roots)
        console.print(f"[dim]Sweep {sweep:8s}: {len(runs[sweep])} runs[/dim]")
    return runs


def _default_reference(runs: dict[str, list[Path]]) -> Path:
    """The first run listed in more than one sweep: the point the sweeps share."""
    seen: dict[Path, int] = {}
    for run_dirs in runs.values():
        for run_dir in run_dirs:
            seen[run_dir] = seen.get(run_dir, 0) + 1
    shared = [run_dir for run_dir, count in seen.items() if count > 1]
    if not shared:
        msg = "no run is in more than one sweep: name the reference run with --ref-run"
        raise click.UsageError(msg)
    return shared[0]


def _print_model_table(table: pd.DataFrame) -> None:
    from rich.table import Table

    rows = table.to_dict("records")
    out = Table(show_header=True, header_style="bold")
    for header, _ in _TABLE_COLUMNS:
        out.add_column(header, justify="left" if header == "run" else "right")
    for row in rows:
        cells = []
        for _, key in _TABLE_COLUMNS:
            value = row[key]
            cells.append(f"{value:.3f}" if isinstance(value, float) else str(value))
        out.add_row(*cells)
    console.print(out)


@compare.command("model-comparison")
@_run_set_argument
@_allowed_root_option
@click.option(
    "--sweep",
    "sweeps",
    multiple=True,
    default=_DEFAULT_SWEEPS,
    show_default=True,
    help=f"A sweep: a folder of TARGET holding {_SWEEP_LIST_FILENAME} (repeatable).",
)
@click.option(
    "--ref-run",
    "ref_run",
    type=click.Path(file_okay=False),
    default=None,
    help="Run directory of the reference case, panels (a)-(c) (default: the first run in more than one sweep).",
)
@_data_root_option
@click.option(
    "--regime-csv",
    "regime_csv",
    type=click.Path(exists=True, dir_okay=False),
    default=None,
    help="regime_map.csv whose lambda_star_global is used (default: TARGET/regime_map/regime_map.csv if present).",
)
@click.option("--lambda-star", "lambda_star", type=float, default=None, help="Use this lambda* instead.")
@click.option(
    "--stepwise-beta",
    type=click.Choice([c.value for c in StepwiseBeta]),
    default=StepwiseBeta.PRE.value,
    show_default=True,
    help="Stepwise friction factor: fixed at its pre-step value, or switched per stage.",
)
@click.option(
    "--input-var",
    type=click.Choice([c.value for c in InputVariable]),
    default=InputVariable.T.value,
    show_default=True,
    help="Interpolation variable of the measured-angle model's inputs.",
)
@click.option(
    "--meas-beta",
    type=click.Choice([c.value for c in MeasuredFriction]),
    default=MeasuredFriction.QUASI_STEADY.value,
    show_default=True,
    help="Friction of the measured-angle model: (Bo - H)/Ca per frame, or lambda* l with l measured or fixed at l_pre.",
)
@click.option(
    "--out-dir",
    "out_dir",
    type=click.Path(file_okay=False),
    default=None,
    help=f"Output directory (default: TARGET/{MODEL_COMPARISON_DIRNAME}).",
)
@cli_command(title="Model Comparison", interrupt_message="Model comparison interrupted by user.")
def model_comparison(
    target: str,
    allowed_roots: tuple[str, ...],
    sweeps: tuple[str, ...],
    ref_run: str | None,
    data_root: str | None,
    regime_csv: str | None,
    lambda_star: float | None,
    stepwise_beta: str,
    input_var: str,
    meas_beta: str,
    out_dir: str | None,
) -> None:
    """Compare the sweeps of TARGET with the reduced force balance (figure fig:model_vs_sim).

    Writes the figure, model_comparison.csv, l_table.csv, curves/ and diagnostics; refuses to overwrite.
    """
    from src.simulation_io.analysis.model_comparison import ModelOptions
    from src.simulation_io.analysis.model_comparison import run_model_comparison
    from src.simulation_io.analysis.model_comparison import summary_table

    runs = _model_comparison_runs(target, sweeps, allowed_roots)
    reference = Path(ref_run) if ref_run is not None else _default_reference(runs)
    if regime_csv is None and (Path(target) / "regime_map" / "regime_map.csv").is_file():
        regime_csv = str(Path(target) / "regime_map" / "regime_map.csv")
    destination = Path(out_dir) if out_dir is not None else Path(target) / MODEL_COMPARISON_DIRNAME
    options = ModelOptions(
        stepwise_beta=StepwiseBeta(stepwise_beta),
        input_var=InputVariable(input_var),
        meas_beta=MeasuredFriction(meas_beta),
    )
    command_options: dict[str, object] = {
        "sweeps": " ".join(sweeps),
        "ref_run": reference,
        "data_root": data_root,
        "regime_csv": regime_csv,
        "lambda_star": lambda_star,
        "stepwise_beta": stepwise_beta,
        "input_var": input_var,
        "meas_beta": meas_beta,
    }
    console.print(f"[dim]Reference     : {reference}[/dim]")
    console.print()
    result = run_model_comparison(
        runs,
        reference=reference,
        out_dir=destination,
        options=options,
        data_root=Path(data_root) if data_root is not None else None,
        lambda_star=lambda_star,
        regime_csv=Path(regime_csv) if regime_csv is not None else None,
        command_options=command_options,
    )
    _print_model_table(summary_table(result.comparison))
    for line in result.comparison.report:
        console.print(line, markup=False, highlight=False)
    success(f"Model comparison complete!  {len(result.written)} files")
    console.print(f"[bold green]Saved to:[/bold green] {destination}")


#: Panels of the paper's overview figure, in reading order.
_DEFAULT_PANELS = ("var_inc=bo_parallel", "var_tau=oh", "var_r=bo_parallel,oh", f"post_step={POST_WINDOW_KEY}")


def _parse_panels(panels: tuple[str, ...]) -> dict[str, list[str]]:
    """``SWEEP=KEY[,KEY]`` options as ``{sweep: keys}``, in the order given."""
    choices = (*LABEL_PARAM_CHOICES, POST_WINDOW_KEY)
    parsed: dict[str, list[str]] = {}
    for panel in panels:
        sweep, _, joined = panel.partition("=")
        keys = joined.split(",")
        unknown = [key for key in keys if key not in choices]
        if not sweep or unknown:
            msg = f"--panel {panel!r}: expected SWEEP=KEY[,KEY] with keys from {', '.join(choices)}"
            raise click.UsageError(msg)
        parsed[sweep] = keys
    return parsed


@compare.command("overview")
@_run_set_argument
@_allowed_root_option
@click.option(
    "--panel",
    "panels",
    multiple=True,
    default=_DEFAULT_PANELS,
    show_default=True,
    help=f"A panel: SWEEP=KEY[,KEY], a folder of TARGET holding {_SWEEP_LIST_FILENAME} and its legend keys "
    f"(those of `compare runs --label-param`, or '{POST_WINDOW_KEY}'). Repeatable, in reading order.",
)
@_data_root_option
@click.option(
    "--out-dir",
    "out_dir",
    type=click.Path(file_okay=False),
    default=None,
    help=f"Output directory (default: TARGET/{COMPARISON_OVERVIEW_DIRNAME}).",
)
@cli_command(title="Comparison Overview", interrupt_message="Comparison overview interrupted by user.")
def comparison_overview(
    target: str,
    allowed_roots: tuple[str, ...],
    panels: tuple[str, ...],
    data_root: str | None,
    out_dir: str | None,
) -> None:
    """Draw the sweeps of TARGET as one figure: Ca against X_CM/R_0, one panel per sweep.

    Reads each run's existing simulation_data.csv. No other figure is made.
    """
    label_keys = _parse_panels(panels)
    runs = _model_comparison_runs(target, tuple(label_keys), allowed_roots)

    from src.simulation_io.plotting.comparison_overview import OverviewPanel
    from src.simulation_io.plotting.comparison_overview import plot_comparison_overview

    destination = Path(out_dir) if out_dir is not None else Path(target) / COMPARISON_OVERVIEW_DIRNAME
    path = plot_comparison_overview(
        [OverviewPanel(runs[sweep], keys) for sweep, keys in label_keys.items()],
        destination / COMPARISON_OVERVIEW_FILENAME,
        data_root=Path(data_root) if data_root is not None else None,
    )
    success(f"Comparison overview complete!  {len(runs)} panel(s)")
    console.print(f"[bold green]Saved to:[/bold green] {path}")


@compare.command("stages")
@click.argument("reference", metavar="RUN_DIR", type=click.Path(exists=True, file_okay=False))
@click.option(
    "--timestep",
    "timesteps",
    type=int,
    multiple=True,
    required=True,
    help="A stage, drawn from the nearest snapshot of RUN_DIR; repeat for A, B, ... (earliest first).",
)
@click.option(
    "--sweep",
    "sweep",
    type=click.Path(exists=True),
    default=None,
    help="Runs whose droplet Ca goes beside the first panel, as panel (b): a directory or a .txt run list.",
)
@click.option(
    "--label-param",
    "label_params",
    multiple=True,
    type=click.Choice((*LABEL_PARAM_CHOICES, POST_WINDOW_KEY)),
    help="Legend keys of the --sweep runs, repeatable, in the order given (default: oh).",
)
@_allowed_root_option
@_data_root_option
@click.option(
    "--out-dir",
    "out_dir",
    type=click.Path(file_okay=False),
    default=None,
    help="Output directory (default: the --sweep folder's stage_figure/, else RUN_DIR/plots/analysis).",
)
@cli_command(title="Stage Figure", interrupt_message="Stage figure interrupted by user.")
def stage_figure_command(
    reference: str,
    timesteps: tuple[int, ...],
    sweep: str | None,
    label_params: tuple[str, ...],
    allowed_roots: tuple[str, ...],
    data_root: str | None,
    out_dir: str | None,
) -> None:
    """Draw the paper's stage figure of RUN_DIR: contact-line Ca and angle, stages, snapshots.

    With --sweep the droplet Ca of those runs goes beside it and the panels are lettered
    (a)-(c). Drawn at the text width and saved as PDF and PNG; the runs are only read.
    """
    from src.simulation_io.analysis.model_comparison._runs import load_relocated_config
    from src.simulation_io.plotting.comparison_overview import load_sweep
    from src.simulation_io.plotting.stage_figure import SweepPanel
    from src.simulation_io.plotting.stage_figure import save_print_figure
    from src.simulation_io.plotting.stage_figure import stage_figure

    root = Path(data_root) if data_root is not None else None
    run_dir = Path(reference)
    config = load_relocated_config(run_dir, root)
    files = sorted((run_dir / DATA_DIRNAME).glob(SNAPSHOT_GLOB))
    if not files:
        msg = f"{run_dir} has no snapshots in {DATA_DIRNAME}/"
        raise click.UsageError(msg)
    panel = None
    destination = run_dir / PLOTS_DIRNAME / ANALYSIS_DIRNAME
    if sweep is not None:
        run_set = _resolve_runs(sweep, allowed_roots)
        entries = load_sweep(run_set.run_dirs, list(label_params) or ["oh"], root)
        panel = SweepPanel([entry["data"] for entry in entries], [entry["label"] for entry in entries])
        destination = run_set.out_root / STAGE_FIGURE_DIRNAME
    if out_dir is not None:
        destination = Path(out_dir)
    paths = save_print_figure(stage_figure(config, files, timesteps, panel), destination / STAGE_FIGURE_NAME)
    success(f"Stage figure complete!  {len(set(timesteps))} stage(s)")
    for path in paths:
        console.print(f"[bold green]Saved to:[/bold green] {path}")


def _analyse_surface_tension(config: SimulationConfig, out_dir: Path) -> None:
    """Write the Young-Laplace calibration artefacts for *config* and report sigma."""
    if not is_multiphase(config):
        msg = "surface tension requires a multiphase configuration; got no [multiphase] section"
        raise ValueError(msg)

    from src.config.jax_config import configure_jax

    configure_jax()

    from src.simulation_io.analysis.surface_tension import calibrate_surface_tension
    from src.simulation_io.analysis.surface_tension import surface_tension_dir

    sigma = calibrate_surface_tension(config, out_dir)
    if sigma is None:
        return

    success(f"Surface tension: σ = {sigma:.6g}")
    console.print(f"[bold green]Calibration outputs saved to:[/bold green] {surface_tension_dir(out_dir)}")


def _analyse_coexistence(config: SimulationConfig, out_dir: Path) -> None:
    """Write the Maxwell-construction artefacts for *config* and report the coexistence pair."""
    if not is_multiphase(config):
        msg = "coexistence requires a multiphase configuration; got no [multiphase] section"
        raise ValueError(msg)

    from src.config.jax_config import configure_jax

    configure_jax()

    from src.simulation_io.analysis.coexistence import calibrate_coexistence
    from src.simulation_io.analysis.coexistence import coexistence_dir

    pair = calibrate_coexistence(config, out_dir)
    if pair is None:
        eos = config.multiphase["eos"] if config.multiphase else None
        console.print(
            f"[yellow]EOS {eos!r} has no coexistence solver: its rho_l/rho_v are its own parameters.[/yellow]"
        )
        return

    rho_v, rho_l = pair
    success(f"Maxwell coexistence: rho_v = {rho_v:.6g}, rho_l = {rho_l:.6g}")
    console.print(f"[bold green]Coexistence outputs saved to:[/bold green] {coexistence_dir(out_dir)}")


def _analyse_length_scale(config: SimulationConfig, run_dir: Path, out_dir: Path) -> None:
    """Plot the inclusion area behind the Bo/Oh length scale and refresh the parameter overview."""
    from src.simulation_io.analysis.physical_parameters import write_length_scale_figure
    from src.simulation_io.analysis.physical_parameters import write_physical_parameters

    figure_path = write_length_scale_figure(config, out_dir, run_dir=run_dir)
    if figure_path is None:
        console.print("[yellow]No inclusion area could be resolved; no figure written.[/yellow]")
    else:
        success("Length-scale diagnostic written")
        console.print(f"[bold green]Plot saved to:[/bold green] {figure_path}")

    # physical_parameters.txt is otherwise only written at run start, so a
    # finished run would keep the Bo computed before this analysis existed.
    overview_path = out_dir / PHYSICAL_PARAMETERS_FILENAME
    write_physical_parameters(config, overview_path)
    console.print(f"[bold green]Overview refreshed:[/bold green] {overview_path}")


_config_argument = click.argument("config_toml", type=click.Path(exists=True, dir_okay=False))
_analyse_out_dir_option = click.option(
    "--out-dir",
    "out_dir",
    type=click.Path(file_okay=False),
    default=None,
    help="Directory for analysis outputs (default: the directory holding the config).",
)


def _analysis_target(config_toml: str | Path, out_dir: str | None) -> tuple[SimulationConfig, Path]:
    """Load *config_toml* and resolve the output directory, printing it."""
    target_dir = Path(out_dir) if out_dir is not None else Path(config_toml).resolve().parent
    config = _load_single_config(str(config_toml))
    console.print(f"[dim]Output directory : {target_dir}[/dim]")
    console.print()
    return config, target_dir


@cli.group()
def analyse() -> None:
    """Run standalone physics diagnostics of one configuration or run."""


@analyse.command("surface-tension")
@_config_argument
@_analyse_out_dir_option
@cli_command(title="Analysis - surface tension", interrupt_message="Analysis interrupted by user.")
def analyse_surface_tension(config_toml: str, out_dir: str | None) -> None:
    """Report the measured lattice surface tension of the fluid in CONFIG_TOML.

    Writes the Young-Laplace calibration figures. This reads the calibration
    cache for any multiphase EOS, including one with a closed-form sigma that was
    measured for verification. A fluid not yet measured prints how to stage the
    droplet sweep (`tud-lbm calibration stage`).
    """
    config, target_dir = _analysis_target(config_toml, out_dir)
    _analyse_surface_tension(config, target_dir)


@analyse.command("coexistence")
@_config_argument
@_analyse_out_dir_option
@cli_command(title="Analysis - coexistence", interrupt_message="Analysis interrupted by user.")
def analyse_coexistence(config_toml: str, out_dir: str | None) -> None:
    """Compare the Maxwell coexistence densities of the EOS in CONFIG_TOML with the configured ones.

    Writes the equal-area figure. An EOS without a coexistence solver prints
    that its densities are parameters.
    """
    config, target_dir = _analysis_target(config_toml, out_dir)
    _analyse_coexistence(config, target_dir)


@analyse.command("length-scale")
@click.argument("run_dir", type=click.Path(exists=True, file_okay=False))
@_analyse_out_dir_option
@cli_command(title="Analysis - length scale", interrupt_message="Analysis interrupted by user.")
def analyse_length_scale(run_dir: str, out_dir: str | None) -> None:
    """Plot the inclusion area behind the Bo/Oh length scale of RUN_DIR.

    Compares it with the area measured from the run's snapshots, and refreshes
    physical_parameters.txt with the measured densities.
    """
    config, target_dir = _analysis_target(_validate_run_dir_has_config(run_dir), out_dir)
    _analyse_length_scale(config, Path(run_dir).resolve(), target_dir)
