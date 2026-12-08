"""Synthetic chemical-step runs for the model-comparison tests.

A run here is a :class:`RunRecord` built from a hand-made ``simulation_data.csv`` table,
so the analysis, the figure and the command can run without a simulation.
"""

from __future__ import annotations
from dataclasses import replace
from pathlib import Path
import numpy as np
import pandas as pd
from src.simulation_io.analysis.model_comparison._runs import RunRecord
from src.simulation_io.analysis.model_comparison._runs import StageAngles
from src.simulation_io.analysis.model_comparison._runs import build_frames
from src.simulation_io.analysis.model_comparison._runs import reroot

REFERENCE_ANGLES = StageAngles(120.0, 100.0, 70.0, 50.0)

#: Three sweeps that share the run ``ref``; ``oh2`` is the one run with an overshoot.
SWEEPS = {"var_inc": ("ref", "bo2"), "var_tau": ("ref", "oh2"), "var_r": ("ref", "r2")}
_VARIANTS: dict[str, tuple[dict[str, float], dict[str, float]]] = {
    "ref": ({}, {}),
    "bo2": ({"ca_scale": 1.3}, {"g": 7e-6}),
    "oh2": ({"ca_scale": 0.8, "bump": 0.03}, {"nu": 0.2}),
    "r2": ({"ca_scale": 1.1}, {"r0": 36.0}),
}


def synthetic_record(name: str = "synthetic", ca_scale: float = 1.0, bump: float = 0.0) -> RunRecord:
    """A droplet that depins, crosses a step at x = 80 and settles, sampled at 160 frames.

    *bump* adds a peak to ``Ca`` while the leading line crosses the step: an overshoot.
    """
    n = 160
    it = np.arange(n) * 200.0
    s = np.linspace(0.0, 1.0, n)
    centre = 50.0 + 70.0 * s
    half = 20.0 + np.where(centre > 72.0, 6.0 * (1.0 - np.exp(-(centre - 72.0) / 4.0)), 0.0)
    left, right = centre - half, centre + half
    left = np.where(centre < 52.0, left[0], left)
    right = np.where(centre < 52.0, right[0], right)
    ca_csv = ca_scale * np.interp(right, [0.0, 80.0, 81.0, 300.0], [0.08, 0.08, 0.15, 0.15])
    ca_csv = ca_csv + bump * np.exp(-(((right - 84.0) / 2.0) ** 2))
    raw = pd.DataFrame(
        {
            "iteration": it,
            "avg_x_location": centre - 80.0,
            "cll_left": left,
            "cll_right": right,
            "ca_left": np.where(left > 79.0, 50.0, 100.0),
            "ca_right": np.where(right > 80.0, 70.0, 120.0),
            "Ca": ca_csv,
        }
    )
    frames = build_frames(raw, r0=32.0, rho_l=1.0, mu=0.16, gamma=0.005, nx=200, travel=1.0)
    return RunRecord(
        name=name,
        path=Path(f"/tmp/{name}"),
        sweeps=("sweep",),
        r0=32.0,
        alpha=60.0,
        tau=0.99,
        nu=0.16,
        gamma=0.005,
        rho_l=1.0,
        g=5e-6,
        nx=200,
        step_x=80.0,
        edge_width=1.0,
        travel=1.0,
        angles=REFERENCE_ANGLES,
        frames=frames,
    )


def sweep_record(path: Path, sweeps: tuple[str, ...]) -> RunRecord:
    """The run of :data:`SWEEPS` named by the last part of *path*, placed at *path*."""
    shape, scalars = _VARIANTS[path.name]
    return replace(synthetic_record(path.name, **shape), path=path, sweeps=sweeps, **scalars)


def sweep_records(root: Path) -> list[RunRecord]:
    """Every run of :data:`SWEEPS` under *root*, once, each knowing all its sweeps."""
    membership: dict[str, list[str]] = {}
    for sweep, names in SWEEPS.items():
        for name in names:
            membership.setdefault(name, []).append(sweep)
    return [sweep_record(root / name, tuple(sweeps)) for name, sweeps in membership.items()]


def make_sweep_dirs(root: Path) -> dict[str, list[Path]]:
    """Create an empty directory per run of :data:`SWEEPS`; the run lists by sweep."""
    runs = {sweep: [root / name for name in names] for sweep, names in SWEEPS.items()}
    for run_dirs in runs.values():
        for run_dir in run_dirs:
            run_dir.mkdir(parents=True, exist_ok=True)
    return runs


def load_sweeps_stub(sweep_runs: dict[str, list[Path]], data_root: Path | None) -> list[RunRecord]:
    """Stands in for ``load_sweeps``: the synthetic run of each listed directory."""
    membership: dict[Path, list[str]] = {}
    for sweep, run_dirs in sweep_runs.items():
        for run_dir in run_dirs:
            membership.setdefault(reroot(run_dir, data_root), []).append(sweep)
    return [sweep_record(path, tuple(sweeps)) for path, sweeps in membership.items()]


def load_run_stub(run_dir: Path, sweeps: tuple[str, ...], _data_root: Path | None) -> RunRecord:
    """Stands in for ``load_run``: an unlisted directory is read as the run ``ref``."""
    name = run_dir.name if run_dir.name in _VARIANTS else "ref"
    return replace(synthetic_record(name), path=run_dir, sweeps=sweeps)
