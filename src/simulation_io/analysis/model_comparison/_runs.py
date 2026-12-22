"""One run of a sweep: its scalars and the per-frame series the force balance reads.

Reads each run's existing ``simulation_data.csv`` and ``config.toml``; nothing is
written into a run directory. A run copied off the cluster carries cluster paths
(``init_dir`` under ``/scratch``, run lists under the home results root), so every
path is *re-rooted*: the part before its ``YYYY-MM-DD`` directory is replaced by
the data root the runs now live under.

Manuscript definitions, all in units of ``R0 = sqrt(Omega_D)``:

* ``X = travel * (x_centroid - step_x) / R0``: the origin and centroid of
  ``02_Ca_vs_x_avg`` (CSV ``avg_x_location``), normalised by ``R0``, not by the
  half-base that figure uses;
* ``Ca = mu v / gamma = rho_l * Ca_csv`` (the CSV's ``Ca`` is ``v nu / gamma``, with
  ``v`` the mean fluid ``u_x`` of the inclusion);
* ``T = (t - t_0) gamma / (mu R0)``;
* ``l = |x_R - x_L| / R0``, unwrapped across a periodic ``x`` axis;
* ``H = cos(theta_trailing) - cos(theta_leading)``.
"""

from __future__ import annotations
import math
import re
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING
from typing import NamedTuple
import numpy as np
import pandas as pd
from src.config.adapter_dict import DictAdapter
from src.config.run_config import CONFIG_FILENAME
from src.config.run_config import SIMULATION_CSV_FILENAME
from src.config.wetting import chemical_step_regions
from src.simulation_io.analysis.physical_parameters.physical_parameters import resolve_dimensionless_inputs

if TYPE_CHECKING:
    from src.config.simulation_config import SimulationConfig

_DATE_DIR = re.compile(r"\d{4}-\d{2}-\d{2}")

#: Frame columns every :class:`RunRecord` carries.
FRAME_COLUMNS = ("t", "T", "X", "Ca", "lead", "trail", "l", "H", "theta_lead", "theta_trail")


class StageAngles(NamedTuple):
    """The imposed contact angles, in degrees: pre-step and post-step windows."""

    advancing_pre: float
    receding_pre: float
    advancing_post: float
    receding_post: float


@dataclass(frozen=True)
class RunRecord:
    """One simulation: its scalars and its frames (columns :data:`FRAME_COLUMNS`).

    ``lead`` and ``trail`` are contact-line positions in lattice units (lab frame);
    ``travel`` is ``+1`` when the inclusion moves toward ``+x``.
    """

    name: str
    path: Path
    sweeps: tuple[str, ...]
    r0: float
    alpha: float
    tau: float
    nu: float
    gamma: float
    rho_l: float
    g: float
    nx: int
    step_x: float
    edge_width: float
    travel: float
    angles: StageAngles
    frames: pd.DataFrame

    @property
    def mu(self) -> float:
        """Dynamic viscosity ``rho_l * nu``."""
        return self.rho_l * self.nu

    @property
    def bo(self) -> float:
        """``Bo_parallel = rho_l g R0^2 sin(alpha) / gamma``."""
        return self.rho_l * self.g * self.r0**2 * math.sin(math.radians(self.alpha)) / self.gamma

    @property
    def oh(self) -> float:
        """``Oh = mu / sqrt(rho_l gamma R0)``."""
        return self.mu / math.sqrt(self.rho_l * self.gamma * self.r0)


def reroot(path: str | Path, data_root: Path | None) -> Path:
    """*path* with everything before its ``YYYY-MM-DD`` directory replaced by *data_root*.

    Unchanged without a data root or without a date directory.
    """
    path = Path(path)
    if data_root is None:
        return path
    parts = path.parts
    for i, part in enumerate(parts):
        if _DATE_DIR.fullmatch(part):
            return data_root.joinpath(*parts[i:])
    return path


def load_relocated_config(run_dir: Path, data_root: Path | None) -> SimulationConfig:
    """The run's configuration, with its ``init_dir`` re-rooted, built in memory.

    The file itself is never rewritten (``TomlAdapter`` would write an upgraded
    layout back into a run directory's own ``config.toml``).
    """
    raw = tomllib.loads((run_dir / CONFIG_FILENAME).read_text(encoding="utf-8"))
    core = raw.get("simulation_type", raw)
    if core.get("init_dir"):
        core["init_dir"] = str(reroot(core["init_dir"], data_root))
    return DictAdapter().load(raw)


def _angles(config: SimulationConfig) -> StageAngles:
    section = config.chemical_step or {}
    return StageAngles(
        float(section["ca_advancing_pre_step"]),
        float(section["ca_receding_pre_step"]),
        float(section["ca_advancing_post_step"]),
        float(section["ca_receding_post_step"]),
    )


def _cos(degrees: pd.Series) -> np.ndarray:
    return np.cos(np.radians(degrees.to_numpy(float)))


def build_frames(
    raw: pd.DataFrame, *, r0: float, rho_l: float, mu: float, gamma: float, nx: int, travel: float
) -> pd.DataFrame:
    """The frame table of one run from its ``simulation_data.csv`` columns."""
    t = raw["iteration"].to_numpy(float)
    left, right = raw["cll_left"].to_numpy(float), raw["cll_right"].to_numpy(float)
    span = right - left
    span = np.where(span < 0.0, span + nx, span)  # a base straddling the periodic seam
    lead, trail = (right, left) if travel > 0 else (left, right)
    theta_lead, theta_trail = (raw["ca_right"], raw["ca_left"]) if travel > 0 else (raw["ca_left"], raw["ca_right"])
    return pd.DataFrame(
        {
            "t": t,
            "T": (t - t[0]) * gamma / (mu * r0),
            "X": travel * raw["avg_x_location"].to_numpy(float) / r0,
            "Ca": rho_l * raw["Ca"].to_numpy(float),  # already in the travel frame
            "lead": lead,
            "trail": trail,
            "l": np.abs(span) / r0,
            "H": _cos(theta_trail) - _cos(theta_lead),
            "theta_lead": theta_lead.to_numpy(float),
            "theta_trail": theta_trail.to_numpy(float),
        }
    )


def load_run(run_dir: Path, sweeps: tuple[str, ...], data_root: Path | None) -> RunRecord:
    """Read one run directory (already re-rooted) into a :class:`RunRecord`.

    Raises:
        ValueError: The run lacks a chemical step, gravity or surface tension, or its CSV.
    """
    config = load_relocated_config(run_dir, data_root)
    inputs = resolve_dimensionless_inputs(config)
    regions = chemical_step_regions(config)
    if inputs is None or regions is None or inputs.g is None or inputs.angle_deg is None:
        msg = f"{run_dir}: needs gamma, rho_l, gravity and a chemical step"
        raise ValueError(msg)
    if not inputs.length_resolved:
        msg = f"{run_dir}: cannot read its init field {config.init_dir}; name the runs' new root with --data-root"
        raise ValueError(msg)
    csv = run_dir / SIMULATION_CSV_FILENAME
    if not csv.is_file():
        msg = f"{run_dir}: no {SIMULATION_CSV_FILENAME} (build it with `tud-lbm visualise analysis`)"
        raise ValueError(msg)
    nx = int(config.grid_shape[0])
    mu = inputs.rho_l * inputs.nu
    frames = build_frames(
        pd.read_csv(csv),
        r0=inputs.length,
        rho_l=inputs.rho_l,
        mu=mu,
        gamma=inputs.gamma,
        nx=nx,
        travel=regions.travel,
    )
    return RunRecord(
        name=str(config.simulation_name),
        path=run_dir,
        sweeps=sweeps,
        r0=inputs.length,
        alpha=inputs.angle_deg,
        tau=float(config.tau),
        nu=inputs.nu,
        gamma=inputs.gamma,
        rho_l=inputs.rho_l,
        g=inputs.g,
        nx=nx,
        step_x=regions.step_x,
        edge_width=regions.edge_width,
        travel=regions.travel,
        angles=_angles(config),
        frames=frames,
    )


def load_sweeps(sweep_runs: dict[str, list[Path]], data_root: Path | None) -> list[RunRecord]:
    """Every run of every sweep, once, in first-listed order; each knows all its sweeps."""
    membership: dict[Path, list[str]] = {}
    for sweep, run_dirs in sweep_runs.items():
        for run_dir in run_dirs:
            membership.setdefault(reroot(run_dir, data_root), []).append(sweep)
    return [load_run(path, tuple(sweeps), data_root) for path, sweeps in membership.items()]
