"""Characterization tests pinning ``simulation_data.csv`` output.

These guard the droplet-metric refactor: the CSV that ``build_simulation_csv``
produces must not drift except where a change is deliberate and documented.
"""

from __future__ import annotations
from dataclasses import replace
from itertools import pairwise
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from src.simulation_io.analysis.droplet_metrics import droplet_series_for_run
from src.simulation_io.analysis.physical_parameters import resolve_dimensionless_inputs
from src.simulation_io.plotting._simulation_csv import build_simulation_csv
from tests.support.run_dirs import NONUNIFORM_ITERATIONS
from tests.support.run_dirs import SAVE_INTERVAL
from tests.support.run_dirs import UNIFORM_ITERATIONS
from tests.support.run_dirs import build_run_dir
from tests.support.run_dirs import wetting

_FIXTURES = Path(__file__).parent / "fixtures"

_GOLDEN = {
    "uniform": UNIFORM_ITERATIONS,
    "nonuniform": NONUNIFORM_ITERATIONS,
}


@pytest.mark.parametrize("name", sorted(_GOLDEN))
def test_simulation_csv_matches_golden(tmp_path: Path, name: str) -> None:
    """The CSV matches its committed golden fixture exactly."""
    run_dir = build_run_dir(tmp_path, iterations=_GOLDEN[name])

    out = build_simulation_csv(run_dir, wetting())

    assert out is not None
    produced = pd.read_csv(out)
    expected = pd.read_csv(_FIXTURES / f"simulation_data_golden_{name}.csv")
    pd.testing.assert_frame_equal(produced, expected)


def test_uniform_run_gaps_equal_save_interval() -> None:
    """The uniform fixture's gaps match save_interval.

    Differentiating by nominal interval and by actual gap must agree here, so
    this fixture stays byte-identical across the backward-diff change.
    """
    gaps = {b - a for a, b in pairwise(UNIFORM_ITERATIONS)}

    assert gaps == {SAVE_INTERVAL}


def test_nonuniform_run_gaps_differ_from_save_interval() -> None:
    """The non-uniform fixture's gaps diverge from save_interval.

    This is the fixture that distinguishes the two differentiation schemes.
    """
    gaps = {b - a for a, b in pairwise(NONUNIFORM_ITERATIONS)}

    assert gaps != {SAVE_INTERVAL}
    assert any(gap != SAVE_INTERVAL for gap in gaps)


def test_viscous_capillary_time_matches_its_definition(tmp_path: Path) -> None:
    """``T = (t - t_0) gamma / (eta R_0)`` with ``R_0 = sqrt(Omega_D)``, over the real gaps."""
    config = wetting()
    out = build_simulation_csv(build_run_dir(tmp_path, iterations=NONUNIFORM_ITERATIONS), config)
    assert out is not None
    frame = pd.read_csv(out)
    inputs = resolve_dimensionless_inputs(config)
    assert inputs is not None

    elapsed = frame["iteration"] - NONUNIFORM_ITERATIONS[0]
    expected = elapsed * inputs.gamma / (inputs.rho_l * inputs.nu * inputs.length)
    assert frame["viscous_capillary_time"].to_numpy() == pytest.approx(expected.to_numpy())
    assert frame["viscous_capillary_time"].iloc[-1] > 0.0


def test_viscous_capillary_time_is_nan_without_a_viscosity(tmp_path: Path) -> None:
    """A run at ``tau = 0.5`` has no viscous-capillary time; its points are left out of the plots."""
    series = droplet_series_for_run(build_run_dir(tmp_path, iterations=UNIFORM_ITERATIONS), wetting())
    assert series is not None
    inviscid = replace(series, scales=replace(series.scales, nu=0.0))

    assert np.isnan(inviscid.viscous_capillary_time).all()
