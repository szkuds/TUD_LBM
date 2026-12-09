"""``tud-lbm compare model-comparison``: run lists, the reference, the defaults and the output."""

from __future__ import annotations
from typing import TYPE_CHECKING
import pytest
from click.testing import CliRunner
import src.simulation_io.analysis.model_comparison as model_comparison_package
from src.cli.commands import cli
from src.config.run_config import MODEL_COMPARISON_DIRNAME
from tests.support.model_comparison import SWEEPS
from tests.support.model_comparison import load_run_stub
from tests.support.model_comparison import load_sweeps_stub
from tests.support.model_comparison import make_sweep_dirs

if TYPE_CHECKING:
    from pathlib import Path


@pytest.fixture
def target(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A comparison folder with one ``simulation_dirs.txt`` per sweep of synthetic runs."""
    monkeypatch.setattr(model_comparison_package, "load_sweeps", load_sweeps_stub)
    monkeypatch.setattr(model_comparison_package, "load_run", load_run_stub)
    runs = make_sweep_dirs(tmp_path / "runs")
    folder = tmp_path / "comparisons"
    for sweep, run_dirs in runs.items():
        (folder / sweep).mkdir(parents=True)
        listing = "".join(f"{run_dir}\n" for run_dir in run_dirs)
        (folder / sweep / "simulation_dirs.txt").write_text(listing, encoding="utf-8")
    return folder


def _invoke(target: Path, *extra: str):
    args = ["compare", "model-comparison", str(target), "--allowed-root", str(target.parent), *extra]
    return CliRunner().invoke(cli, args)


def test_writes_into_the_target_with_the_regime_map_lambda(target):
    regime = target / "regime_map"
    regime.mkdir()
    (regime / "regime_map.csv").write_text(
        "# lambda_star_global = 4.65 (fit)\nrun,regime\nref,Steady\n", encoding="utf-8"
    )

    result = _invoke(target, "--no-draft-notes")

    assert result.exit_code == 0, result.output
    header = (target / MODEL_COMPARISON_DIRNAME / "model_comparison.csv").read_text(encoding="utf-8")
    assert "lambda_star_global = 4.65 (regime map" in header
    assert "# option ref_run =" in header
    assert all(name in result.output for names in SWEEPS.values() for name in names)
    assert "Model comparison complete" in result.output


def test_takes_the_given_reference_lambda_and_output_folder(target, tmp_path):
    out_dir = tmp_path / "elsewhere"
    reference = tmp_path / "runs" / "r2"

    result = _invoke(
        target, "--ref-run", str(reference), "--lambda-star", "5.0", "--regime-y", "R0", "--out-dir", str(out_dir)
    )

    assert result.exit_code == 0, result.output
    header = (out_dir / "model_comparison.csv").read_text(encoding="utf-8")
    assert "lambda_star_global = 5 (given)" in header
    assert "option regime_y = R0" in header
    assert (out_dir / "model_vs_simulation_notes.pdf").is_file()


def test_a_missing_run_list_is_a_usage_error(target):
    result = _invoke(target, "--sweep", "var_missing")

    assert result.exit_code == 2
    assert "no run list for sweep 'var_missing'" in result.output


def test_without_a_shared_run_the_reference_must_be_named(target):
    result = _invoke(target, "--sweep", "var_inc")

    assert result.exit_code == 2
    assert "--ref-run" in result.output
