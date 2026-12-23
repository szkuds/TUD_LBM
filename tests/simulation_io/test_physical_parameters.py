"""Tests for physical parameter overview generation."""

from __future__ import annotations
import math
import numpy as np
import pytest
from src.config import SimulationConfig
from src.config.init_field import load_init_field
from src.simulation_io.analysis.physical_parameters import build_overview
from src.simulation_io.analysis.physical_parameters import compute_dimensionless_numbers
from src.simulation_io.analysis.physical_parameters import inclusion_mask_from_rho
from src.simulation_io.analysis.physical_parameters import write_physical_parameters
from src.simulation_io.analysis.physical_parameters.physical_parameters import _contact_line_length_from_rho
from src.simulation_io.analysis.physical_parameters.physical_parameters import _get_contact_line_length_from_file
from src.simulation_io.analysis.physical_parameters.physical_parameters import _get_setup_droplet_area
from src.simulation_io.analysis.physical_parameters.physical_parameters import _inclusion_area_from_rho
from src.simulation_io.analysis.physical_parameters.physical_parameters import _resolve_buoyancy_delta_rho
from src.simulation_io.analysis.physical_parameters.physical_parameters import _resolve_gravity_inclination
from src.simulation_io.analysis.physical_parameters.physical_parameters import _resolve_gravity_value
from tests.support.config import merge_overrides


def _mp_config(**kwargs) -> SimulationConfig:
    base = {
        "multiphase": {"eos": "double-well", "kappa": 0.02, "rho_l": 1.0, "rho_v": 0.5, "interface_width": 2},
        "forces": {"gravity_force": {"force_g": 1e-6}},
        "grid_shape": (40, 20),
    }
    merge_overrides(base, kwargs)
    return SimulationConfig(**base)  # ty: ignore[invalid-argument-type]


def test_build_overview_uses_droplet_area_length_when_available():
    cfg = _mp_config(initialisation={"centres": [[0.5, 0.1]], "radii": [0.4]})

    text = build_overview(cfg)

    assert "gamma (surface tension):" in text
    assert "Oh (Ohnesorge number):" in text
    assert "Bo (Bond number):" in text
    assert "sqrt(A), init geometry" in text


def test_build_overview_falls_back_to_grid_x_length_when_droplet_missing():
    cfg = _mp_config(initialisation={"centres": [], "radii": []})

    text = build_overview(cfg)

    assert "Oh (Ohnesorge number):" in text
    assert "Bo (Bond number):" in text
    assert "grid_x" in text


def test_write_physical_parameters_creates_output_file(tmp_path):
    cfg = SimulationConfig(grid_shape=(8, 8), tau=0.8, nt=10)
    out = tmp_path / "nested" / "physical_parameters.txt"

    write_physical_parameters(cfg, out)

    assert out.exists()
    content = out.read_text(encoding="utf-8")
    assert "PHYSICAL PARAMETER OVERVIEW" in content
    assert "Collision" in content


def test_build_overview_splits_bond_number_for_inclined_gravity():
    cfg = _mp_config(
        forces={"gravity_force": {"force_g": 1e-6, "inclination_angle_deg": 30.0}},
        initialisation={"centres": [[0.5, 0.1]], "radii": [0.4]},
    )

    text = build_overview(cfg)

    assert "Bo (Bond number):" in text
    assert "Bo_perp (Bond normal):" in text
    assert "Bo_parallel (Bond tangential):" in text


def test_build_overview_uses_init_from_file_length_scale(tmp_path):
    rho = np.full((40, 20, 1, 1, 1), 0.5)
    rho[10:30, 0, 0, 0, 0] = 1.0
    npz_path = tmp_path / "init_state.npz"
    np.savez(npz_path, rho=rho)

    cfg = _mp_config(init_type="init_from_file", init_dir=str(npz_path), initialisation={})
    text = build_overview(cfg)

    # 20 liquid cells -> L_eff = sqrt(20) ~= 4.472
    expected = math.sqrt(20.0)
    assert f"L_eff={expected:.4g} (sqrt(A), init_from_file)" in text


@pytest.mark.parametrize("has_file", [True, False], ids=["file_without_rho", "no_file"])
def test_unreadable_init_field_gives_a_warning_and_no_length_based_number(tmp_path, has_file):
    """Regression: such a run reported Oh and Bo with the box width as its length."""
    npz_path = tmp_path / "init_state.npz"
    if has_file:
        np.savez(npz_path, u=np.zeros((40, 20, 1, 1, 2)))
    cfg = _mp_config(init_type="init_from_file", init_dir=str(npz_path), initialisation={})

    text = build_overview(cfg)
    numbers = compute_dimensionless_numbers(cfg)

    assert f"WARNING: cannot read the init field {npz_path}" in text
    assert "grid_x" not in text
    assert "Oh (Ohnesorge number):" not in text
    assert [numbers.get(key) for key in ("oh", "la", "bo", "bo_parallel", "re")] == [None] * 5
    assert numbers.get("hs") is not None  # built from the grid and the EOS, not from the inclusion


def test_resolve_gravity_value_prefers_scalar_g_over_force_dict():
    cfg = _mp_config(multiphase={"g": 2e-6}, forces={"gravity_force": {"force_g": 1e-6}})
    assert _resolve_gravity_value(cfg) == pytest.approx(2e-6)


def test_resolve_gravity_value_supports_masked_force():
    cfg = _mp_config(forces={"gravity_masked_force": {"force_g": 3e-6}})
    assert _resolve_gravity_value(cfg) == pytest.approx(3e-6)


def test_resolve_gravity_inclination_defaults_to_zero_when_missing_key():
    cfg = _mp_config(forces={"gravity_force": {"force_g": 1e-6}})
    assert _resolve_gravity_inclination(cfg) == pytest.approx(0.0)


def test_setup_droplet_area_full_circle_away_from_walls():
    # r = 0.25 * min(40, 20) = 5; nearest wall at distance 10 >= r -> full circle
    cfg = _mp_config(initialisation={"centres": [[0.5, 0.5]], "radii": [0.25]})
    area = _get_setup_droplet_area(cfg)
    assert area == pytest.approx(math.pi * 5.0**2)


def test_setup_droplet_area_clipped_by_nearest_wall():
    # r = 0.4 * 20 = 8; centre 2 lu from the bottom wall -> circular segment removed
    cfg = _mp_config(initialisation={"centres": [[0.5, 0.1]], "radii": [0.4]})
    r, d = 8.0, 2.0
    expected = math.pi * r**2 - (r**2 * math.acos(d / r) - d * math.sqrt(r**2 - d**2))
    area = _get_setup_droplet_area(cfg)
    assert area == pytest.approx(expected)


def test_setup_droplet_area_returns_none_without_droplet():
    cfg = _mp_config(initialisation={"centres": [], "radii": []})
    assert _get_setup_droplet_area(cfg) is None


def test_inclusion_area_from_rho_counts_a_droplet():
    rho = np.full((40, 20, 1, 1, 1), 0.5)
    rho[10:30, 3:8, 0, 0, 0] = 1.0
    assert _inclusion_area_from_rho(rho, rho_mean=0.75) == pytest.approx(20.0 * 5.0)


def test_inclusion_area_from_rho_counts_a_bubble_not_its_ambient():
    """The inclusion is the minority phase, whichever phase that is.

    Counting the dense side unconditionally measured the liquid ambient of a
    bubble run — here 700 cells rather than the bubble's 100.
    """
    rho = np.full((40, 20, 1, 1, 1), 1.0)
    rho[10:30, 3:8, 0, 0, 0] = 0.5
    assert _inclusion_area_from_rho(rho, rho_mean=0.75) == pytest.approx(20.0 * 5.0)


def test_inclusion_area_from_rho_returns_none_for_a_single_phase_field():
    rho = np.full((40, 20, 1, 1, 1), 0.5)
    assert _inclusion_area_from_rho(rho, rho_mean=0.75) is None


def test_contact_line_length_from_rho_returns_none_for_degenerate_profile():
    rho = np.ones((12, 6, 1, 1, 1)) * 0.5
    assert _contact_line_length_from_rho(rho, rho_mean=0.5) is None


def test_get_contact_line_length_from_file_returns_none_for_missing_file(tmp_path):
    cfg = _mp_config(init_type="init_from_file", init_dir=str(tmp_path / "missing.npz"), initialisation={})
    assert _get_contact_line_length_from_file(cfg) is None


# ---------------------------------------------------------------------------
# Densities measured off the field rather than taken from the config
# ---------------------------------------------------------------------------


def _drifted_field_config(tmp_path, **kwargs):
    """A config declaring rho_v=0.5/rho_l=1.0 over a field that has drifted to 0.55/0.91.

    An equilibrated droplet relaxes away from the prescribed coexistence
    densities, so the config midpoint (0.75) is not the field's mid-interface
    contour (0.73) and the config contrast (0.5) is not its buoyancy contrast
    (0.36).
    """
    rho = np.full((40, 20, 1, 1, 1), 0.55)
    rho[10:30, 3:8, 0, 0, 0] = 0.91
    npz_path = tmp_path / "init_state.npz"
    np.savez(npz_path, rho=rho)
    return _mp_config(init_type="init_from_file", init_dir=str(npz_path), initialisation={}, **kwargs)


def test_load_init_field_measures_the_threshold_from_the_field(tmp_path):
    cfg = _drifted_field_config(tmp_path)

    field = load_init_field(cfg)

    assert field is not None
    assert field.rho_min == pytest.approx(0.55)
    assert field.rho_max == pytest.approx(0.91)
    assert field.rho_mean == pytest.approx(0.73)  # not the config's 0.75
    assert field.drho == pytest.approx(0.36)  # not the config's 0.5


def test_load_init_field_returns_none_for_a_non_finite_field(tmp_path):
    rho = np.full((8, 8, 1, 1, 1), 0.5)
    rho[0, 0, 0, 0, 0] = np.nan
    npz_path = tmp_path / "init_state.npz"
    np.savez(npz_path, rho=rho)
    cfg = _mp_config(init_type="init_from_file", init_dir=str(npz_path), initialisation={})

    assert load_init_field(cfg) is None


def test_bond_number_uses_the_measured_delta_rho(tmp_path):
    """Bo scales with the measured contrast; gamma keeps the prescribed one.

    The closed form gamma = 2/3(kappa/W)(rho_l-rho_v)^2 is derived for the
    prescribed double-well and is recomputed from the same prescribed values in
    droplet_metrics/_scales.py, so measuring it there would diverge the two.
    """
    cfg = _drifted_field_config(tmp_path)

    numbers = compute_dimensionless_numbers(cfg)

    gamma = (2.0 / 3.0) * (0.02 / 2) * (0.5**2)  # prescribed drho, unchanged
    length = math.sqrt(20.0 * 5.0)  # the 100-cell inclusion
    expected_bo = (0.36 * length**2 * 1e-6) / gamma  # measured drho
    assert numbers.get("bo") == pytest.approx(expected_bo)


def test_overview_reports_measured_density_provenance(tmp_path):
    cfg = _drifted_field_config(tmp_path)

    text = build_overview(cfg)

    assert "rho_min / rho_max:" in text
    assert "[measured, init NPZ]" in text
    assert "measured, rho_max-rho_min" in text
    assert "Δρ measured" in text  # tag carried onto the Bo/Ar/Re rows


def test_overview_reports_config_delta_rho_without_a_field():
    cfg = _mp_config(initialisation={"centres": [[0.5, 0.1]], "radii": [0.4]})

    text = build_overview(cfg)

    assert "config, rho_l-rho_v" in text
    assert "rho_min / rho_max:" not in text


def test_resolve_buoyancy_delta_rho_falls_back_to_config_without_a_file(tmp_path):
    cfg = _mp_config(init_type="init_from_file", init_dir=str(tmp_path / "missing.npz"), initialisation={})

    assert _resolve_buoyancy_delta_rho(cfg) == (pytest.approx(0.5), "config")


def test_inclusion_mask_matches_the_counted_area():
    """The plot and the number are the same predicate, so they cannot disagree."""
    rho = np.full((40, 20, 1, 1, 1), 0.5)
    rho[10:30, 3:8, 0, 0, 0] = 1.0

    mask = inclusion_mask_from_rho(rho, rho_mean=0.75)

    assert mask is not None
    assert mask.shape == (40, 20)
    assert np.count_nonzero(mask) == _inclusion_area_from_rho(rho, rho_mean=0.75)


def test_inclusion_mask_selects_the_bubble_not_its_ambient():
    rho = np.full((40, 20, 1, 1, 1), 1.0)
    rho[10:30, 3:8, 0, 0, 0] = 0.5

    mask = inclusion_mask_from_rho(rho, rho_mean=0.75)

    assert mask is not None
    assert np.count_nonzero(mask) == 100
    assert bool(mask[15, 5])  # the bubble, not the surrounding liquid


def test_inclusion_mask_returns_none_for_a_single_phase_field():
    rho = np.full((40, 20, 1, 1, 1), 0.5)
    assert inclusion_mask_from_rho(rho, rho_mean=0.75) is None


def test_overview_reports_the_maxwell_pair_for_carnahan_starling():
    cfg = _mp_config(
        multiphase={
            "eos": "carnahan-starling",
            "rho_l": 12.18,
            "rho_v": 0.015,
            "a_eos": 0.00031459670905604266,
            "b_eos": 0.1490857142857143,
            "r_eos": 1.0,
            "t_eos": 0.00039808421247983624,
        },
    )

    text = build_overview(cfg)

    assert "Maxwell coexistence:" in text
    assert "rho_v = 0.0168045, rho_l = 12.1833" in text


def test_overview_has_no_maxwell_row_for_double_well():
    assert "Maxwell coexistence:" not in build_overview(_mp_config())
