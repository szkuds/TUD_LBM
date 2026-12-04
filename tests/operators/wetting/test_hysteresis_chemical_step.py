"""Tests for the chemical-step hysteresis window.

- _get_hysteresis_window_chemical_step: the region's own window — post once a
  line is within ``edge_width`` of the step or past it — and the held-at-step
  flag for a line receding onto the more wetting region
- update_wetting_state_chemical_step: its guard, the logged failure (a receding
  line just past the step stays pinned) and the pin target of a held line
"""

from __future__ import annotations
from types import SimpleNamespace
import jax.numpy as jnp
import pytest
from src.config.boundary import Edge
from src.config.wetting import ChemicalStepRegions
from src.config.wetting import ContactLine
from src.config.wetting import TangentialSide
from src.operators.wetting import _hysteresis as hyst
from src.operators.wetting._hysteresis import _get_hysteresis_window_chemical_step
from src.operators.wetting._hysteresis import update_wetting_state_chemical_step


@pytest.fixture(autouse=True)
def _stepped_wall_from_the_stub(monkeypatch: pytest.MonkeyPatch) -> None:
    """The stub carries its wall directly; it has no sections to resolve one from."""
    monkeypatch.setattr(hyst, "chemical_step_regions", lambda config: config.chemical_step_regions)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

# The failing run's windows: a less wetting pre-step region and a more wetting
# post-step one.
_CHEM_CFG = {
    "chemical_step_location": 0.5,  # step_x = 0.5 * 100 = 50
    "edge_width": 1.0,
    "ca_advancing_pre_step": 120.0,
    "ca_receding_pre_step": 100.0,
    "ca_advancing_post_step": 50.0,
    "ca_receding_post_step": 30.0,
}
_PRE = (120.0, 100.0)
_POST = (50.0, 30.0)


def _step_regions(nx: int = 100, pre_side: TangentialSide = TangentialSide.LOW) -> ChemicalStepRegions:
    return ChemicalStepRegions(
        edge=Edge.BOTTOM,
        step_x=0.5 * nx,
        pre_phi_left=1.0,
        pre_phi_right=1.0,
        pre_d_rho_left=0.07,
        pre_d_rho_right=0.07,
        post_phi=2.0,
        post_d_rho=0.0,
        pre_side=pre_side,
        edge_width=1.0,
    )


def _make_setup(nx: int = 100, pre_side: TangentialSide = TangentialSide.LOW) -> SimpleNamespace:
    config = SimpleNamespace(
        chemical_step=_CHEM_CFG,
        grid_shape=(nx, 50, 1),
        chemical_step_regions=_step_regions(nx, pre_side),
    )
    return SimpleNamespace(config=config)


def _window(setup, cll: float, side: ContactLine) -> tuple[float, float]:
    ca_adv, ca_rec, _held = _get_hysteresis_window_chemical_step(
        setup, jnp.array(cll), side=side, crossing=jnp.array(cll)
    )
    return float(ca_adv), float(ca_rec)


def _held(setup, cll: float, side: ContactLine) -> bool:
    return bool(_get_hysteresis_window_chemical_step(setup, jnp.array(cll), side=side, crossing=jnp.array(cll))[2])


# ---------------------------------------------------------------------------
# _get_hysteresis_window_chemical_step
# ---------------------------------------------------------------------------


class TestGetHysteresisWindowChemicalStep:
    """The surface's own ``(ca_adv, ca_rec)``, and whether the line is held at the step."""

    @pytest.mark.parametrize("side", list(ContactLine))
    def test_away_from_the_step_is_that_surfaces_window(self, side):
        assert _window(_make_setup(), 20.0, side) == _PRE
        assert _window(_make_setup(), 80.0, side) == _POST

    @pytest.mark.parametrize("side", list(ContactLine))
    @pytest.mark.parametrize("cll", [49.0, 49.5, 50.0, 50.8])
    def test_at_the_step_the_window_is_the_post_surfaces(self, cll, side):
        """No Gibbs-widened window: the barrier is the wall split, not the bounds."""
        assert _window(_make_setup(), cll, side) == _POST

    @pytest.mark.parametrize(
        ("cll", "side", "held"),
        [
            (49.5, ContactLine.LEFT, True),  # receding onto the wetting region: held at the step
            (50.5, ContactLine.LEFT, True),
            (49.5, ContactLine.RIGHT, False),  # advancing onto it: free to spread
            (20.0, ContactLine.LEFT, False),
            (80.0, ContactLine.LEFT, False),
        ],
    )
    def test_only_a_line_receding_onto_the_wetting_surface_is_held(self, cll, side, held):
        assert _held(_make_setup(), cll, side) is held

    def test_edge_band_is_edge_width_wide(self):
        setup = _make_setup()
        assert _window(setup, 48.9, ContactLine.LEFT) == _PRE
        assert _window(setup, 49.0, ContactLine.LEFT) == _POST

    @pytest.mark.parametrize(
        ("cll", "side"), [(51.0, ContactLine.LEFT), (50.5, ContactLine.RIGHT), (20.0, ContactLine.RIGHT)]
    )
    def test_a_high_start_mirrors_the_window(self, cll, side):
        """Starting at high x, the post-step region is below the step and the edge band is on the high side."""
        low, high = _make_setup(), _make_setup(pre_side=TangentialSide.HIGH)
        assert _window(high, 99.0 - cll, side) == _window(low, cll, side.other)

    def test_a_high_start_has_its_edge_band_above_the_step(self):
        setup = _make_setup(pre_side=TangentialSide.HIGH)
        assert _window(setup, 50.1, ContactLine.RIGHT) == _PRE  # mirror of 48.9 about the cell face 49.5
        assert _window(setup, 50.0, ContactLine.RIGHT) == _POST  # mirror of 49.0

    @pytest.mark.parametrize(
        ("cll", "side", "held"),
        [
            (49.5, ContactLine.RIGHT, True),  # the trailing line of a bubble rising toward -x
            (48.5, ContactLine.RIGHT, True),
            (49.5, ContactLine.LEFT, False),  # the leading line spreads onto the post-step region
            (80.0, ContactLine.RIGHT, False),
            (20.0, ContactLine.RIGHT, False),
        ],
    )
    def test_a_high_start_holds_its_right_line(self, cll, side, held):
        assert _held(_make_setup(pre_side=TangentialSide.HIGH), cll, side) is held

    def test_different_grid_size_scales_step_x(self):
        """step_x = location * nx, so a different nx moves the edge."""
        setup = _make_setup(nx=200)  # step_x = 100
        assert _window(setup, 80.0, ContactLine.LEFT) == _PRE
        assert _window(setup, 100.0, ContactLine.LEFT) == _POST
        assert _window(setup, 120.0, ContactLine.LEFT) == _POST


# ---------------------------------------------------------------------------
# update_wetting_state_chemical_step
# ---------------------------------------------------------------------------


def test_receding_line_just_past_the_step_stays_pinned(monkeypatch):
    from src.pipeline.state import WettingState

    # [ca_left, ca_right, cll_left, cll_right]; the left line has receded from
    # its anchor at 50.3 to 50.5, just past the step at 50, with CA 99.
    measured = jnp.array([99.0, 45.0, 50.5, 90.0])
    monkeypatch.setattr(hyst, "compute_contact_angle", lambda rho, _mean, edge: (rho[0], rho[1]))
    monkeypatch.setattr(hyst, "compute_contact_line_location", lambda rho, _l, _r, _mean, edge: (rho[2], rho[3]))
    monkeypatch.setattr(hyst, "wall_row_crossings", lambda rho, _mean, edge: (rho[2], rho[3]))
    monkeypatch.setattr(hyst, "detect_bubble", lambda rho, _mean, edge: jnp.array(False))
    setup = SimpleNamespace(
        multiphase_params=SimpleNamespace(rho_l=1.0, rho_v=0.001, interface_width=5),
        config=SimpleNamespace(
            chemical_step=_CHEM_CFG,
            init_type="multiphase_bubbles",
            multiphase={"eos": "double-well", "kappa": 0.01, "rho_l": 1.0, "rho_v": 0.001, "interface_width": 5},
            grid_shape=(100, 50, 1),
            chemical_step_regions=_step_regions(),
            hysteresis={
                "learning_rate": 0.01,
                "learning_rate_above": 0.01,
                "max_iterations": 3,
                "max_iterations_above": 3,
                "loss_tol": 1e-4,
                "saturation_gap": 1.0,
                "latch_gap": 1.0,
                "stall_steps": 5,
            },
        ),
    )
    wetting = WettingState(
        *(jnp.array(v) for v in (1.0, 1.0, 0.0, 0.0, 99.0, 45.0, 50.3, 90.0)),
    )

    out = update_wetting_state_chemical_step(
        wetting,
        measured,
        setup,  # ty: ignore[invalid-argument-type]
        edge=Edge.BOTTOM,
        trial_step_fn=lambda _p: (jnp.array(0.0), measured),
    )

    assert float(out.cll_left) == pytest.approx(50.3)  # anchor held: above 50 but receding, so pinned
    assert float(out.cll_right) == pytest.approx(90.0)  # in its post window [30, 50]: pinned


def test_a_line_held_at_the_step_is_pinned_to_the_step_position(monkeypatch):
    """The trailing line's pin target is the step itself, not where its anchor stopped."""
    from src.pipeline.state import WettingState

    captured = {}

    def fake_impl(wetting, *_args, **kwargs):
        captured.update(kwargs)
        return wetting

    # Left line at 49.6 (held at the step at 50), right line far into the post region.
    measured = (jnp.array(45.0), jnp.array(45.0), jnp.array(49.6), jnp.array(90.0))
    monkeypatch.setattr(hyst, "_measure", lambda _rho, _setup, _edge: measured)
    monkeypatch.setattr(hyst, "_wetting_constants", lambda _setup: (0.5, None))
    monkeypatch.setattr(hyst, "wall_row_crossings", lambda _rho, _mean, edge: measured[2:])
    monkeypatch.setattr(hyst, "_update_wetting_state_impl", fake_impl)
    wetting = WettingState(*(jnp.array(v) for v in (1.0, 1.0, 0.0, 0.0, 45.0, 45.0, 49.6, 90.0)))

    update_wetting_state_chemical_step(
        wetting,
        jnp.zeros(4),
        _make_setup(),  # ty: ignore[invalid-argument-type]
        edge=Edge.BOTTOM,
        trial_step_fn=lambda _p: (jnp.array(0.0), jnp.zeros(4)),
    )

    pin_left, pin_right = captured["pins"]
    assert float(pin_left) == 50.0
    assert float(pin_right) == 90.0  # not at the step: its own anchor


def test_the_window_switches_on_the_wall_row_crossing_not_the_projected_line():
    """The band anchors on the wall-row crossing, so the window's switch reads it too.

    A line whose projected ``cll`` is 1.3 cells before the step while its wall-row
    crossing is 0.9 cells before it takes the post-step window, as its band already
    gives the post-step cells the post-step values.
    """
    setup = _make_setup()
    projected, crossing = jnp.array(48.7), jnp.array(49.1)
    ca_adv, ca_rec, _ = _get_hysteresis_window_chemical_step(
        setup,  # ty: ignore[invalid-argument-type]
        projected,
        side=ContactLine.RIGHT,
        crossing=crossing,
    )
    assert (float(ca_adv), float(ca_rec)) == _POST
