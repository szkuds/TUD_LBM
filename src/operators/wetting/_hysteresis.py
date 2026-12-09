"""Wetting hysteresis optimisation — pure functions.

All inner optimisation loops use ``optax`` + ``jax.lax.while_loop``
with early convergence exit and are fully jittable.

Design
~~~~~~
``update_wetting_state`` is the top-level entry point.  It:

1. Measures contact angles and contact-line locations from ``rho_t_plus1``.
2. Classifies each side as pinned, advancing or receding (:func:`_side_regime`).
   A moving side is *latched*: it stays moving while its angle is within
   ``latch_gap`` of its bound and its line keeps passing its anchor.
3. Builds per-side objectives (CLL-pin or CA-bound, selected via
   ``jnp.where``).
4. Runs **two** sequential ``jax.lax.while_loop`` optimisations —
   left, then right — masking the other side's parameters.
5. Returns an updated :class:`WettingState` — no mutation.

The objective performs a single LBM step with trial wetting parameters so that
``jax.value_and_grad`` can differentiate through it. The knob that is not
active on a side is snapped to neutral whenever the side is pinned or changes
regime; that is what keeps the optimiser bounded.

Angle convention
~~~~~~~~~~~~~~~~
``compute_contact_angle`` reports the angle through the **dispersed**
phase — the liquid for a droplet, the vapour for a bubble — so the
``ca_advancing`` / ``ca_receding`` window is in those terms too. For a
droplet that is the usual liquid angle and nothing changes. For a bubble
it is the vapour angle, and because vapour advancing is liquid receding,
a window meant as liquid ``[rec, adv]`` becomes ``[180 - adv, 180 - rec]``
here. :func:`_side_regime` works in the same dispersed frame.

``phi`` and ``d_rho``, by contrast, are **liquid-frame** knobs and are
topology-independent: ``phi`` inflates the ghost-row density so the wall
looks more liquid, ``d_rho`` deflates it. Mapping a dispersed-frame angle
error onto them therefore flips with topology, and :func:`_phi_is_active`
is where that translation happens — the two contact-angle branches invert
for a bubble, the two contact-line-pinning branches do not (see its
docstring). A moving side within ``latch_gap`` of its bound keeps the knob
it has (:func:`_held_phi_is_active`).
"""

from __future__ import annotations
from typing import TYPE_CHECKING
from typing import NamedTuple
import jax
import jax.numpy as jnp
import optax
from src.config.wetting import ContactLine
from src.config.wetting import KnobLimits
from src.config.wetting import chemical_step_regions
from src.config.wetting import wetting_knob_limits
from src.config.wetting import wetting_rho_mean
from src.operators.wetting._contact_angle import compute_contact_angle
from src.operators.wetting._contact_line import compute_contact_line_location
from src.operators.wetting._contact_line import wall_row_crossings
from src.operators.wetting._interface_crossings import detect_bubble
from src.operators.wetting._params import WettingParams
from src.simulation_io.analysis import wetting_debug

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Mapping
    from src.config.boundary import Edge
    from src.operators.wetting._params import WettingState
    from src.pipeline.setup import SimulationSetup


# ── Helpers ──────────────────────────────────────────────────────────

# Neutral values — the inactive parameter is snapped to these when the
# directional split is applied.
_PHI_NEUTRAL: jnp.ndarray = jnp.array(1.0)
_D_RHO_NEUTRAL: jnp.ndarray = jnp.array(0.0)

# Tolerance for "phi is still sitting on its clamp floor". `_clamp_params`
# pins phi at exactly `_PHI_NEUTRAL`, so a strict `<` comparison is
# unreachable and the d_rho fallback below it would never fire.
_PHI_FLOOR_EPS: float = 1e-6

# Regime codes, as reported to the ``--debug-wetting`` trace.
REGIME_PINNED = 0
REGIME_ADVANCING = 1
REGIME_RECEDING = 2
REGIME_SATURATED = 3


class _Regime(NamedTuple):
    """One contact line's regime for this step (:func:`_side_regime`).

    Attributes:
        moving: The side targets a bound and its anchor may follow.
        advancing: That bound is ``ca_adv`` (False with ``moving`` means ``ca_rec``).
        expanding: The dispersed phase has spread past the anchor.
        progressed: The line has passed its anchor the way its regime allows.
        latch: The regime code the state carries to the next step.
        stall: Consecutive steps a latched line has not passed its anchor.
        entered: The regime differs from the one the previous step latched.
    """

    moving: jnp.ndarray
    advancing: jnp.ndarray
    expanding: jnp.ndarray
    progressed: jnp.ndarray
    latch: jnp.ndarray
    stall: jnp.ndarray
    entered: jnp.ndarray


def _side_regime(
    ca: jnp.ndarray,
    cll: jnp.ndarray,
    anchor: jnp.ndarray,
    window: tuple[jnp.ndarray | float, jnp.ndarray | float],
    *,
    side: ContactLine,
    latch: jnp.ndarray,
    stall: jnp.ndarray,
    latch_gap: float,
    stall_steps: int,
) -> _Regime:
    """Classify one contact line: may it move, and in which direction?

    The dispersed phase expanding is the left contact line moving in
    ``-tangential`` and the right one in ``+tangential``, measured against the
    **anchor**, not the previous step.

    *Entering.* Out of window (*window* is ``(ca_adv, ca_rec)``), a side targets
    its exceeded bound unless the line has moved the *wrong* way for that bound:
    contracting above ``ca_adv``, expanding below ``ca_rec``. The two conditions
    are keyed on the direction of motion, not only on the angle, because at a
    chemical step the window can be *inverted* (``ca_rec > ca_adv``) and an angle
    can then exceed both bounds at once: the line advances if it is not
    contracting, and recedes otherwise.

    *Staying.* A side that moved last step (*latch*) keeps moving while its angle
    is within *latch_gap* of that bound, on the window's side of it, and its line
    has passed the anchor within the last *stall_steps* steps. Without the latch a
    released line dropped back into the window on the next step and was pinned
    again: every release lasted one step and the line crept at the rate of that
    pin/release cycle, not at the speed the forces on it set. The anchor only
    follows a line that has passed it, so a latched line that stops or turns back
    makes no progress, stalls out and is pinned where it got to.

    Every other side is pinned.
    """
    ca_adv, ca_rec = window
    expanding, contracting = (cll < anchor, cll > anchor) if side == ContactLine.LEFT else (cll > anchor, cll < anchor)
    stalled = jnp.where(jnp.where(latch == REGIME_ADVANCING, expanding, contracting), 0, stall + 1)
    alive = stalled < stall_steps
    advancing = ((ca > ca_adv) & ~contracting) | ((latch == REGIME_ADVANCING) & (ca > ca_adv - latch_gap) & alive)
    receding = ((ca < ca_rec) & ~expanding) | ((latch == REGIME_RECEDING) & (ca < ca_rec + latch_gap) & alive)
    moving = advancing | receding
    code = jnp.where(moving, jnp.where(advancing, REGIME_ADVANCING, REGIME_RECEDING), REGIME_PINNED)
    entered = code != latch
    return _Regime(
        moving=moving,
        advancing=advancing,
        expanding=expanding,
        progressed=moving & jnp.where(advancing, ~contracting, ~expanding),
        latch=code.astype(latch.dtype),
        stall=jnp.where(moving & ~entered, stalled, 0).astype(stall.dtype),
        entered=entered,
    )


def _regime_code(moving: jnp.ndarray, advancing: jnp.ndarray, saturated: jnp.ndarray) -> jnp.ndarray:
    """Encode a side's regime for the debug trace."""
    code = jnp.where(moving, jnp.where(advancing, REGIME_ADVANCING, REGIME_RECEDING), REGIME_PINNED)
    return jnp.where(saturated, REGIME_SATURATED, code)


class StepSide(NamedTuple):
    """Where one contact line stands relative to a chemical step.

    Attributes:
        on_post: The line is on the post-step region.
        held: The line is Gibbs-pinned at the step (see
            :func:`_get_hysteresis_window_chemical_step`).
        pre_phi: ``phi`` of the pre-step region in this line's band.
        pre_d_rho: ``d_rho`` of the pre-step region in this line's band.
    """

    on_post: jnp.ndarray
    held: jnp.ndarray
    pre_phi: float
    pre_d_rho: float


def _step_saturation(
    step_side: StepSide,
    *,
    ca: jnp.ndarray,
    ca_adv: jnp.ndarray,
    ca_rec: jnp.ndarray,
    moving: jnp.ndarray,
    advancing: jnp.ndarray,
    is_bubble: jnp.ndarray,
    gap: float,
    limits: KnobLimits,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """``(saturated, phi, d_rho)`` for one side at a chemical step.

    A line on the post-step region, or held at the step, whose angle is more than
    *gap* from the bound it is heading for, skips the optimiser and takes the
    wall's full authority toward that bound — the post-step region "starts at the
    bound" rather than being optimised up to it from wherever it was:

    * advancing above ``ca_adv``, or held at the step above the post receding
      angle ``ca_rec`` — the angle must fall, so a more liquid-wetting edge;
    * receding below ``ca_rec`` — the angle must rise, so a less wetting one.

    The knob is chosen from that direction (liquid-frame, hence the bubble flip)
    at its clamp limit. A held line standing on the pre-step side of the edge
    instead takes the pre-step region's configured values: its own band cells are
    pre-step cells, and the pre-step region must keep pushing the liquid away while
    the post-step cells — fixed at their own limit by the applicator — pull.
    Within *gap* of the bound the optimiser takes over.
    """
    receding = moving & ~advancing
    far = (
        (advancing & (ca - ca_adv > gap))
        | (step_side.held & ~moving & (ca - ca_rec > gap))
        | (receding & (ca_rec - ca > gap))
    )
    saturated = (step_side.on_post | step_side.held) & far
    use_phi = (advancing | step_side.held) ^ is_bubble
    phi = jnp.where(use_phi, limits.phi_max, _PHI_NEUTRAL)
    d_rho = jnp.where(use_phi, _D_RHO_NEUTRAL, limits.d_rho_max)
    held_on_pre = step_side.held & ~step_side.on_post
    return (
        saturated,
        jnp.where(held_on_pre, step_side.pre_phi, phi),
        jnp.where(held_on_pre, step_side.pre_d_rho, d_rho),
    )


def _phi_is_active(
    pinned: jnp.ndarray,
    advancing: jnp.ndarray,
    forward_drift: jnp.ndarray,
    is_bubble: jnp.ndarray,
) -> jnp.ndarray:
    """Return True if phi is the active parameter for this side.

    ``phi`` makes the wall *more* liquid-wetting and ``d_rho`` makes it *less*
    — both liquid-frame statements, true for either topology. The selection
    therefore has to be reasoned in the liquid frame, and the measured angle is
    dispersed-frame (see the module docstring), so the two contact-angle
    branches invert for a bubble:

    ==========================  ==================  ==============  ======
    regime                      theta_liq must      wall becomes    knob
    ==========================  ==================  ==============  ======
    advancing, droplet          decrease            more wetting    phi
    advancing, bubble           increase            less wetting    d_rho
    receding, droplet           increase            less wetting    d_rho
    receding, bubble            decrease            more wetting    phi
    pinned, liquid receding     --                  more wetting    phi
    pinned, liquid advancing    --                  less wetting    d_rho
    ==========================  ==================  ==============  ======

    "Pinned" is every side :func:`_side_regime` does not let move. The two
    pinned rows are topology-independent: ``forward_drift`` arrives already in
    the liquid frame, and the knobs are liquid-frame too. Pinning the contact
    line means resisting whichever way the liquid is moving.

    Args:
        pinned: bool scalar — the side is held on its anchor.
        advancing: bool scalar — the side targets ``ca_advancing``. Only read
            when not ``pinned``, where False means it targets ``ca_receding``.
        forward_drift: bool scalar — the **liquid** is advancing over dry wall
            at this contact line (the dispersed phase expanding, flipped for a bubble).
        is_bubble: bool scalar — the phase dispersed at the wall is vapour.

    Returns:
        Boolean JAX scalar; True means phi is active, False means d_rho is active.
    """
    ca_branch = jnp.where(advancing, ~is_bubble, is_bubble)
    return jnp.where(pinned, ~forward_drift, ca_branch)


def _held_phi_is_active(
    phi: jnp.ndarray,
    d_rho: jnp.ndarray,
    *,
    bound: jnp.ndarray,
    is_bubble: jnp.ndarray,
) -> jnp.ndarray:
    """Return True if phi is the active parameter of a moving side *at* its bound.

    A line within ``latch_gap`` of its bound is held there, from both sides, by
    the wall it already has: the knob that is engaged stays the active one, and
    nothing is reset. Only a wall at neutral has to choose, and takes the side of
    neutral the bound lies on: the neutral wall holds 90°, so a bound below 90°
    through the liquid needs ``phi`` and one above it ``d_rho``. The window is in
    the dispersed frame, so a bubble's bound is read as ``180°`` minus it. A knob
    that reaches its floor with the bound unmet hands over to the other one (the
    fallbacks in :func:`_update_wetting_state_impl`).

    :func:`_phi_is_active` keys the knob on the direction the angle has to move
    instead, with the other knob reset. That is right for a line far past its
    bound, and it is what released a bubble pinned at 120° (liquid 60°, a wall at
    ``phi`` ≈ 1.07) onto a neutral wall: the angle fell by more than 1° per step
    toward 90° and the line was pinned again two steps later.
    """
    bound_wets = jnp.where(is_bubble, 180.0 - bound, bound) < 90.0  # noqa: PLR2004 - the neutral wall's angle
    phi_engaged = phi > _PHI_NEUTRAL + _PHI_FLOOR_EPS
    d_rho_engaged = d_rho > _D_RHO_NEUTRAL + _PHI_FLOOR_EPS
    return jnp.where(phi_engaged, True, jnp.where(d_rho_engaged, False, bound_wets))


def _side_hyperparams(
    hysteresis_config: Mapping[str, float],
    urgent: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """``(learning_rate, max_iterations)`` for one side, keyed on its own *urgent* flag.

    Only a side advancing above ``ca_advancing`` is urgent, and takes
    ``learning_rate_above`` / ``max_iterations_above``.
    """
    return (
        jnp.where(urgent, hysteresis_config["learning_rate_above"], hysteresis_config["learning_rate"]),
        jnp.where(urgent, hysteresis_config["max_iterations_above"], hysteresis_config["max_iterations"]),
    )


def _clamp_params(params: WettingParams, limits: KnobLimits) -> WettingParams:
    """Clamp wetting parameters to ``phi`` ∈ [1, phi_max] and ``d_rho`` ∈ [0, d_rho_max].

    The limits come from the config (:func:`~src.config.wetting.wetting_knob_limits`):
    ``1 + 5/W`` and ``1.5 * (rho_l - rho_v)/W``. ``jnp.clip`` has zero gradient at
    the boundaries, so a parameter on a limit gets no further signal that way.
    """
    return WettingParams(
        phi_left=jnp.clip(params.phi_left, 1.0, limits.phi_max),
        phi_right=jnp.clip(params.phi_right, 1.0, limits.phi_max),
        d_rho_left=jnp.clip(params.d_rho_left, 0.0, limits.d_rho_max),
        d_rho_right=jnp.clip(params.d_rho_right, 0.0, limits.d_rho_max),
    )


def _huber(err: jnp.ndarray, delta: float) -> jnp.ndarray:
    return jnp.where(err < delta, 0.5 * err**2, delta * (err - 0.5 * delta))


def _cost_cll(cll_target: jnp.ndarray, cll_current: jnp.ndarray) -> jnp.ndarray:
    """Huber loss for CLL pinning — smooth gradient near zero, linear elsewhere."""
    return _huber(jnp.abs(cll_target - cll_current), 0.5)


def _cost_ca(ca_target: jnp.ndarray, ca_current: jnp.ndarray) -> jnp.ndarray:
    """Huber loss (degrees) for CA targeting."""
    return _huber(jnp.abs(ca_target - ca_current), 5.0)


def _cost_above(ca_adv: jnp.ndarray, ca_current: jnp.ndarray) -> jnp.ndarray:
    """One-sided Huber loss that penalises only CA values above ca_adv."""
    return _huber(jnp.maximum(ca_current - ca_adv, 0.0), 5.0)


def _cost_below(ca_rec: jnp.ndarray, ca_current: jnp.ndarray) -> jnp.ndarray:
    """One-sided Huber loss that penalises only CA values below ca_rec."""
    return _huber(jnp.maximum(ca_rec - ca_current, 0.0), 5.0)


def _side_cost(
    ca: jnp.ndarray,
    cll: jnp.ndarray,
    *,
    anchor: jnp.ndarray,
    moving: jnp.ndarray,
    advancing: jnp.ndarray,
    ca_adv: jnp.ndarray,
    ca_rec: jnp.ndarray,
) -> jnp.ndarray:
    """Objective of one side: its bound when moving, else its pin inside the window.

    A moving side targets its bound from both sides: a latched line is at its
    advancing or receding angle, not merely not past it. A pinned side holds its
    contact line *and* keeps its angle within ``[ca_rec, ca_adv]``: no line can
    stay pinned above its advancing angle. The
    window terms are zero in window, so they only act on a side pinned because
    its line moved the wrong way for the bound it has exceeded, and there they
    ask for the same knob as the pin.
    """
    window_cost = _cost_above(ca_adv, ca) + _cost_below(ca_rec, ca)
    bound_cost = _cost_ca(jnp.where(advancing, ca_adv, ca_rec), ca)
    return jnp.where(moving, bound_cost, _cost_cll(anchor, cll) + window_cost)


def _grad_mask(field: str) -> Callable[[WettingParams], WettingParams]:
    """``grads -> grads`` keeping only the gradient of *field* (e.g. ``"phi_left"``)."""

    def mask(g: WettingParams) -> WettingParams:
        return WettingParams(**{name: v if name == field else jnp.zeros_like(v) for name, v in g._asdict().items()})

    return mask


def _with_side(params: WettingParams, side: ContactLine, phi: jnp.ndarray, d_rho: jnp.ndarray) -> WettingParams:
    """*params* with one side's ``phi``/``d_rho`` replaced."""
    return params._replace(**{f"phi_{side}": phi, f"d_rho_{side}": d_rho})


# ── Generic optimisation routine ─────────────────────────────────────


def _optimise_single_param(
    objective_fn: Callable[[WettingParams], jnp.ndarray],
    initial_params: WettingParams,
    grad_mask_fn: Callable[[WettingParams], WettingParams],
    optimiser: optax.GradientTransformation,
    max_iterations: int | jnp.ndarray,
    limits: KnobLimits,
    loss_tol: float = 1e-4,
) -> tuple[WettingParams, jnp.ndarray, jnp.ndarray]:
    """Run an ``optax`` optimisation loop with masked gradients.

    Uses ``jax.lax.while_loop`` with early exit: the loop terminates
    when **either** ``max_iterations`` is reached **or** the loss drops
    below ``loss_tol``, whichever comes first.

    Args:
        objective_fn: ``params → scalar_loss``.
        initial_params: Starting :class:`WettingParams`.
        grad_mask_fn: ``grads → grads`` that zeros out all but the
            target parameter(s).
        optimiser: An ``optax`` optimiser instance.
        max_iterations: Maximum number of inner steps; may be a traced scalar.
        limits: The knobs' clamp limits (see :func:`_clamp_params`).
        loss_tol: Convergence tolerance; the loop exits once the loss
            drops to or below this value.

    Returns:
        ``(final_params, final_loss, iterations)``.  ``iterations`` is what
        the ``--debug-wetting`` trace reports against ``max_iterations``:
        equality there means the loop hit the cap rather than the tolerance.
    """
    opt_state = optimiser.init(initial_params)
    initial_loss = objective_fn(initial_params)

    def cond_fn(carry: tuple) -> jnp.ndarray:
        _params, _opt_state, loss, iteration = carry
        return (iteration < max_iterations) & (loss > loss_tol)

    def body_fn(carry: tuple) -> tuple:
        params, opt_state, _loss, iteration = carry
        loss, grads = jax.value_and_grad(objective_fn)(params)
        updates, new_opt_state = optimiser.update(grad_mask_fn(grads), opt_state, params)
        # optax maps over the params pytree, so the updates keep its WettingParams structure.
        assert isinstance(updates, WettingParams)  # noqa: S101
        stepped = WettingParams(*(p + u for p, u in zip(params, updates, strict=True)))
        return (_clamp_params(stepped, limits), new_opt_state, loss, iteration + 1)

    init_carry = (initial_params, opt_state, initial_loss, jnp.array(0))
    final_params, _opt_state, final_loss, iters = jax.lax.while_loop(cond_fn, body_fn, init_carry)
    return final_params, final_loss, iters


# ── Chemical step ────────────────────────────────────────────────────


def _get_hysteresis_window_chemical_step(
    setup: SimulationSetup, cll: jnp.ndarray, *, side: ContactLine, crossing: jnp.ndarray
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Return ``(ca_advancing, ca_receding, held_at_step)`` for one contact line.

    "Pre" and "post" are the inclusion's start and destination regions
    (:meth:`~src.config.wetting.ChemicalStepRegions.on_post`), so the rules hold for
    either direction of travel. The window is the region's own: the post-step
    window once the line is within ``edge_width`` of the step (on the start side)
    or past it (:meth:`~src.config.wetting.ChemicalStepRegions.reaches_post`), the
    pre-step window otherwise.
    It is stateless. The step itself is expressed through the wall: band cells
    across the step keep their own region's wettability
    (:class:`~src.config.wetting.ChemicalStepRegions`), from the same position on.

    That test reads *crossing*, the line's unprojected wall-row crossing
    (:func:`~src.operators.wetting._contact_line.wall_row_crossings`), because the
    wetting band anchors there. With the projected *cll* the band started to pull a
    third of a cell before the window switched, and the optimiser held the line
    against it. The held-at-step test keeps *cll*: it pins *cll* to the step.

    ``held_at_step`` marks a line at the edge that is receding onto the more
    wetting region: its probes ``edge_width`` either side passes the step,
    with the less wetting region ahead of it (outward: ``-tangential`` for the
    left line, ``+tangential`` for the right). The operator pins it to the step
    position and saturates it toward the post receding angle
    (:func:`_step_saturation`). A line advancing onto the more wetting region is
    never held; it spreads.
    """
    csc = setup.config.chemical_step
    wall = chemical_step_regions(setup.config)
    assert csc is not None  # noqa: S101 - a chemical-step run has the section
    # It also has wetting, so a stepped edge.
    assert wall is not None  # noqa: S101
    delta = wall.edge_width
    ahead, behind = (cll - delta, cll + delta) if side == ContactLine.LEFT else (cll + delta, cll - delta)
    post = wall.reaches_post(crossing)
    ca_adv = jnp.where(post, csc["ca_advancing_post_step"], csc["ca_advancing_pre_step"])
    ca_rec = jnp.where(post, csc["ca_receding_post_step"], csc["ca_receding_pre_step"])
    # Held: the region behind the line (the one it would uncover) is post, the
    # one ahead is pre, and post wets more.
    post_wets_more = csc["ca_receding_post_step"] < csc["ca_advancing_pre_step"]
    held_at_step = wall.on_post(behind) & ~wall.on_post(ahead) & post_wets_more
    return ca_adv, ca_rec, held_at_step


# ── Top-level entry point ────────────────────────────────────────────


class _Side(NamedTuple):
    """One contact line's classification and optimiser settings for this step."""

    line: ContactLine
    index: int
    ca: jnp.ndarray
    cll: jnp.ndarray
    anchor: jnp.ndarray
    pin: jnp.ndarray
    ca_adv: jnp.ndarray
    ca_rec: jnp.ndarray
    moving: jnp.ndarray
    advancing: jnp.ndarray
    regime: _Regime
    at_bound: jnp.ndarray
    phi_active: jnp.ndarray
    max_iter: jnp.ndarray
    optimiser: optax.GradientTransformation
    saturated: jnp.ndarray
    sat_phi: jnp.ndarray
    sat_d_rho: jnp.ndarray


def _update_wetting_state_impl(
    wetting: WettingState,
    rho_t_plus1: jnp.ndarray,
    setup: SimulationSetup,
    trial_step_fn: Callable[[WettingParams], tuple[jnp.ndarray, jnp.ndarray]],
    *,
    windows: tuple[tuple[jnp.ndarray, jnp.ndarray], tuple[jnp.ndarray, jnp.ndarray]],
    measured: tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray],
    pins: tuple[jnp.ndarray, jnp.ndarray] | None = None,
    step_sides: tuple[StepSide, StepSide] | None = None,
    edge: Edge,
    t: jnp.ndarray | None = None,
) -> WettingState:
    """Shared implementation for hysteresis wetting updates.

    ``windows`` is ``((ca_adv, ca_rec) left, (ca_adv, ca_rec) right)``.
    ``pins`` override where a pinned side holds its contact line; by default
    that is its anchor. The chemical-step operator pins a line held at the step
    to the step itself. The anchors still decide which way a line is moving and
    are what the returned state carries.

    ``step_sides`` (chemical-step runs only) lets a side on the post-step region, or
    held at the step, skip the optimiser while its angle is more than
    ``hysteresis["saturation_gap"]`` from its bound (:func:`_step_saturation`).

    ``measured`` is ``(ca_left, ca_right, cll_left, cll_right)`` of
    ``rho_t_plus1`` (:func:`_measure`) at the wall *edge*. ``t`` is used only by
    the ``--debug-wetting`` trace.
    """
    rho_mean, limits = _wetting_constants(setup)
    hc = setup.config.hysteresis
    if hc is None:
        msg = "[hysteresis] is required for hysteresis wetting update"
        raise TypeError(msg)
    loss_tol = float(hc["loss_tol"])
    is_bubble = detect_bubble(rho_t_plus1, rho_mean, edge=edge)

    sides: list[_Side] = []
    for i, line in enumerate(ContactLine):
        ca, cll, anchor = measured[i], measured[2 + i], getattr(wetting, f"cll_{line}")
        ca_adv, ca_rec = windows[i]
        regime = _side_regime(
            ca,
            cll,
            anchor,
            (ca_adv, ca_rec),
            side=line,
            latch=getattr(wetting, f"latch_{line}"),
            stall=getattr(wetting, f"stall_{line}"),
            latch_gap=float(hc["latch_gap"]),
            stall_steps=int(hc["stall_steps"]),
        )
        moving, advancing, expanding = regime.moving, regime.advancing, regime.expanding
        bound = jnp.where(advancing, ca_adv, ca_rec)
        at_bound = moving & (jnp.abs(ca - bound) <= float(hc["latch_gap"]))
        lr, max_iter = _side_hyperparams(hc, advancing)
        if step_sides is None:
            saturated, sat_phi, sat_d_rho = jnp.array(False), _PHI_NEUTRAL, _D_RHO_NEUTRAL
        else:
            saturated, sat_phi, sat_d_rho = _step_saturation(
                step_sides[i],
                ca=ca,
                ca_adv=ca_adv,
                ca_rec=ca_rec,
                moving=moving,
                advancing=advancing,
                is_bubble=is_bubble,
                gap=float(hc["saturation_gap"]),
                limits=limits,
            )
        sides.append(
            _Side(
                line=line,
                index=i,
                ca=ca,
                cll=cll,
                anchor=anchor,
                pin=anchor if pins is None else pins[i],
                ca_adv=ca_adv,
                ca_rec=ca_rec,
                moving=moving,
                advancing=advancing,
                regime=regime,
                at_bound=at_bound,
                phi_active=jnp.where(
                    at_bound,
                    _held_phi_is_active(
                        getattr(wetting, f"phi_{line}"),
                        getattr(wetting, f"d_rho_{line}"),
                        bound=bound,
                        is_bubble=is_bubble,
                    ),
                    _phi_is_active(~moving, advancing, expanding ^ is_bubble, is_bubble),
                ),
                max_iter=max_iter,
                # One optimiser per side: the learning rate is keyed on that
                # side's own urgency flag, so a pinned side is not dragged along.
                optimiser=optax.adam(lr),
                saturated=saturated,
                sat_phi=sat_phi,
                sat_d_rho=sat_d_rho,
            )
        )

    def objective(s: _Side) -> Callable[[WettingParams], jnp.ndarray]:
        def fn(p: WettingParams) -> jnp.ndarray:
            _, rho_out = trial_step_fn(p)
            ca_lr = compute_contact_angle(rho_out, rho_mean, edge=edge)
            cll_lr = compute_contact_line_location(rho_out, *ca_lr, rho_mean, edge=edge)
            return _side_cost(
                ca_lr[s.index],
                cll_lr[s.index],
                anchor=s.pin,
                moving=s.moving,
                advancing=s.advancing,
                ca_adv=s.ca_adv,
                ca_rec=s.ca_rec,
            )

        return fn

    def optimise(s: _Side, knob: str) -> Callable[[WettingParams], tuple[WettingParams, jnp.ndarray, jnp.ndarray]]:
        return lambda p: _optimise_single_param(
            objective(s), p, _grad_mask(f"{knob}_{s.line}"), s.optimiser, s.max_iter, limits, loss_tol
        )

    def skip(s: _Side) -> Callable[[WettingParams], tuple[WettingParams, jnp.ndarray, jnp.ndarray]]:
        # Reports zero loss and zero iterations, so the d_rho fallback below —
        # gated on loss > loss_tol — never runs on a saturated side.
        zero_iters = jnp.zeros((), dtype=jnp.array(0).dtype)
        return lambda p: (_with_side(p, s.line, s.sat_phi, s.sat_d_rho), jnp.zeros(()), zero_iters)

    # Start from the stored knobs, the inactive one of each side snapped to
    # neutral. A moving side at its bound keeps both: it continues with the wall
    # it has, and the other knob is neutral or what a fallback below set.
    params = wetting_params(wetting)
    for s in sides:
        keep = s.at_bound
        params = _with_side(
            params,
            s.line,
            jnp.where(s.phi_active | keep, getattr(params, f"phi_{s.line}"), _PHI_NEUTRAL),
            jnp.where(s.phi_active & ~keep, _D_RHO_NEUTRAL, getattr(params, f"d_rho_{s.line}")),
        )

    def optimise_active(s: _Side) -> Callable[[WettingParams], tuple[WettingParams, jnp.ndarray, jnp.ndarray]]:
        return lambda p: jax.lax.cond(s.phi_active, optimise(s, "phi"), optimise(s, "d_rho"), p)

    losses, iters = [], []
    for s in sides:
        params, loss, n = jax.lax.cond(s.saturated, skip(s), optimise_active(s), params)
        losses.append(loss)
        iters.append(n)

    # Fallback: if the phi path was selected but phi saturated back at its
    # clamp floor without converging, phi was the wrong knob for this side —
    # `jnp.clip` has zero gradient there. Retry with d_rho, warm-started from
    # the stored value. The `loss > loss_tol` conjunct keeps it from firing on a
    # side whose phi legitimately converged at ~1.0. Both branches carry the
    # iteration count for the `--debug-wetting` row; zero means none ran.
    iters_fallback = []
    for s in sides:

        def fallback(p: WettingParams, s: _Side = s) -> tuple[WettingParams, jnp.ndarray]:
            start = _with_side(p, s.line, _PHI_NEUTRAL, getattr(wetting, f"d_rho_{s.line}"))
            params_fb, _loss_fb, iters_fb = optimise(s, "d_rho")(start)
            return params_fb, iters_fb

        def fallback_phi(p: WettingParams, s: _Side = s) -> tuple[WettingParams, jnp.ndarray]:
            params_fb, _loss_fb, iters_fb = optimise(s, "phi")(p)
            return params_fb, iters_fb

        unconverged = losses[s.index] > loss_tol
        on_floor = getattr(params, f"phi_{s.line}") <= _PHI_NEUTRAL + _PHI_FLOOR_EPS
        params, n_fb = jax.lax.cond(
            s.phi_active & on_floor & unconverged,
            fallback,
            lambda p: (p, jnp.zeros_like(iters[0])),
            params,
        )
        # The mirror, for a moving side at its bound only: there the bound is held
        # from both sides, so d_rho on its floor with the bound unmet means the
        # wall has to pass neutral.
        d_rho_on_floor = getattr(params, f"d_rho_{s.line}") <= _D_RHO_NEUTRAL + _PHI_FLOOR_EPS
        params, n_fb_phi = jax.lax.cond(
            s.at_bound & ~s.saturated & ~s.phi_active & d_rho_on_floor & unconverged,
            fallback_phi,
            lambda p: (p, jnp.zeros_like(iters[0])),
            params,
        )
        iters_fallback.append(n_fb + n_fb_phi)

    final_params = params

    # Guarded because building the samples is not free — each objective call
    # costs a full trial step. `log_sides` only calls this thunk on a logged step.
    def _debug_sides() -> tuple[wetting_debug.SideDebugSample, wetting_debug.SideDebugSample]:
        left, right = (
            wetting_debug.SideDebugSample(
                ca=s.ca,
                ca_adv=jnp.asarray(s.ca_adv),
                ca_rec=jnp.asarray(s.ca_rec),
                cll=s.cll,
                regime=_regime_code(s.moving, s.advancing, s.saturated),
                phi=getattr(final_params, f"phi_{s.line}"),
                d_rho=getattr(final_params, f"d_rho_{s.line}"),
                phi_active=s.phi_active,
                loss=objective(s)(final_params),
                iters=iters[s.index],
                iters_cap=jnp.asarray(s.max_iter),
                iters_fallback=iters_fallback[s.index],
            )
            for s in sides
        )
        return left, right

    if wetting_debug.enabled():
        wetting_debug.log_sides(_debug_sides, phi_neutral=_PHI_NEUTRAL, t=t)

    return wetting._replace(
        **final_params._asdict(),
        ca_left=sides[0].ca,
        ca_right=sides[1].ca,
        cll_left=jnp.where(sides[0].regime.progressed, sides[0].cll, sides[0].anchor),
        cll_right=jnp.where(sides[1].regime.progressed, sides[1].cll, sides[1].anchor),
        latch_left=sides[0].regime.latch,
        latch_right=sides[1].regime.latch,
        stall_left=sides[0].regime.stall,
        stall_right=sides[1].regime.stall,
    )


def wetting_params(wetting: WettingState) -> WettingParams:
    """The four wetting knobs carried in *wetting*."""
    return WettingParams(**{name: getattr(wetting, name) for name in WettingParams._fields})


def _wetting_constants(setup: SimulationSetup) -> tuple[jnp.ndarray, KnobLimits]:
    """``(rho_mean, knob limits)`` of a hysteresis run."""
    rho_mean = wetting_rho_mean(setup.config)
    limits = wetting_knob_limits(setup.config)
    assert rho_mean is not None  # noqa: S101 - SimulationConfig rejects wetting on a single-phase run
    assert limits is not None  # noqa: S101 - as above: two phases
    return jnp.array(rho_mean), limits


def _measure(
    rho: jnp.ndarray, setup: SimulationSetup, edge: Edge
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """``(ca_left, ca_right, cll_left, cll_right)`` of *rho* at the wetting edge *edge*."""
    rho_mean, _limits = _wetting_constants(setup)
    ca_left, ca_right = compute_contact_angle(rho, rho_mean, edge=edge)
    cll_left, cll_right = compute_contact_line_location(rho, ca_left, ca_right, rho_mean, edge=edge)
    return ca_left, ca_right, cll_left, cll_right


def update_wetting_state(
    wetting: WettingState,
    rho_t_plus1: jnp.ndarray,
    setup: SimulationSetup,
    *,
    trial_step_fn: Callable[[WettingParams], tuple[jnp.ndarray, jnp.ndarray]],
    edge: Edge,
    t: jnp.ndarray | None = None,
) -> WettingState:
    """Pure JAX update of wetting / hysteresis parameters.

    Each side (left and right) is optimised **independently** in its
    own ``jax.lax.while_loop``, masking out the other side's parameters.
    A side is pinned to its anchor unless its angle has left the global
    ``[ca_receding, ca_advancing]`` window *and* its contact line is not moving
    the wrong way for that bound (see :func:`_side_regime`); a moving side
    targets its bound.

    Args:
        wetting: Current :class:`WettingState`.
        rho_t_plus1: Density field, shape ``(nx, ny, nz, 1, 1)``.
        setup: :class:`~setup.simulation_setup.SimulationSetup` (closed-over, not traced).
        trial_step_fn: ``(WettingParams) → (f_out, rho_out)``, the trial steps of
            the kernel with candidate wall parameters.
        edge: The wall the contact angles are measured at.
        t: Current timestep, for the ``--debug-wetting`` trace. Physics-inert.

    Returns:
        Updated :class:`WettingState`.
    """
    if setup.config.hysteresis is None:
        msg = "[hysteresis] is required for wetting state update"
        raise TypeError(msg)
    hc = setup.config.hysteresis
    window = (hc["ca_advancing"], hc["ca_receding"])
    return _update_wetting_state_impl(
        wetting,
        rho_t_plus1,
        setup,
        trial_step_fn,
        windows=(window, window),
        measured=_measure(rho_t_plus1, setup, edge),
        edge=edge,
        t=t,
    )


def update_wetting_state_chemical_step(
    wetting: WettingState,
    rho_t_plus1: jnp.ndarray,
    setup: SimulationSetup,
    *,
    trial_step_fn: Callable[[WettingParams], tuple[jnp.ndarray, jnp.ndarray]],
    edge: Edge,
    t: jnp.ndarray | None = None,
) -> WettingState:
    """Hysteresis update where CA targets are determined per-side by chemical step position.

    Identical to :func:`update_wetting_state` except each side's
    ``(ca_advancing, ca_receding)`` is read from the regions either side of
    that contact line (:func:`_get_hysteresis_window_chemical_step`), and a
    line held at the step is pinned to the step itself rather than to its
    anchor: the trailing line of a droplet pulled over the step stays on the
    edge while the droplet stretches, until its angle falls to the post-step
    receding angle.
    """
    measured = _measure(rho_t_plus1, setup, edge)
    crossings = wall_row_crossings(rho_t_plus1, _wetting_constants(setup)[0], edge=edge)
    wall = chemical_step_regions(setup.config)
    assert wall is not None  # noqa: S101 - a chemical-step run has a wetting config and a step
    windows, pins, step_sides = [], [], []
    for i, line in enumerate(ContactLine):
        cll = measured[2 + i]
        ca_adv, ca_rec, held = _get_hysteresis_window_chemical_step(setup, cll, side=line, crossing=crossings[i])
        windows.append((ca_adv, ca_rec))
        pins.append(jnp.where(held, wall.hold_x, getattr(wetting, f"cll_{line}")))
        step_sides.append(
            StepSide(wall.on_post(cll), held, getattr(wall, f"pre_phi_{line}"), getattr(wall, f"pre_d_rho_{line}"))
        )
    return _update_wetting_state_impl(
        wetting,
        rho_t_plus1,
        setup,
        trial_step_fn,
        windows=(windows[0], windows[1]),
        measured=measured,
        pins=(pins[0], pins[1]),
        step_sides=(step_sides[0], step_sides[1]),
        edge=edge,
        t=t,
    )
