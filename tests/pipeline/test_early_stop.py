"""The ``stop`` slot: an addon ends a run early, and ``[wetting] stop_edge_distance`` fills it.

A counting addon (its ``post_step`` adds one to ``ext["count"]``, its ``stop`` fires at a
threshold) drives the runner, so the step at which the run ends is known exactly.
"""

from __future__ import annotations
from pathlib import Path
from typing import TYPE_CHECKING
from typing import Any
from typing import NamedTuple
import jax.numpy as jnp
import pytest
from src.addons import _wetting
from src.addons.hooks import Hooks
from src.addons.hooks import compose_stop
from src.config.simulation_config import SimulationConfig
from src.config.wetting import stop_edge_distance
from src.operators.wetting._params import WettingState
from src.pipeline.runner import init_state
from src.pipeline.runner import run
from src.pipeline.setup import build_setup

if TYPE_CHECKING:
    from src.pipeline.state.state import State

_MULTIPHASE: dict[str, Any] = {
    "multiphase": {"eos": "double-well", "kappa": 0.017, "rho_l": 1.0, "rho_v": 0.5, "interface_width": 4},
    "grid_shape": (32, 24),
    "tau": 0.99,
    "nt": 3,
    "boundary_conditions": {"bottom": "wetting"},
}
_NEUTRAL = {"phi_left": 1.0, "phi_right": 1.0, "d_rho_left": 0.0, "d_rho_right": 0.0}


class Counter(NamedTuple):
    """The counting addon's substate (a substate is a NamedTuple, so snapshots can flatten it)."""

    count: jnp.ndarray


def _count_post_step(setup, prev, new: State) -> State:
    return new._replace(ext=new.ext | {"count": Counter(new.ext["count"].count + 1)})


def _counting_setup(threshold: int):
    """A single-phase setup whose only addon counts steps and stops at *threshold*."""
    hooks = Hooks(post_step=_count_post_step, stop=lambda counter: counter.count >= threshold)
    addons = (("count", hooks),)
    setup = build_setup(SimulationConfig(grid_shape=(8, 8), tau=0.8, nt=20))
    setup = setup._replace(addons=addons, stop_fn=compose_stop(addons))
    state = init_state(setup)._replace(ext={"count": Counter(jnp.array(0))})
    return setup, state


def _io(tmp_path):
    from src.simulation_io import SimulationIO

    return SimulationIO(base_dir=str(tmp_path), output_format="numpy")


def _wetting_state(cll_left: float, cll_right: float) -> WettingState:
    zero = jnp.array(0.0)
    return WettingState(
        phi_left=zero,
        phi_right=zero,
        d_rho_left=zero,
        d_rho_right=zero,
        ca_left=zero,
        ca_right=zero,
        cll_left=jnp.array(cll_left),
        cll_right=jnp.array(cll_right),
        latch_left=zero,
        latch_right=zero,
        stall_left=zero,
        stall_right=zero,
    )


# ── Merge rule ────────────────────────────────────────────────────────


def test_no_stop_hook_gives_no_stop():
    assert compose_stop((("a", Hooks()), ("b", Hooks()))) is None


def test_stop_hooks_combine_with_or_on_their_own_substates():
    addons = (("a", Hooks(stop=lambda x: x > 1)), ("b", Hooks(stop=lambda x: x > 10)))
    stop = compose_stop(addons)
    assert stop is not None

    assert not bool(stop({"a": 0, "b": 0}))
    assert bool(stop({"a": 2, "b": 0}))
    assert bool(stop({"a": 0, "b": 11}))


# ── Runner ────────────────────────────────────────────────────────────


def test_streaming_run_ends_at_the_step_the_stop_fires(tmp_path):
    setup, state = _counting_setup(threshold=7)
    io = _io(tmp_path)

    final, trajectory = run(setup, state, nt=20, save_interval=2, io_handler=io)

    assert trajectory is None
    assert int(final.t) == 7
    saved = sorted(int(p.stem.split("_")[1]) for p in Path(io.data_dir).glob("*.npz"))
    assert saved == [2, 4, 6, 7]


def test_streaming_run_without_a_stop_takes_all_its_steps(tmp_path):
    setup, state = _counting_setup(threshold=100)

    final, _ = run(setup, state, nt=12, save_interval=4, io_handler=_io(tmp_path))

    assert int(final.t) == 12


def test_a_stop_true_at_the_start_takes_no_step(tmp_path):
    setup, state = _counting_setup(threshold=0)

    final, _ = run(setup, state, nt=5, save_interval=1, io_handler=_io(tmp_path))

    assert int(final.t) == 0


def test_in_memory_run_holds_the_stopped_state():
    setup, state = _counting_setup(threshold=3)

    final, trajectory = run(setup, state, nt=6)

    assert trajectory is not None
    assert int(final.t) == 3
    assert [int(t) for t in trajectory.t] == [1, 2, 3, 3, 3, 3]


# ── [wetting] stop_edge_distance ──────────────────────────────────────


def test_stop_edge_distance_is_none_without_the_key():
    config = SimulationConfig(**_MULTIPHASE, wetting=_NEUTRAL)

    assert stop_edge_distance(config) is None
    hooks = _wetting.build_wetting_addon(config)
    assert hooks is not None
    assert hooks.stop is None


@pytest.mark.parametrize("bad", [0, -3.0, "5", True])
def test_stop_edge_distance_must_be_a_positive_number(bad):
    sections: dict[str, Any] = {**_MULTIPHASE, "wetting": {**_NEUTRAL, "stop_edge_distance": bad}}

    with pytest.raises(ValueError, match="stop_edge_distance"):
        SimulationConfig(**sections)


def test_unknown_wetting_keys_are_still_rejected():
    sections: dict[str, Any] = {**_MULTIPHASE, "wetting": {**_NEUTRAL, "stop_distance": 5}}

    with pytest.raises(ValueError, match="Unknown \\[wetting\\] keys"):
        SimulationConfig(**sections)


@pytest.mark.parametrize(
    ("cll_left", "cll_right", "stops"),
    [
        (10.0, 20.0, False),
        (5.0, 20.0, False),  # exactly at the distance: not yet past it
        (4.9, 20.0, True),
        (10.0, 26.0, False),  # 31 - 5
        (10.0, 26.1, True),
        (float("nan"), 20.0, False),
    ],
)
def test_the_wetting_stop_fires_when_a_line_comes_within_the_distance_of_an_edge_end(cll_left, cll_right, stops):
    config = SimulationConfig(**_MULTIPHASE, wetting={**_NEUTRAL, "stop_edge_distance": 5})
    hooks = _wetting.build_wetting_addon(config)
    assert hooks is not None
    assert hooks.stop is not None

    assert bool(hooks.stop(_wetting_state(cll_left, cll_right))) is stops


def test_the_wetting_stop_reaches_the_setup():
    config = SimulationConfig(**_MULTIPHASE, wetting={**_NEUTRAL, "stop_edge_distance": 5})

    assert build_setup(config).stop_fn is not None
    assert build_setup(SimulationConfig(**_MULTIPHASE, wetting=_NEUTRAL)).stop_fn is None


def test_a_wetting_run_with_a_stop_distance_streams_through_the_while_loop(tmp_path):
    """The real addon under ``lax.while_loop``: a bubble far from the edge ends runs its ``nt`` steps."""
    config = SimulationConfig(
        **_MULTIPHASE,
        wetting={**_NEUTRAL, "stop_edge_distance": 1},
        init_type="multiphase_bubbles",
        initialisation={"centres": [[0.5, 0.0]], "radii": [0.25], "dispersed": "vapour"},
    )
    setup = build_setup(config)

    final, _ = run(setup, init_state(setup), nt=3, save_interval=1, io_handler=_io(tmp_path))

    assert int(final.t) == 3
