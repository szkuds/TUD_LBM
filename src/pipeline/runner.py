"""Functional ``lax.scan``-based simulation runner for TUD-LBM.

Provides :func:`run` — a thin wrapper around ``jax.lax.scan`` that
replaces the Python ``for``-loop in the legacy time stepper.

Two execution modes are supported:

**In-memory trajectory** (default)
    ``lax.scan`` returns the full trajectory; snapshots are selected
    after the scan completes via *save_interval*.  Simple but
    memory-heavy for long runs.

**Streaming I/O** (when *io_handler* is supplied)
    Uses ``jax.debug.callback`` to write snapshots to disk at the
    requested *save_interval*.  Device memory stays constant because
    no trajectory is accumulated.  The returned *trajectory* is
    ``None``.

.. note::

   Host callbacks are non-differentiable.  The streaming I/O path
   is intended for forward simulations only.  If you need gradients
   through the time loop, use the in-memory trajectory mode.

Usage::

    from setup.simulation_setup import build_setup
    from runner.run import run, init_state

    # In-memory (short runs / debugging)
    setup = build_setup(config)
    state = init_state(setup)
    final, trajectory = run(setup, state, nt=1000)

    # Streaming to disk (production)
    from util.simulation_io import SimulationIO
    simulation_io = SimulationIO(base_dir=config.results_dir,
                      config=config.to_dict(),
                      simulation_name=config.simulation_name)
    final, _ = run(setup, state, nt=config.nt,
                   save_interval=config.save_interval,
                   io_handler=simulation_io)
"""

from __future__ import annotations
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING
import jax
import jax.numpy as jnp
import src.config.config_overview as _flags
from src.config.run_config import SNAPSHOT_PREFIX
from src.pipeline.state.state import State
from src.pipeline.step import equilibrium_populations
from src.pipeline.step import observe
from src.pipeline.step import step

if TYPE_CHECKING:
    from collections.abc import Callable
    from src.config import SimulationConfig
    from src.pipeline.setup import SimulationSetup
    from src.protocols import ExtStopHook
    from src.simulation_io import SimulationIO


# ── State initialisation ─────────────────────────────────────────────


def _t_from_snapshot(config: SimulationConfig) -> jnp.ndarray:
    """Infer the starting timestep from an ``init_from_file`` snapshot name.

    Expected filename format is ``timestep_{N}.npz``. Any non-conforming
    name, parse failure, or non-file-based init type falls back to ``0``.
    """
    if config.init_type != "init_from_file" or config.init_dir is None:
        return jnp.array(0)

    stem = Path(config.init_dir).stem
    if not stem.startswith(SNAPSHOT_PREFIX):
        return jnp.array(0)

    step_str = stem.removeprefix(SNAPSHOT_PREFIX)
    if not step_str.isdigit():
        return jnp.array(0)

    return jnp.array(int(step_str))


def init_state(
    setup: SimulationSetup,
    *,
    f: jnp.ndarray | None = None,
    init_kwargs: dict | None = None,
) -> State:
    """Create an initial :class:`State` for the given setup.

    If *f* is not supplied, the initial fields ``(rho, u)`` come from
    ``setup.initial_fields_fn``, built at setup time from ``init_type``, and
    the populations are the run's own equilibrium of them
    (:func:`~src.pipeline.step.equilibrium_populations`): the configured
    equilibrium, with the EOS pressure when it carries one. The time comes
    from the init snapshot (or 0) and ``ext`` from the addons' ``init_state``
    slots; nothing else is carried (:func:`~src.pipeline.step.observe`
    derives the rest).

    Args:
        setup: :class:`~setup.simulation_setup.SimulationSetup`.
        f: Optional pre-computed initial distribution function,
           shape ``(nx, ny, nz, q, 1)``.
        init_kwargs: Extra keyword arguments forwarded to the
           initialisation function (e.g. ``density``, ``rho_l``,
           ``rho_v``, ``interface_width``, ``npz_path``).

    Returns:
        A :class:`State` ready to be passed to :func:`run`.
    """
    # Each addon's substate, keyed by its name; the keys stay fixed for the whole scan.
    # Built first: the populations' pressure reads the stencils, which take the ghost fill.
    ext = {name: c.init_state(setup) for name, c in setup.addons if c.init_state is not None}
    if f is None:
        f = equilibrium_populations(setup, setup.initial_fields_fn(init_kwargs), ext)
    return State(f=f, t=_t_from_snapshot(setup.config), ext=ext)


# ── Scan body ────────────────────────────────────────────────────────


def _make_scan_body(
    step_fn: Callable[[State], State],
    do_stab: Callable[[State, jnp.ndarray], None] | None = None,
    do_save: Callable[[State, jnp.ndarray], None] | None = None,
    *,
    collect: bool,
) -> Callable[[State, jnp.ndarray], tuple[State, State | None]]:
    """Build the ``lax.scan`` body that advances the simulation one step.

    Extracted from :func:`run` so that callers which need the body on its own
    — ``tud-lbm benchmark`` compiles it to time compilation separately from
    execution — get the identical wiring rather than a divergent copy.

    Args:
        step_fn: Unary ``state -> state`` time-step function.  :func:`run`
            passes ``partial(step, setup)``.
        do_stab: Optional stability-diagnostics callback.
        do_save: Optional snapshot callback (streaming I/O mode).
        collect: Whether to emit the new state as the scan's per-step output.
            ``True`` stacks a full trajectory; ``False`` yields ``None`` and
            keeps device memory constant.

    Returns:
        A ``(state, _t) -> (state, ys)`` callable suitable for ``lax.scan``.
    """

    def scan_body(state: State, _t: jnp.ndarray) -> tuple[State, State | None]:
        new_state = step_fn(state)
        if do_stab is not None:
            do_stab(new_state, new_state.t)
        if do_save is not None:
            do_save(new_state, new_state.t)
        return new_state, (new_state if collect else None)

    return scan_body


# ── Early stop ───────────────────────────────────────────────────────


def _run_until_stop(
    body: Callable[[State, jnp.ndarray], tuple[State, State | None]],
    stop_fn: ExtStopHook,
    initial_state: State,
    nt: int,
) -> State:
    """Advance with *body* for at most *nt* steps, ending before the first step at which *stop_fn* is true.

    A ``lax.while_loop`` rather than a scan: the loop ends on the device, so no step
    and no snapshot is spent after the stop. The state the stop fired on was saved by
    the step that produced it, if that step was a save step; the caller saves the
    final state either way.
    """

    def cond(carry: tuple[State, jnp.ndarray]) -> jnp.ndarray:
        state, i = carry
        return (i < nt) & ~stop_fn(state.ext)

    def advance(carry: tuple[State, jnp.ndarray]) -> tuple[State, jnp.ndarray]:
        state, i = carry
        new_state, _ = body(state, i)
        return new_state, i + 1

    final_state, _ = jax.jit(lambda s: jax.lax.while_loop(cond, advance, (s, jnp.array(0))))(initial_state)
    return final_state


def _step_unless_stopped(setup: SimulationSetup, stop_fn: ExtStopHook, state: State) -> State:
    """One step, or *state* unchanged once *stop_fn* is true (in-memory mode)."""
    return jax.lax.cond(stop_fn(state.ext), lambda s: s, partial(step, setup), state)


# ── Functional run ───────────────────────────────────────────────────


def run(
    setup: SimulationSetup,
    initial_state: State,
    nt: int | None = None,
    save_interval: int = 1,
    io_handler: SimulationIO | None = None,
    skip_interval: int = 0,
    save_fields: tuple[str, ...] | None = None,
) -> tuple[State, State | None]:
    """Run *nt* steps via ``jax.lax.scan``, or fewer when an addon's stop hook fires.

    With ``setup.stop_fn`` (an addon fills the ``stop`` slot, e.g. ``[wetting]
    stop_edge_distance``) the run ends before the first step at which it is true.
    In streaming mode that is a ``lax.while_loop`` and the returned state's ``t``
    shows where it ended; in-memory mode keeps the trajectory's length and repeats
    the stopped state.

    Args:
        setup: :class:`~setup.simulation_setup.SimulationSetup`.
        initial_state: Starting :class:`~state.state.State`.
        nt: Number of time steps.  Defaults to ``setup.config.nt``.
        save_interval: Snapshot frequency (default: 1 = every step).
        io_handler: Optional :class:`~util.simulation_io.SimulationIO`.  When
            supplied, snapshots are streamed to disk via host callbacks
            and the returned *trajectory* is ``None``.
        skip_interval: Absolute simulation-time threshold; steps with
            ``state.t <= skip_interval`` are not saved.  For a fresh
            run this equals the number of initial steps to skip.  For
            a resumed ``init_from_file`` run, compare against the
            *absolute* timestep, not the number of new steps
            (only used with *io_handler*).
        save_fields: Subset of field names to write, e.g.
            ``("rho", "u")``.  ``None`` means all fields.
            Only used with *io_handler*.

    Returns:
        ``(final_state, trajectory)``

        * **No io_handler** — *trajectory* is a :class:`State` pytree
          with a leading axis of length *nt* (or *nt / save_interval*).
        * **With io_handler** — *trajectory* is ``None``; data has been
          written to ``io_handler.data_dir``.
    """
    if nt is None:
        nt = setup.config.nt

    # ── Stability diagnostics (--debug-stability) ────────────────
    # Flag read as a module attribute at call time; a from-import would
    # freeze the value at import, before the CLI can set it.
    do_stab = None
    if _flags.DEBUG_FLAG_STABILITY:
        from src.simulation_io.analysis.stability import make_stability_callback

        stab_dir = (
            Path(io_handler.run_dir)
            if io_handler is not None
            else Path(setup.config.results_dir).expanduser() / "stability_debug"
        )
        do_stab = make_stability_callback(
            stab_dir,
            observe_fn=partial(observe, setup),
            gradient_density=setup.gradient_density,
            mp=setup.multiphase_params,
            log_interval=max(1, int(_flags.DEBUG_STABILITY_INTERVAL)),
            vapor_frac=_flags.STABILITY_VAPOR_FRACTION,
            grad_frac=_flags.STABILITY_GRAD_RHO_FRACTION,
        )

    # ── Streaming I/O mode ───────────────────────────────────────
    if io_handler is not None:
        from src.simulation_io.callbacks import _state_to_numpy
        from src.simulation_io.callbacks import make_save_callback

        do_save = make_save_callback(
            io_handler,
            partial(observe, setup),
            save_interval=save_interval,
            skip_interval=skip_interval,
            save_fields=save_fields,
        )

        scan_body_io = _make_scan_body(partial(step, setup), do_stab=do_stab, do_save=do_save, collect=False)

        if setup.stop_fn is None:
            final_state, _ = jax.lax.scan(jax.jit(scan_body_io), initial_state, jnp.arange(nt))
        else:
            final_state = _run_until_stop(scan_body_io, setup.stop_fn, initial_state, nt)

        final_t = int(final_state.t)
        io_handler.save_data_step(
            final_t,
            _state_to_numpy(final_state, observe(setup, final_state), fields=save_fields, t=final_t),
        )
        return final_state, None

    # ── In-memory trajectory mode ────────────────────────────────
    # A stop holds the state from the step it fires on, so the trajectory keeps its length.
    step_fn = partial(step, setup) if setup.stop_fn is None else partial(_step_unless_stopped, setup, setup.stop_fn)
    scan_body = jax.jit(_make_scan_body(step_fn, do_stab=do_stab, collect=True))

    final_state, trajectory = jax.lax.scan(
        scan_body,
        initial_state,
        jnp.arange(nt),
    )

    if save_interval > 1:
        idx = jnp.arange(0, nt, save_interval)
        trajectory = jax.tree.map(lambda x: x[idx], trajectory)

    return final_state, trajectory
