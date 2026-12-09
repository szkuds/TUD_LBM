"""A fixed particle on a liquid-vapour interface: the obstacle no longer freezes a density into the fluid.

Before the half-way obstacle bounce-back and the obstacle fill, the solid cells
streamed their initial (mid-interface) density back into the fluid and the
stencils read it; this case went NaN after ~1700 steps.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from src.config.simulation_config import SimulationConfig
from src.pipeline.runner import init_state
from src.pipeline.setup import build_setup
from src.pipeline.step import observe
from src.pipeline.step import step

RHO_L, RHO_V = 1.0, 0.33


@pytest.mark.slow
def test_particle_on_the_interface_stays_bounded_and_conserves_mass() -> None:
    cfg = SimulationConfig(
        grid_shape=(121, 81, 1),
        tau=0.99,
        nt=3000,
        init_type="multiphase_bubbles",
        multiphase={"eos": "double-well", "kappa": 0.017, "rho_l": RHO_L, "rho_v": RHO_V, "interface_width": 5},
        initialisation={"centres": [[0.5, 0.5]], "radii": [0.25], "dispersed": "vapour"},
        boundary_conditions=dict.fromkeys(("top", "bottom", "left", "right"), "bounce-back"),
        obstacle={"center_x": 60, "center_y": 60, "radius": 4},
    )
    setup = build_setup(cfg)
    state = init_state(setup)
    fluid = ~np.asarray(setup.obstacle_mask)
    mass_before = float(np.asarray(observe(setup, state).rho)[fluid].sum())

    final = jax.lax.scan(lambda s, _: (step(setup, s), None), state, None, length=cfg.nt)[0]
    fields = observe(setup, final)
    rho = np.asarray(fields.rho)[fluid]

    assert bool(jnp.all(jnp.isfinite(final.f)))
    assert float(rho.sum()) == pytest.approx(mass_before, rel=1e-12)
    assert rho.min() > 0.9 * RHO_V
    assert rho.max() < 1.05 * RHO_L
    assert float(jnp.abs(fields.u).max()) < 1e-3
