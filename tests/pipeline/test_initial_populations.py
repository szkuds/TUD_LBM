"""A run starts on its own equilibrium of the initial fields, with its EOS pressure.

The initialiser gives ``(rho, u)``; ``init_state`` builds the populations with
``setup.equilibrium_fn``. An equilibrium that carries a pressure (``wb_hydro_inc``)
takes the macroscopic operator's ``lattice_pressure`` of the initial density.
"""

from __future__ import annotations
from functools import partial
import numpy as np
import pytest
from src.operators.equilibrium import build_equilibrium_fn
from src.pipeline.runner import init_state
from src.pipeline.setup import build_setup
from src.simulation_io.readers import DictAdapter

NX, NY = 32, 24
_CS = {"a_eos": 0.00031459670905604266, "b_eos": 0.1490857142857143, "r_eos": 1.0, "t_eos": 0.00039808421247983624}
_BUBBLE = {"centres": [[0.5, 0.5]], "radii": [0.25], "dispersed": "liquid"}


def _multiphase(equilibrium: str, **section: object) -> dict[str, object]:
    return {
        "grid_shape": (NX, NY),
        "nt": 10,
        "equilibrium": equilibrium,
        "init_type": "multiphase_bubbles",
        "initialisation": _BUBBLE,
        "multiphase": {"eos": "carnahan-starling", "kappa": 0.015, "interface_width": 5, **_CS, **section},
    }


def _start(raw: dict[str, object]):
    setup = build_setup(DictAdapter().load(raw))
    fields = setup.initial_fields_fn()
    return setup, fields, init_state(setup).f


@pytest.mark.parametrize(
    ("raw", "equilibrium"),
    [
        ({"grid_shape": (NX, NY), "nt": 10, "initialisation": {"velocity": (0.02, -0.01)}}, "standard_equilibrium"),
        (_multiphase("wb"), "wb"),
    ],
    ids=["single_phase", "multiphase_wb"],
)
def test_the_populations_are_the_configured_equilibrium(raw: dict[str, object], equilibrium: str) -> None:
    setup, fields, f = _start(raw)
    expected = build_equilibrium_fn(equilibrium)(fields.rho, fields.u, setup.lattice)

    np.testing.assert_array_equal(np.asarray(f), np.asarray(expected))


def test_a_pressure_carrying_equilibrium_starts_with_the_eos_pressure() -> None:
    setup, fields, f = _start(_multiphase("wb_hydro_inc"))
    ext: dict[str, object] = {}
    pressure_free = build_equilibrium_fn("wb")(fields.rho, fields.u, setup.lattice)
    *_, lattice_pressure = setup.macroscopic_fn(
        pressure_free,
        setup.lattice,
        None,
        gradient_standard=partial(setup.gradient_standard, ext=ext),
        laplacian_density=partial(setup.laplacian_density, ext=ext),
    )
    assert lattice_pressure is not None
    expected = build_equilibrium_fn("wb_hydro_inc")(fields.rho, fields.u, setup.lattice, lattice_pressure)

    np.testing.assert_array_equal(np.asarray(f), np.asarray(expected))
    np.testing.assert_allclose(np.asarray(f.sum(axis=-2, keepdims=True)), np.asarray(fields.rho), rtol=1e-13)
    assert not np.allclose(np.asarray(f), np.asarray(pressure_free))
