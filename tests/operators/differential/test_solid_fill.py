"""The obstacle fill of build_differential: a solid cell reads as the mean of its fluid neighbours."""

from __future__ import annotations
import jax.numpy as jnp
import numpy as np
import pytest
from src.lattice.lattice import build_lattice
from src.operators.differential import build_differential

NX, NY = 12, 10
_PERIODIC = ("wrap", "wrap", "wrap", "wrap")


@pytest.fixture(scope="module")
def lattice():
    return build_lattice("D2Q9")


def _disc_mask(cx: int = 6, cy: int = 5, radius: float = 2.0) -> jnp.ndarray:
    xx, yy = np.meshgrid(np.arange(NX), np.arange(NY), indexing="ij")
    return jnp.asarray(((xx - cx) ** 2 + (yy - cy) ** 2 <= radius**2).reshape(NX, NY, 1, 1, 1))


def test_a_frozen_solid_value_is_invisible_to_a_uniform_fluid(lattice) -> None:
    """Uniform fluid round a solid holding another value: no gradient and no Laplacian in the fluid."""
    mask = _disc_mask()
    field = jnp.where(mask, 0.66, 1.0)
    fluid = ~np.asarray(mask)[..., 0, 0]

    gradient, laplacian = build_differential(lattice, _PERIODIC, solid_mask=mask)

    np.testing.assert_allclose(np.asarray(gradient(field, {}))[fluid], 0.0, atol=1e-15)
    np.testing.assert_allclose(np.asarray(laplacian(field, {}))[fluid], 0.0, atol=1e-15)


def test_without_a_mask_the_solid_value_is_read(lattice) -> None:
    """The same field with the plain stencils: the frozen value drives a gradient next to the solid."""
    mask = _disc_mask()
    field = jnp.where(mask, 0.66, 1.0)

    gradient, _ = build_differential(lattice, _PERIODIC)

    assert float(jnp.abs(gradient(field, {})).max()) > 0.1


def test_the_fill_runs_before_the_addons_ghost_fill(lattice) -> None:
    """The addons' fill sees the padded field with the solid cells already filled."""
    mask = _disc_mask(radius=1.0)  # every solid cell faces the fluid
    field = jnp.where(mask, 0.66, 1.0)
    seen = []

    def record(padded, _ext):
        seen.append(padded)
        return padded

    build_differential(lattice, _PERIODIC, record, mask)[1](field, {})

    np.testing.assert_allclose(np.asarray(seen[0]), 1.0, atol=1e-15)
