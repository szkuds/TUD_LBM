"""Tests for initialisation operators — pure functions.

Tests for all ``operators.initialise`` functions:
    - Shape correctness on small grids (the fields ``(rho, u)``)
    - Mass conservation (density sums correctly)
    - Factory registry lookup
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from src.lattice.lattice import build_lattice
from src.operators.initialise import build_initialise_fn
from src.registry import get_operators

NX, NY, NZ = 16, 16, 1  # nz=1 for 2D/3D equivalence verification


@pytest.fixture
def lattice():
    return build_lattice("D2Q9")


# =====================================================================
# Factory
# =====================================================================


class TestInitFactory:
    """``build_initialise_fn`` returns the correct callable."""

    def test_known_type(self):
        fn = build_initialise_fn("standard")
        assert callable(fn)

    def test_all_registry_entries_callable(self):
        init_ops = get_operators("initialise")
        for name, entry in init_ops.items():
            assert callable(entry.target), f"{name} is not callable"


# =====================================================================
# Standard
# =====================================================================


class TestInitStandard:
    """``init_standard`` produces correct shapes and densities."""

    def test_shape(self, lattice):
        rho, u = build_initialise_fn("standard")((NX, NY, NZ), lattice)
        assert rho.shape == (NX, NY, NZ, 1, 1)
        assert u.shape == (NX, NY, NZ, 1, 2)

    def test_density_default(self, lattice):
        rho, _u = build_initialise_fn("standard")((NX, NY, NZ), lattice, density=1.0)
        np.testing.assert_allclose(np.array(rho), 1.0, atol=1e-12)

    def test_density_custom(self, lattice):
        rho, _u = build_initialise_fn("standard")((NX, NY, NZ), lattice, density=2.5)
        np.testing.assert_allclose(np.array(rho), 2.5, atol=1e-12)

    def test_legacy_signature_rejected(self, lattice):
        init_fn = build_initialise_fn("standard")
        with pytest.raises(TypeError):
            init_fn(NX, NY, NZ, lattice)  # ty: ignore[invalid-argument-type, too-many-positional-arguments]

    def test_jittable(self, lattice):
        from functools import partial

        fn = build_initialise_fn("standard")
        # Close over lattice; grid_shape is static for JIT compilation.
        jitted = jax.jit(partial(fn, lattice=lattice), static_argnums=(0,))
        fields = jitted((NX, NY, NZ))
        assert fields.rho.shape == (NX, NY, NZ, 1, 1)


# =====================================================================
# Multiphase initialisers — shape tests
# =====================================================================


_MULTIPHASE_TYPES = [
    "multiphase_bubbles",
]


class TestMultiphaseInitShape:
    """All multiphase initialisers produce an (nx, ny, nz, 1, 1) density."""

    @pytest.mark.parametrize("init_type", _MULTIPHASE_TYPES)
    def test_shape(self, lattice, init_type):
        fn = build_initialise_fn(init_type)
        fields = fn(
            (NX, NY, NZ),
            lattice,
            rho_l=1.0,
            rho_v=0.33,
            interface_width=4,
            centres=[[0.5, 0.5]],
            radii=[0.2],
        )
        assert fields.rho.shape == (NX, NY, NZ, 1, 1)

    @pytest.mark.parametrize("init_type", _MULTIPHASE_TYPES)
    def test_density_range(self, lattice, init_type):
        """Density should be between rho_v and rho_l everywhere."""
        fn = build_initialise_fn(init_type)
        fields = fn(
            (NX, NY, NZ),
            lattice,
            rho_l=1.0,
            rho_v=0.33,
            interface_width=4,
            centres=[[0.5, 0.5]],
            radii=[0.2],
        )
        rho = fields.rho
        assert float(jnp.min(rho)) >= 0.33 - 0.01
        assert float(jnp.max(rho)) <= 1.0 + 0.01


# =====================================================================
# Mass conservation for bubble
# =====================================================================


class TestMassConservation:
    """Total mass is conserved (equals sum of rho_t_plus1 over the domain)."""

    def test_bubble_mass_positive(self, lattice):
        fn = build_initialise_fn("multiphase_bubbles")
        fields = fn(
            (32, 32, NZ),
            lattice,
            rho_l=1.0,
            rho_v=0.33,
            interface_width=4,
            centres=[[0.5, 0.5]],
            radii=[0.2],
        )
        rho = fields.rho
        total_mass = float(jnp.sum(rho))
        # Mass must be positive and between rho_v * N and rho_l * N
        assert total_mass > 0.33 * 32 * 32 * NZ
        assert total_mass < 1.0 * 32 * 32 * NZ

    def test_droplet_mass_positive(self, lattice):
        fn = build_initialise_fn("multiphase_bubbles")
        fields = fn(
            (32, 32, NZ),
            lattice,
            rho_l=1.0,
            rho_v=0.33,
            interface_width=4,
            centres=[[0.5, 0.5]],
            radii=[0.2],
            dispersed="liquid",
        )
        rho = fields.rho
        total_mass = float(jnp.sum(rho))
        assert total_mass > 0.33 * 32 * 32 * NZ
        assert total_mass < 1.0 * 32 * 32 * NZ


# =====================================================================
# General multiphase bubbles
# =====================================================================


class TestMultiphaseBubbles:
    """``init_multiphase_bubbles`` accepts multiple centres/radii."""

    def test_multiple_inclusions(self, lattice):
        fn = build_initialise_fn("multiphase_bubbles")
        fields = fn(
            (32, 32, NZ),
            lattice,
            rho_l=1.0,
            rho_v=0.33,
            interface_width=4,
            centres=[[0.25, 0.5], [0.75, 0.5]],
            radii=[0.12, 0.12],
        )
        assert fields.rho.shape == (32, 32, NZ, 1, 1)

    def test_invalid_dispersed_raises(self, lattice):
        fn = build_initialise_fn("multiphase_bubbles")
        with pytest.raises(ValueError, match="dispersed"):
            fn(
                (32, 32, NZ),
                lattice,
                rho_l=1.0,
                rho_v=0.33,
                interface_width=4,
                centres=[[0.5, 0.5]],
                radii=[0.2],
                dispersed="invalid",
            )

    def test_mismatched_centres_and_radii_raises(self, lattice):
        fn = build_initialise_fn("multiphase_bubbles")
        with pytest.raises(ValueError, match="same length"):
            fn(
                (32, 32, NZ),
                lattice,
                rho_l=1.0,
                rho_v=0.33,
                interface_width=4,
                centres=[[0.5, 0.5]],
                radii=[0.2, 0.1],
            )

    def test_empty_centres_raises(self, lattice):
        fn = build_initialise_fn("multiphase_bubbles")
        with pytest.raises(ValueError, match="non-empty"):
            fn(
                (32, 32, NZ),
                lattice,
                rho_l=1.0,
                rho_v=0.33,
                interface_width=4,
                centres=[],
                radii=[],
            )

    def test_liquid_dispersed_mode(self, lattice):
        fn = build_initialise_fn("multiphase_bubbles")
        fields = fn(
            (32, 32, NZ),
            lattice,
            rho_l=1.0,
            rho_v=0.33,
            interface_width=4,
            centres=[[0.5, 0.5]],
            radii=[0.2],
            dispersed="liquid",
        )
        assert fields.rho.shape == (32, 32, 1, 1, 1)


# =====================================================================
# From file
# =====================================================================


class TestInitFromFile:
    """``init_from_file`` returns the stored fields and checks their shapes."""

    @staticmethod
    def _write(path, rho, u):
        np.savez(path, rho=rho, u=u)
        return str(path)

    def test_returns_the_stored_fields_unchanged(self, lattice, tmp_path):
        rho = np.linspace(0.5, 1.5, NX * NY).reshape(NX, NY, NZ, 1, 1)
        u = np.full((NX, NY, NZ, 1, 2), 0.01)
        npz_path = self._write(tmp_path / "init.npz", rho, u)

        fields = build_initialise_fn("init_from_file")((NX, NY, NZ), lattice, npz_path=npz_path)

        np.testing.assert_array_equal(np.asarray(fields.rho), rho)
        np.testing.assert_array_equal(np.asarray(fields.u), u)

    def test_rejects_a_density_of_another_grid(self, lattice, tmp_path):
        npz_path = self._write(tmp_path / "init.npz", np.ones((NX + 1, NY, NZ, 1, 1)), np.zeros((NX, NY, NZ, 1, 2)))
        init = build_initialise_fn("init_from_file")

        with pytest.raises(ValueError, match="Expected rho shape"):
            init((NX, NY, NZ), lattice, npz_path=npz_path)

    def test_rejects_a_velocity_of_another_dimension(self, lattice, tmp_path):
        npz_path = self._write(tmp_path / "init.npz", np.ones((NX, NY, NZ, 1, 1)), np.zeros((NX, NY, NZ, 1, 3)))
        init = build_initialise_fn("init_from_file")

        with pytest.raises(ValueError, match="Expected u shape"):
            init((NX, NY, NZ), lattice, npz_path=npz_path)
