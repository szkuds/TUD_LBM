"""Tests for the TOML configuration file adapter.

Tests validate that:
1. Simple single-phase TOML files are correctly parsed into SimulationSetup
2. Complex multiphase TOML files are correctly parsed with forces and BCs
3. Invalid configurations raise appropriate errors
4. The get_adapter factory dispatches correctly
"""

import textwrap
from pathlib import Path
import pytest
from src.config.adapter_base import get_adapter
from src.config.adapter_toml import TomlAdapter
from src.config.sections import merge_sections
from src.config.simulation_config import SimulationConfig
from src.protocols import ConfigAdapter

# ── Fixtures ─────────────────────────────────────────────────────────


SIMPLE_TOML = textwrap.dedent("""\
    [simulation_type]
    simulation_name = "Test simple simulation_type"
    grid_shape = [100, 100]
    lattice_type = "D2Q9"
    tau = 0.6
    nt = 10000
    save_interval = 1000
    init_type = "standard"

    [output]
    results_dir = "~/TUD_LBM_data/results"
    plot_fields = ["density", "velocity"]
""")

MULTIPHASE_TOML = textwrap.dedent("""\
    [simulation_type]
    simulation_name = "Test complex simulation_type"
    grid_shape = [401, 101]
    lattice_type = "D2Q9"
    tau = 0.99
    nt = 20000
    save_interval = 2000
    init_type = "multiphase_bubbles"

    [multiphase]
    kappa = 0.017
    rho_l = 1.0
    rho_v = 0.33
    interface_width = 4
    eos = "double-well"

    [boundary_conditions]
    left = "periodic"
    right = "periodic"
    top = "symmetry"
    bottom = "wetting"

    [output]
    results_dir = "~/TUD_LBM_data/results"
""")

MULTIPHASE_WITH_FORCE_TOML = textwrap.dedent("""\
    [simulation_type]
    grid_shape = [201, 101]
    tau = 0.99
    nt = 2000
    save_interval = 200
    init_type = "multiphase_bubbles"

    [multiphase]
    kappa = 0.017
    rho_l = 1.0
    rho_v = 0.33
    interface_width = 4
    eos = "double-well"

    [gravity_force]
    force_g = 2e-6
    inclination_angle_deg = 60
""")


@pytest.fixture
def simple_toml_file(tmp_path):
    """Write a simple TOML app_setup to a temp file and return its path."""
    p = tmp_path / "config_simple.toml"
    p.write_text(SIMPLE_TOML, encoding="utf-8")
    return str(p)


@pytest.fixture
def multiphase_toml_file(tmp_path):
    """Write a multiphase TOML app_setup (no forces) to a temp file."""
    p = tmp_path / "config_multiphase.toml"
    p.write_text(MULTIPHASE_TOML, encoding="utf-8")
    return str(p)


@pytest.fixture
def multiphase_force_toml_file(tmp_path):
    """Write a multiphase TOML app_setup with forces to a temp file."""
    p = tmp_path / "config_force.toml"
    p.write_text(MULTIPHASE_WITH_FORCE_TOML, encoding="utf-8")
    return str(p)


# ── get_adapter tests ────────────────────────────────────────────────


class TestGetAdapter:
    """Tests for the get_adapter factory function."""

    def test_toml_extension_returns_toml_adapter(self):
        adapter = get_adapter("some/path/app_setup.toml")
        assert isinstance(adapter, TomlAdapter)

    def test_toml_extension_case_insensitive(self):
        adapter = get_adapter("app_setup.TOML")
        assert isinstance(adapter, TomlAdapter)

    def test_unsupported_extension_raises(self):
        with pytest.raises(ValueError, match=r"Unsupported extension '\.yaml'\. Supported: .toml"):
            get_adapter("app_setup.yaml")

    def test_no_extension_raises(self):
        with pytest.raises(ValueError, match=r"Unsupported extension ''. Supported: .toml"):
            get_adapter("app_setup")


# ── TomlAdapter: simple single-phase ─────────────────────────────────


class TestTomlAdapterSimple:
    """Tests for loading simple single-phase configs."""

    def test_load_returns_simulation_bundle(self, simple_toml_file):
        adapter = TomlAdapter()
        bundle = adapter.load(simple_toml_file)
        assert isinstance(bundle, SimulationConfig)

    def test_load_is_single_phase(self, simple_toml_file):
        bundle = TomlAdapter().load(simple_toml_file)
        assert bundle.multiphase is None
        assert bundle.multiphase is None

    def test_simulation_config_type(self, simple_toml_file):
        bundle = TomlAdapter().load(simple_toml_file)
        assert bundle.multiphase is None

    def test_grid_shape_is_tuple(self, simple_toml_file):
        bundle = TomlAdapter().load(simple_toml_file)
        assert bundle.grid_shape == (100, 100, 1)
        assert isinstance(bundle.grid_shape, tuple)

    def test_physics_parameters(self, simple_toml_file):
        bundle = TomlAdapter().load(simple_toml_file)
        assert bundle.lattice_type == "D2Q9"
        assert bundle.tau == 0.6
        assert bundle.nt == 10000

    def test_runner_config(self, simple_toml_file):
        bundle = TomlAdapter().load(simple_toml_file)
        assert bundle.save_interval == 1000
        assert bundle.init_type == "standard"
        assert bundle.simulation_name == "Test simple simulation_type"

    def test_results_dir_expanded(self, simple_toml_file):
        bundle = TomlAdapter().load(simple_toml_file)
        assert "~" not in bundle.results_dir
        assert "TUD_LBM_data" in bundle.results_dir

    def test_plot_fields_loaded_from_output_table(self, simple_toml_file):
        bundle = TomlAdapter().load(simple_toml_file)
        assert bundle.plot_fields == ["density", "velocity"]

    def test_to_dict_includes_plot_fields(self, simple_toml_file):
        bundle = TomlAdapter().load(simple_toml_file)
        d = bundle.to_dict()
        assert d["plot_fields"] == ["density", "velocity"]

    def test_force_disabled_by_default(self, simple_toml_file):
        bundle = TomlAdapter().load(simple_toml_file)
        assert not bundle.forces

    def test_to_dict_roundtrip(self, simple_toml_file):
        bundle = TomlAdapter().load(simple_toml_file)
        d = bundle.to_dict()
        assert d["multiphase"] is None
        assert d["grid_shape"] == (100, 100, 1)
        assert d["tau"] == 0.6
        assert d["save_interval"] == 1000


# ── TomlAdapter: multiphase (no forces) ──────────────────────────────


class TestTomlAdapterMultiphase:
    """Tests for loading multiphase configs without forces."""

    def test_is_multiphase(self, multiphase_toml_file):
        bundle = TomlAdapter().load(multiphase_toml_file)
        assert bundle.multiphase is not None
        assert bundle.multiphase is not None

    def test_simulation_config_type(self, multiphase_toml_file):
        bundle = TomlAdapter().load(multiphase_toml_file)
        assert bundle.multiphase is not None

    def test_multiphase_parameters(self, multiphase_toml_file):
        bundle = TomlAdapter().load(multiphase_toml_file)
        assert bundle.multiphase is not None
        assert bundle.multiphase["kappa"] == 0.017
        assert bundle.multiphase["rho_l"] == 1.0
        assert bundle.multiphase["rho_v"] == 0.33
        assert bundle.multiphase["interface_width"] == 4
        assert bundle.multiphase["eos"] == "double-well"

    def test_grid_shape(self, multiphase_toml_file):
        bundle = TomlAdapter().load(multiphase_toml_file)
        assert bundle.grid_shape == (401, 101, 1)

    def test_runner_config(self, multiphase_toml_file):
        bundle = TomlAdapter().load(multiphase_toml_file)
        assert bundle.save_interval == 2000
        assert bundle.init_type == "multiphase_bubbles"
        assert bundle.simulation_name == "Test complex simulation_type"

    def test_boundary_conditions_parsed(self, multiphase_toml_file):
        bundle = TomlAdapter().load(multiphase_toml_file)
        bc = bundle.boundary_conditions
        assert bc is not None
        assert bc["left"] == "periodic"
        assert bc["bottom"] == "wetting"
        assert bc["top"] == "symmetry"

    def test_boundary_parameter_section_nested(self, tmp_path):
        p = tmp_path / "config_inlet.toml"
        p.write_text(
            textwrap.dedent("""\
                [simulation_type]
                grid_shape = [20, 10]

                [boundary_conditions]
                left = "velocity-inlet"
                right = "outlet"

                [boundary_conditions.left_velocity_inlet]
                u0 = 0.02
            """),
            encoding="utf-8",
        )
        bundle = TomlAdapter().load(str(p))
        assert bundle.boundary_conditions is not None
        assert bundle.boundary_conditions["left_velocity_inlet"] == {"u0": 0.02}


# ── TomlAdapter: multiphase with forces ──────────────────────────────


class TestTomlAdapterForces:
    """Tests for canonical top-level ``[gravity_force]`` TOML tables."""

    def test_forces_present_when_a_force_section_is(self, multiphase_force_toml_file):
        bundle = TomlAdapter().load(multiphase_force_toml_file)
        assert bool(bundle.forces)

    def test_gravity_force_is_dict(self, multiphase_force_toml_file):
        bundle = TomlAdapter().load(multiphase_force_toml_file)
        assert isinstance(bundle.forces["gravity_force"], dict)

    def test_gravity_force_section_loaded(self, multiphase_force_toml_file):
        bundle = TomlAdapter().load(multiphase_force_toml_file)
        assert bundle.forces["gravity_force"] == {
            "force_g": 2e-6,
            "inclination_angle_deg": 60,
            "ramp_start_t": 0.0,
        }

    def test_gravity_force_contains_correct_params(self, multiphase_force_toml_file):
        bundle = TomlAdapter().load(multiphase_force_toml_file)
        assert bundle.forces["gravity_force"] is not None
        assert bundle.forces["gravity_force"]["force_g"] == 2e-6
        assert bundle.forces["gravity_force"]["inclination_angle_deg"] == 60


class TestTomlAdapterInitialisation:
    """Tests for parsing the optional [initialisation] TOML section."""

    def test_initialisation_table_loaded_into_extra(self, tmp_path):
        content = textwrap.dedent("""\
            [simulation_type]
            grid_shape = [32, 32]
            tau = 0.8
            nt = 100
            init_type = "multiphase_bubbles"

            [multiphase]
            kappa = 0.017
            rho_l = 1.0
            rho_v = 0.33
            interface_width = 4
            eos = "double-well"

            [initialisation]
            centres = [[0.5, 0.5], [0.25, 0.5]]
            radii = [0.15, 0.10]
            dispersed = "vapour"
        """)
        p = Path(tmp_path) / "init_params.toml"
        p.write_text(content, encoding="utf-8")

        bundle = TomlAdapter().load(str(p))

        assert bundle.initialisation["centres"] == [[0.5, 0.5], [0.25, 0.5]]
        assert bundle.initialisation["radii"] == [0.15, 0.10]
        assert bundle.initialisation["dispersed"] == "vapour"


# ── Error handling ───────────────────────────────────────────────────


class TestTomlAdapterErrors:
    """Tests for error handling in the adapter."""

    def test_file_not_found(self):
        adapter = TomlAdapter()
        with pytest.raises(FileNotFoundError, match="Config file not found"):
            adapter.load("/nonexistent/path/app_setup.toml")

    def test_missing_simulation_table(self, tmp_path):
        p: Path = tmp_path / "empty.toml"
        p.write_text("[output]\nresults_dir = '/tmp'\n", encoding="utf-8")
        p_str: str = str(p)
        adapter = TomlAdapter()
        with pytest.raises(
            ValueError,
            match="missing the required 'simulation_type' section",
        ):
            adapter.load(p_str)

    def test_unknown_simulation_type(self, tmp_path):
        content = textwrap.dedent("""\
            [simulation_type]
            type = "unknown_type"
            grid_shape = [10, 10]
            tau = 0.6
        """)
        p = tmp_path / "bad_type.toml"
        p.write_text(content, encoding="utf-8")
        p_str: str = str(p)
        adapter = TomlAdapter()
        with pytest.raises(ValueError, match="Unknown simulation type"):
            adapter.load(p_str)

    def test_unknown_force_type_raises_key_error(self, tmp_path):
        content = textwrap.dedent("""\
            [simulation_type]
            grid_shape = [10, 10]
            tau = 0.6

            [multiphase]
            kappa = 0.1
            rho_l = 1.0
            rho_v = 0.1
            interface_width = 4
            eos = "double-well"

            [nonexistent_force]
            strength = 1.0
        """)
        p = tmp_path / "bad_force.toml"
        p.write_text(content, encoding="utf-8")
        p_str: str = str(p)
        adapter = TomlAdapter()
        with pytest.raises(KeyError, match="Unknown force type"):
            adapter.load(p_str)

    def test_invalid_tau_raises_validation_error(self, tmp_path):
        content = textwrap.dedent("""\
            [simulation_type]
            grid_shape = [10, 10]
            tau = 0.3
        """)
        p = tmp_path / "bad_tau.toml"
        p.write_text(content, encoding="utf-8")
        p_str: str = str(p)
        adapter = TomlAdapter()
        with pytest.raises(ValueError, match=r"tau must be > 0\.5"):
            adapter.load(p_str)


# ── ConfigAdapter ABC ────────────────────────────────────────────────


class TestConfigAdapterABC:
    """Tests for the abstract base class."""

    def test_cannot_instantiate_directly(self):
        with pytest.raises(TypeError):
            ConfigAdapter()

    def test_subclass_must_implement_load(self):
        class IncompleteAdapter(ConfigAdapter):
            pass

        with pytest.raises(TypeError):
            IncompleteAdapter()


# ── Integration: loading the actual example_for_test files ────────────────────


class TestExampleFiles:
    """Smoke tests against the actual example_for_test TOML files in the repo."""

    @pytest.fixture
    def example_dir(self):
        return Path(__file__).resolve().parents[1] / "example_for_test"

    def test_config_simple_loads(self, example_dir):
        path = example_dir / "config_simple.toml"
        if not path.exists():
            pytest.skip("example_for_test/config_simple.toml not found")
        bundle = TomlAdapter().load(str(path))
        assert bundle.multiphase is None
        assert bundle.grid_shape == (100, 100, 1)

    def test_config_complex_loads(self, example_dir):
        """Load the complex config using canonical top-level force sections."""
        path = example_dir / "config_complex.toml"
        if not path.exists():
            pytest.skip("example_for_test/config_complex.toml not found")

        bundle = TomlAdapter().load(str(path))

        assert bundle.multiphase is not None
        assert bundle.grid_shape == (201, 201, 1)
        assert bundle.multiphase["kappa"] == 0.017
        assert bundle.save_interval == 10
        assert bool(bundle.forces)
        assert bundle.forces["gravity_force"] == {
            "force_g": 2e-6,
            "inclination_angle_deg": 0,
            "ramp_start_t": 0.0,
        }


# ── TomlAdapter: save() ──────────────────────────────────────────────


class TestTomlAdapterSave:
    """Tests for TomlAdapter.save()."""

    def test_save_round_trip(self, simple_toml_file, tmp_path):
        pytest.importorskip("tomli_w")
        original = TomlAdapter().load(simple_toml_file)
        out = tmp_path / "saved.toml"
        TomlAdapter().save(original, str(out))
        reloaded = TomlAdapter().load(str(out))
        assert reloaded.multiphase == original.multiphase
        assert reloaded.tau == original.tau
        assert reloaded.grid_shape == original.grid_shape

    def test_save_creates_parent_dirs(self, simple_toml_file, tmp_path):
        pytest.importorskip("tomli_w")
        original = TomlAdapter().load(simple_toml_file)
        nested = tmp_path / "a" / "b" / "out.toml"
        TomlAdapter().save(original, str(nested))
        assert nested.exists()

    def test_save_raises_without_tomli_w(self, simple_toml_file, monkeypatch):
        import src.config.adapter_toml as mod

        monkeypatch.setattr(mod, "tomli_w", None)
        config = TomlAdapter().load(simple_toml_file)
        adapter = TomlAdapter()
        with pytest.raises(ImportError, match="tomli_w is required"):
            adapter.save(config, "/tmp/ignored.toml")


# ── force sections: TypeError branch ─────────────────────────────────


class TestForceSections:
    """A ``[*_force]`` entry must be a table."""

    def test_non_dict_force_value_raises_type_error(self):
        raw = {"simulation_type": {"grid_shape": [8, 8]}, "gravity_force": "not_a_dict"}
        with pytest.raises(TypeError, match="must be a table"):
            merge_sections(raw)
