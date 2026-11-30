import pytest


@pytest.fixture(autouse=True)
def _clear_droplet_series_cache():
    """Drop the shared droplet-metric cache between tests.

    The cache is keyed on resolved file paths, and pytest reuses tmp_path names
    across tests, so a stale entry could otherwise be served to a later test.
    """
    from src.simulation_io.analysis.droplet_metrics import clear_series_cache

    clear_series_cache()
    yield
    clear_series_cache()


@pytest.fixture(autouse=True)
def _isolate_surface_tension_cache(tmp_path, monkeypatch):
    """Point the surface-tension cache and its results folder at per-test paths.

    Sigma is resolved from that cache whenever a config is analysed, and the
    real file is git-tracked: without this, committing a measurement could
    change what an unrelated test computes, and a test that collects a sweep
    would write into the checkout. The results folder is where staged sweep
    configs, sweep runs and the density fields go; left alone, staging in a test
    would write into the developer's real ``surface_tension`` directory.
    """
    from src.simulation_io.analysis.surface_tension import surface_tension

    root = tmp_path / "surface_tension"
    monkeypatch.setattr(surface_tension, "_SHARED_CACHE_PATH", tmp_path / surface_tension._CACHE_FILENAME)
    monkeypatch.setattr(surface_tension, "SURFACE_TENSION_ROOT", root)
    monkeypatch.setattr(surface_tension, "_FIELDS_CACHE_DIR", root / "fields")


@pytest.fixture(autouse=True)
def _close_figures():
    """Close all matplotlib figures after each test to avoid the
    'More than 20 figures' RuntimeWarning from accumulating across the suite.
    """
    yield
    import matplotlib.pyplot as plt

    plt.close("all")
