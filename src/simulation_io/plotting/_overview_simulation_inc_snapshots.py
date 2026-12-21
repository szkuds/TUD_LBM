"""``snapshot_fig``: the paper's stage figure of one run, drawn by :mod:`.stage_figure`."""

from __future__ import annotations
from typing import TYPE_CHECKING
import matplotlib.pyplot as plt
from src.protocols import AnalysisPlot
from src.registry import analysis_operator
from src.simulation_io.plotting._analysis_common import _CONTACT_ANGLE_Y_LABEL
from src.simulation_io.plotting._analysis_common import _set_empty_state
from src.simulation_io.plotting._ca_theta_plot import _CA_THETA_TITLE
from src.simulation_io.plotting.figure_config import DEFAULT_STYLE
from src.simulation_io.plotting.stage_figure import stage_figure

if TYPE_CHECKING:
    from pathlib import Path
    import matplotlib.axes
    import matplotlib.figure
    import numpy as np
    from src.config import SimulationConfig


@analysis_operator(name="snapshot_fig")
class SnapshotOverviewPlot(AnalysisPlot):
    """Contact-line Ca and angle against X with lettered density/velocity snapshots.

    A paper figure: drawn at the text width with ``PRINT_STYLE`` and saved as PDF and PNG.
    """

    name = "snapshot_fig"
    required_keys = ("ca_left", "ca_right", "cll_left", "cll_right")
    is_multi_panel = True
    print_ready = True

    def __init__(self, config: SimulationConfig | None = None) -> None:
        """Initialise with optional config; timesteps are set by the CLI prompt."""
        super().__init__(config)
        self.timesteps: list[int] = []

    def compute(self, files: list[Path]) -> dict[str, np.ndarray]:  # noqa: ARG002
        """Unused: this operator builds its figure via ``render_figure`` instead."""
        return {}

    def render(self, ax: matplotlib.axes.Axes, precomputed: dict[str, np.ndarray]) -> None:  # noqa: ARG002
        """Render a placeholder; this operator is only meaningful via render_figure()."""
        _set_empty_state(
            ax,
            title="Snapshot overview",
            ylabel=_CONTACT_ANGLE_Y_LABEL,
            required_keys=("only supported via `tud-lbm visualise analysis --fields snapshot_fig`",),
        )

    def render_figure(self, files: list[Path]) -> matplotlib.figure.Figure:
        """The stage figure at the chosen timesteps, or an empty state without them."""
        if self.config is None or not self.timesteps:
            fig, ax = plt.subplots(figsize=DEFAULT_STYLE.analysis_figsize)
            _set_empty_state(ax, title=_CA_THETA_TITLE, ylabel=_CONTACT_ANGLE_Y_LABEL, required_keys=("timesteps",))
            return fig
        return stage_figure(self.config, files, self.timesteps)
