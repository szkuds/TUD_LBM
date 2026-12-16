"""Electric field magnitude plotting operator."""

from __future__ import annotations
from typing import TYPE_CHECKING
import numpy as np
from src.protocols import PlotOperator
from src.registry import plotting_operator
from src.simulation_io.plotting._analysis_common import add_panel_colorbar
from src.simulation_io.plotting.figure_config import DEFAULT_STYLE

if TYPE_CHECKING:
    import matplotlib.axes


@plotting_operator(name="electric_field_magnitude")
class ElectricFieldMagnitudePlotOperator(PlotOperator):
    """Render electric field magnitude as a heatmap."""

    name = "electric_field_magnitude"

    def is_available(self, data: dict[str, np.ndarray]) -> bool:
        """Check if electric potential distribution data is available."""
        return "h" in data

    def __call__(
        self,
        ax: matplotlib.axes.Axes,
        data: dict[str, np.ndarray],
        timestep: int,
    ) -> None:
        """Render electric field magnitude.

        Args:
            ax: Matplotlib axes object to plot on.
            data: Dictionary containing simulation output data with h.
            timestep: Current simulation timestep for display in title.
        """
        h = np.asarray(data["h"])

        # Reconstruct electric potential
        potential = np.sum(h, axis=3, keepdims=True)
        potential_2d = potential[:, :, 0, 0, 0]

        # Calculate electric field
        ex = -np.gradient(potential_2d, axis=0)
        ey = -np.gradient(potential_2d, axis=1)
        if "coplanar_electric_force" in self.config.forces:
            ex[[0, -1], :] = 0.0

        # Electric field magnitude
        e_mag = np.sqrt(ex**2 + ey**2)

        # Plot magnitude
        im = ax.imshow(
            e_mag.T,
            origin="lower",
            aspect="equal",
            cmap=DEFAULT_STYLE.colormap_velocity,
        )

        add_panel_colorbar(ax, im, "|E|")

        ax.set_title(f"Electric field magnitude  t={timestep}")
        ax.set_xlabel("x")
        ax.set_ylabel("y")
