"""Electric fieldlines plotting operator."""

from __future__ import annotations
from typing import TYPE_CHECKING
import numpy as np
from src.protocols import PlotOperator
from src.registry import plotting_operator
from src.simulation_io.plotting.figure_config import DEFAULT_STYLE

if TYPE_CHECKING:
    import matplotlib.axes


@plotting_operator(name="electric_field_lines")
class FieldLinesPlotOperator(PlotOperator):
    """Render electric fieldlines coloured by electric field magnitude."""

    name = "electric_field_lines"

    def is_available(self, data: dict[str, np.ndarray]) -> bool:
        """Check if electric potential distribution data is available."""
        return "h" in data

    def __call__(
        self,
        ax: matplotlib.axes.Axes,
        data: dict[str, np.ndarray],
        timestep: int,
    ) -> None:
        """Render electric fieldlines coloured by |E|.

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

        # Grid coordinates
        nx, ny = potential_2d.shape
        x = np.arange(nx)
        y = np.arange(ny)

        # Plot electric fieldlines
        ax.streamplot(
            x,
            y,
            ex.T,
            ey.T,
            color=e_mag.T,
            cmap=DEFAULT_STYLE.colormap_velocity,
            density=1.0,
        )

        ax.set_aspect("equal", adjustable="box")
        ax.set_xlim(-0.5, nx - 0.5)
        ax.set_ylim(-0.5, ny - 0.5)

        ax.set_title(f"Electric fieldlines  t={timestep}")
        ax.set_xlabel("x")
        ax.set_ylabel("y")
