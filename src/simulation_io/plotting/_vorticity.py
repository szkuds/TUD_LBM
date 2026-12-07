"""Vorticity field plot operator.

The out-of-plane vorticity ``omega_z = du_y/dx - du_x/dy`` of the saved
velocity, by second-order central differences (one-sided on the domain edges).
Positive is counter-clockwise. The colour map is diverging and symmetric about
zero, so the sign of a vortex reads off its colour.

The solid cells of an ``[obstacle]`` are drawn black, as on the density panel.
Their velocity is zero, so the differences across the solid surface are kept:
they are the vorticity of the boundary layer.
"""

from __future__ import annotations
import matplotlib as mpl
import matplotlib.axes
import numpy as np
from src.config.obstacle import obstacle_mask
from src.protocols import PlotOperator
from src.registry import plotting_operator
from src.simulation_io.plotting._analysis_common import add_panel_colorbar
from src.simulation_io.plotting.figure_config import DEFAULT_STYLE

#: The colour of an obstacle's solid cells.
OBSTACLE_COLOUR = "black"

#: The colour limit is this percentile of ``|omega|`` over the fluid cells.
#: The boundary layer of an obstacle is far stronger than its wake; the
#: maximum would wash the wake out. The colour bar extends past the limit.
COLOUR_LIMIT_PERCENTILE = 99.0


def vorticity_2d(u: np.ndarray) -> np.ndarray:
    """Return ``omega_z = du_y/dx - du_x/dy`` of a 5-D velocity, shape ``(nx, ny)``.

    Args:
        u: Velocity, shape ``(nx, ny, nz, 1, d)`` with ``d >= 2``; the slice ``z = 0`` is used.
    """
    ux = np.asarray(u, dtype=float)[:, :, 0, 0, 0]
    uy = np.asarray(u, dtype=float)[:, :, 0, 0, 1]
    duy_dx = np.gradient(uy, axis=0) if ux.shape[0] > 1 else np.zeros_like(uy)
    dux_dy = np.gradient(ux, axis=1) if ux.shape[1] > 1 else np.zeros_like(ux)
    return duy_dx - dux_dy


@plotting_operator(name="vorticity")
class VorticityPlotOperator(PlotOperator):
    """Render the out-of-plane vorticity as a diverging 2-D colour map."""

    name = "vorticity"
    opt_in = True

    def is_available(self, data: dict[str, np.ndarray]) -> bool:
        """Return whether the snapshot holds a velocity field ``u``."""
        return "u" in data

    def __call__(
        self,
        ax: matplotlib.axes.Axes,
        data: dict[str, np.ndarray],
        timestep: int,
    ) -> None:
        """Render ``omega_z`` with symmetric colour limits about zero."""
        omega = vorticity_2d(data["u"]).T
        solid = obstacle_mask(self.config)
        if solid is not None:
            omega = np.ma.masked_array(omega, mask=np.asarray(solid)[:, :, 0, 0, 0].T)
        fluid = np.ma.compressed(np.ma.abs(omega)) if np.ma.isMaskedArray(omega) else np.abs(omega).ravel()
        limit = float(np.percentile(fluid, COLOUR_LIMIT_PERCENTILE)) if fluid.size else 0.0
        if limit <= 0.0:
            limit = 1.0  # a uniform flow: any symmetric range shows the zero field
        cmap = mpl.colormaps[DEFAULT_STYLE.colormap_vorticity].with_extremes(bad=OBSTACLE_COLOUR)
        im = ax.imshow(omega, origin="lower", aspect="equal", cmap=cmap, vmin=-limit, vmax=limit)
        add_panel_colorbar(ax, im, r"$\omega_z$")
        ax.set_title(f"Vorticity  t={timestep}")
        ax.set_xlabel("x")
        ax.set_ylabel("y")
