"""Coated circular obstacle mask — a cylinder with smaller particles on its surface.

Builds a static boolean solid-cell mask, evaluated once at setup time with plain
numpy: the cylinder of ``radius`` and ``particle_count`` particles of
``particle_radius``, their centres on the cylinder's surface, spaced evenly in
angle from ``particle_phase_deg``. Each particle stands ``particle_radius`` out
of the surface.
"""

from __future__ import annotations
from typing import Any
import numpy as np
from src.registry import obstacle_operator


@obstacle_operator(name="coated_circle")
def build_coated_circle_mask(
    params: dict[str, Any],
    grid_shape: tuple[int, int, int],
) -> np.ndarray:
    """Build a boolean solid-cell mask for a cylinder with particles on its surface.

    Args:
        params: The validated ``[obstacle]`` section: ``center_x``, ``center_y``,
            ``radius``, ``particle_count``, ``particle_radius`` and
            ``particle_phase_deg`` (lattice units and degrees).
        grid_shape: Spatial dimensions ``(nx, ny, nz)``.

    Returns:
        Boolean array, shape ``(nx, ny, nz, 1, 1)``. ``True`` marks solid cells.

    Raises:
        ValueError: If ``nz > 1``; this obstacle shape is 2D-only.
    """
    nx, ny, nz = grid_shape[:3]
    if nz > 1:
        msg = f"coated_circle obstacle only supports 2D grids (nz=1), got nz={nz}"
        raise ValueError(msg)

    cx, cy = float(params["center_x"]), float(params["center_y"])
    radius = float(params["radius"])
    particle_radius = float(params["particle_radius"])
    angles = np.deg2rad(float(params["particle_phase_deg"])) + 2.0 * np.pi * np.arange(
        int(params["particle_count"])
    ) / int(params["particle_count"])

    xx, yy = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
    solid = (xx - cx) ** 2 + (yy - cy) ** 2 <= radius**2
    for angle in angles:
        px, py = cx + radius * np.cos(angle), cy + radius * np.sin(angle)
        solid |= (xx - px) ** 2 + (yy - py) ** 2 <= particle_radius**2

    return solid.reshape(nx, ny, 1, 1, 1)
