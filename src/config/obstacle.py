"""``[obstacle]``: the interior obstacle's geometry, its validation and its solid-cell mask.

The mask depends on the section and ``grid_shape`` alone and never changes during
a run, so it belongs to the configuration, not to the obstacle operator package.
"""

from __future__ import annotations
from typing import TYPE_CHECKING
from typing import Any
import jax.numpy as jnp
from src.config._checks import registered_names
from src.config.boundary import Edge
from src.config.defaults import DEFAULT_OBSTACLE_SHAPE
from src.config.defaults import OBSTACLE_PARAMETERS

if TYPE_CHECKING:
    from src.config.simulation_config import SimulationConfig

#: The parameters a shape requires besides ``center_x``, ``center_y`` and ``radius``.
_SHAPE_REQUIRED_KEYS: dict[str, tuple[str, ...]] = {"coated_circle": ("particle_count", "particle_radius")}


def complete_obstacle(section: dict[str, Any] | None) -> dict[str, Any] | None:
    """*section* with its shape and that shape's optional parameters filled in; ``None`` without an obstacle."""
    if section is None:
        return None
    shape = section.get("shape", DEFAULT_OBSTACLE_SHAPE)
    return {"shape": shape, **OBSTACLE_PARAMETERS.get(shape, {}), **section}


def _validate_particles(section: dict[str, Any]) -> None:
    """The particles of a ``coated_circle``: a positive whole count, each smaller than the cylinder."""
    missing = [key for key in _SHAPE_REQUIRED_KEYS.get(section["shape"], ()) if key not in section]
    if missing:
        msg = f"obstacle shape '{section['shape']}' requires {missing}"
        raise ValueError(msg)
    if "particle_count" not in section:
        return
    count = section["particle_count"]
    if isinstance(count, bool) or not isinstance(count, int) or count < 1:
        msg = f"obstacle particle_count must be a positive integer, got {count!r}"
        raise ValueError(msg)
    if not 0 < section["particle_radius"] < section["radius"]:
        msg = (
            "obstacle particle_radius must be positive and smaller than radius, "
            f"got particle_radius={section['particle_radius']}, radius={section['radius']}"
        )
        raise ValueError(msg)


def _outer_radius(section: dict[str, Any]) -> float:
    """The radius of the circle that holds the whole obstacle: the particles stand out of a coated circle."""
    return section["radius"] + section.get("particle_radius", 0.0)


def validate_obstacle(config: SimulationConfig) -> None:
    """Validate the obstacle geometry against the grid and the boundary topology."""
    section = config.obstacle
    if section is None:
        return

    valid_shapes = registered_names("src.operators.obstacle", "obstacle")
    if section["shape"] not in valid_shapes:
        msg = f"obstacle shape must be one of {sorted(valid_shapes)}, got '{section['shape']}'"
        raise ValueError(msg)

    nx, ny, nz = config.grid_shape[:3]
    if nz > 1:
        msg = "[obstacle] only supports 2D grids (nz=1)"
        raise ValueError(msg)

    cx = section.get("center_x")
    cy = section.get("center_y")
    radius = section.get("radius")
    if radius is None or radius <= 0:
        msg = f"obstacle radius must be positive, got {radius}"
        raise ValueError(msg)
    if cx is None or cy is None:
        msg = f"obstacle requires center_x and center_y, got center_x={cx}, center_y={cy}"
        raise ValueError(msg)
    _validate_particles(section)
    radius = _outer_radius(section)
    if not (radius <= cx <= nx - 1 - radius):
        msg = f"obstacle x-extent [{cx - radius}, {cx + radius}] must fit within grid x in [0, {nx - 1}]"
        raise ValueError(msg)
    if not (radius + 1 <= cy <= ny - 1 - radius - 1):
        msg = (
            "obstacle must keep >=1 cell clearance from the top/bottom edges, "
            f"got center_y={cy}, radius={radius}, ny={ny}"
        )
        raise ValueError(msg)

    edges = config.boundary_conditions
    assert edges is not None  # noqa: S101 - complete_boundary_conditions fills it in
    if edges[Edge.LEFT] != "periodic" and cx - radius <= 1:
        msg = f"obstacle must keep >1 cell clearance from a non-periodic left edge, got cx={cx}, radius={radius}"
        raise ValueError(msg)
    if edges[Edge.RIGHT] != "periodic" and cx + radius >= nx - 2:
        msg = f"obstacle must keep >1 cell clearance from a non-periodic right edge, got cx={cx}, radius={radius}"
        raise ValueError(msg)


def obstacle_mask(config: SimulationConfig) -> jnp.ndarray | None:
    """Boolean solid-cell mask, shape ``(nx, ny, nz, 1, 1)``; ``None`` without an obstacle."""
    if config.obstacle is None:
        return None
    from src.operators.obstacle import build_obstacle_mask_fn

    nx, ny, nz = config.grid_shape[:3]
    mask = build_obstacle_mask_fn(config.obstacle["shape"])(config.obstacle, (nx, ny, nz))
    return jnp.asarray(mask, dtype=bool)
