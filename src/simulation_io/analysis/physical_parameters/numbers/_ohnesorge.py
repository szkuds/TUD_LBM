"""Ohnesorge number: viscous forces against inertia and surface tension."""

from __future__ import annotations
from typing import TYPE_CHECKING
from src.registry import dimensionless_operator

if TYPE_CHECKING:
    from src.simulation_io.analysis.physical_parameters._inputs import DimensionlessInputs


@dimensionless_operator(
    name="oh",
    label=r"$\mathrm{Oh}$",
    row_label="Oh (Ohnesorge number):",
    formula="μ/sqrt(ρ_l*γ*L), μ=ρ_l*ν",
    order=10,
    needs_gravity=False,
)
def ohnesorge_number(inputs: DimensionlessInputs) -> float | None:
    """Oh = μ / sqrt(γ·L·ρ_l) with the dynamic viscosity μ = ρ_l·ν, so ν·sqrt(ρ_l/(γ·L)).

    ``nu`` is the kinematic viscosity. Dividing it, rather than ``μ``, by
    ``sqrt(ρ_l·γ·L)`` is exact only at ``ρ_l = 1`` (every double-well run) and
    is ``ρ_l`` times too small otherwise (a CS liquid at 12.18).
    """
    denominator = inputs.gamma * inputs.length * inputs.rho_l
    if denominator <= 0.0:
        return None
    return inputs.rho_l * inputs.nu / denominator**0.5
