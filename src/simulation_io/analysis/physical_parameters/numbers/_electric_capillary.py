"""Electric capillary number: electrostatic stress against interfacial stress."""

from __future__ import annotations
from typing import TYPE_CHECKING
from src.registry import dimensionless_operator

if TYPE_CHECKING:
    from src.simulation_io.analysis.physical_parameters._inputs import DimensionlessInputs


@dimensionless_operator(
    name="Ce",
    label=r"$\mathrm{Ce}$",
    row_label="Ce (Electric capillary number):",
    formula="(εₑₓΔU²L)/γH²",
    order=25,
    needs_gravity=False,
)
def _electric_capillary_number(inputs: DimensionlessInputs) -> float | None:
    """Ce = eps_ext dU^2 L / (gamma H^2), with H the plate distance."""
    # No electric field, or a single-phase run (one fluid: no external permittivity, no interface).
    if inputs.domain is None or inputs.epsilon_ext is None or inputs.delta_voltage is None:
        return None

    plate_distance = inputs.domain[1]
    numerator = inputs.epsilon_ext * (inputs.delta_voltage**2) * inputs.length
    denominator = inputs.gamma * plate_distance**2
    return numerator / denominator
