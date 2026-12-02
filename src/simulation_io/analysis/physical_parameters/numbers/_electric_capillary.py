"""Electric capillary number: electrostatic stress against interfacial stress"""

from __future__ import annotations
import math
from typing import TYPE_CHECKING
from typing import NamedTuple

from scipy.ndimage import labeled_comprehension

from src.registry import dimensionless_operator

if TYPE_CHECKING:
    from src.simulation_io.analysis.physical_parameters._inputs import DimensionlessInputs

@dimensionless_operator(
    name="Ce",
    label=r"$\mathrm{Ce}$",
    row_label="Ce (Electric capillary number):",
    formula = "(εₑₓΔU²L)/γH²",
    order=25,
    needs_gravity=False,
)

def _electric_capillary_number(inputs: DimensionlessInputs)-> float | None:
    "(εₑₓₜV₀²L)/γH²"
    if inputs.domain is None:
        return None

    H = inputs.domain[1]
    numerator = inputs.epsilon_ext*(inputs.delta_V**2)*inputs.length
    denominator = inputs.gamma*H*H
    return numerator / denominator
