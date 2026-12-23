"""Non-Newtonian Fluidized-Bed Multiphase CFD Toolkit (nnfb_toolkit)."""

from .rheology import (
    BinghamModel,
    CarreauYasudaModel,
    HerschelBulkleyModel,
    PowerLawModel,
    RheologyFitResult,
    bed_effective_shear_rate,
    fit_rheology_models,
    metzner_reed_reynolds,
)
from .drag import (
    drag_coeff_power_law_sphere,
    drag_coeff_schiller_naumann,
    ergun_exchange_coeff,
    gidaspow_exchange_coeff,
    huilin_gidaspow_exchange_coeff,
    particle_reynolds_power_law,
    power_law_stokes_correction,
    syamlal_obrien_exchange_coeff,
    terminal_velocity,
    wen_yu_exchange_coeff,
)
from .fluidization import (
    CollectorMetrics,
    FluidizationPoint,
    ThreePhaseBedState,
    evaluate_liquid_collector,
    minimum_fluidization_velocity,
    modified_ergun_pressure_gradient,
    richardson_zaki_expansion,
    richardson_zaki_exponent,
    three_phase_bed_state,
)

__version__ = "0.1.0"

__all__ = [
    "PowerLawModel",
    "BinghamModel",
    "HerschelBulkleyModel",
    "CarreauYasudaModel",
    "RheologyFitResult",
    "fit_rheology_models",
    "metzner_reed_reynolds",
    "bed_effective_shear_rate",
    "particle_reynolds_power_law",
    "power_law_stokes_correction",
    "drag_coeff_schiller_naumann",
    "drag_coeff_power_law_sphere",
    "ergun_exchange_coeff",
    "wen_yu_exchange_coeff",
    "gidaspow_exchange_coeff",
    "huilin_gidaspow_exchange_coeff",
    "syamlal_obrien_exchange_coeff",
    "terminal_velocity",
    "FluidizationPoint",
    "ThreePhaseBedState",
    "CollectorMetrics",
    "modified_ergun_pressure_gradient",
    "minimum_fluidization_velocity",
    "richardson_zaki_exponent",
    "richardson_zaki_expansion",
    "three_phase_bed_state",
    "evaluate_liquid_collector",
]
