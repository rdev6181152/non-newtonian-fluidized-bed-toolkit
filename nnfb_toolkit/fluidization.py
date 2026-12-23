"""Two-phase and three-phase non-Newtonian fluidized/ebullated-bed hydrodynamics.

Implements modified Ergun pressure gradient for power-law liquids, minimum
fluidization velocity (U_mf) solver, Richardson-Zaki bed expansion, three-phase
gas-liquid-solid phase holdup & hydrostatic balance, and internal liquid
collector performance analysis.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

from scipy.optimize import brentq

from .drag import particle_reynolds_power_law, terminal_velocity
from .rheology import bed_effective_shear_rate


@dataclass(frozen=True)
class FluidizationPoint:
    """Hydrodynamic conditions at incipient (minimum) fluidization."""

    u_mf: float
    dp_dl_mf: float
    re_p_mf: float
    mu_eff_mf: float
    gamma_w_mf: float


@dataclass(frozen=True)
class ThreePhaseBedState:
    """Three-phase (gas-liquid-solid) fluidized/ebullated-bed hydrodynamic state."""

    eps_g: float
    eps_l: float
    eps_s: float
    bed_height: float
    expansion_ratio: float
    hydrostatic_dp_dl: float
    mixture_density: float


@dataclass(frozen=True)
class CollectorMetrics:
    """Separation performance metrics for an internal Y-shaped liquid collector."""

    liquid_collection_efficiency: float
    recycle_ratio: float
    gas_carryover_fraction: float
    solid_carryover_fraction: float
    liquid_purity_mass_fraction: float


def modified_ergun_pressure_gradient(
    u_l: float,
    d_p: float,
    voidage: float,
    rho_l: float,
    K: float,
    n: float = 1.0,
) -> float:
    """Modified Ergun pressure gradient dP/dL [Pa/m] for a power-law fluid in a packed bed.

    Follows Christopher & Middleman (1965) / Chhabra et al. (2001):
        mu_eff = K * ((3n + 1) / (4n))^n * (12 * (1 - eps) * U_l / (eps^2 * d_p))^(n - 1)
        dP/dL  = 150 * ((1 - eps)^2 / eps^3) * (mu_eff * U_l / d_p^2)
                 + 1.75 * ((1 - eps) / eps^3) * (rho_l * U_l^2 / d_p)

    Reduces identically to the classic Newtonian Ergun equation when n = 1, K = mu.
    """
    if u_l < 0.0:
        raise ValueError("Superficial liquid velocity u_l must be non-negative.")
    if d_p <= 0.0 or rho_l <= 0.0 or K <= 0.0 or n <= 0.0 or not (0.0 < voidage < 1.0):
        raise ValueError("Require d_p, rho_l, K, n > 0 and 0 < voidage < 1.")
    if u_l == 0.0:
        return 0.0

    alpha_s = 1.0 - voidage
    if math.isclose(n, 1.0, rel_tol=1e-12, abs_tol=1e-12):
        mu_eff = K
    else:
        rm_factor = (3.0 * n + 1.0) / (4.0 * n)
        capillary_rate = (12.0 * alpha_s * u_l) / ((voidage**2) * d_p)
        mu_eff = K * (rm_factor**n) * (capillary_rate ** (n - 1.0))

    viscous = 150.0 * (alpha_s**2 / (voidage**3)) * (mu_eff * u_l / (d_p**2))
    inertial = 1.75 * (alpha_s / (voidage**3)) * (rho_l * (u_l**2) / d_p)
    return float(viscous + inertial)


def minimum_fluidization_velocity(
    d_p: float,
    rho_s: float,
    rho_l: float,
    K: float,
    n: float = 1.0,
    voidage_mf: float = 0.42,
    g: float = 9.81,
) -> FluidizationPoint:
    """Solve minimum fluidization velocity U_mf [m/s] for Newtonian or power-law liquids.

    Solves modified_ergun_pressure_gradient(U_mf) = (1 - eps_mf) * (rho_s - rho_l) * g.
    """
    if rho_s <= rho_l:
        raise ValueError("Solid density rho_s must exceed liquid density rho_l.")
    if not (0.0 < voidage_mf < 1.0):
        raise ValueError("voidage_mf must be between 0 and 1.")

    target_dp_dl = (1.0 - voidage_mf) * (rho_s - rho_l) * g

    def residual(u: float) -> float:
        return modified_ergun_pressure_gradient(u, d_p, voidage_mf, rho_l, K, n) - target_dp_dl

    u_low, u_high = 1e-10, 10.0
    while residual(u_low) > 0.0:
        u_low *= 0.1
    while residual(u_high) < 0.0:
        u_high *= 2.0

    u_mf = float(brentq(residual, u_low, u_high, xtol=1e-12, rtol=1e-12))
    re_p_mf = particle_reynolds_power_law(rho_l, u_mf, d_p, K, n)
    gamma_w = bed_effective_shear_rate(u_mf, d_p, voidage_mf, n=n)
    mu_eff = K if math.isclose(n, 1.0) else K * (((3.0 * n + 1.0) / (4.0 * n)) ** n) * (
        (12.0 * (1.0 - voidage_mf) * u_mf / ((voidage_mf**2) * d_p)) ** (n - 1.0)
    )
    return FluidizationPoint(
        u_mf=u_mf,
        dp_dl_mf=float(target_dp_dl),
        re_p_mf=re_p_mf,
        mu_eff_mf=float(mu_eff),
        gamma_w_mf=gamma_w,
    )


def richardson_zaki_exponent(re_t: float) -> float:
    """Garside & Al-Dibouni (1977) smooth correlation for Richardson-Zaki exponent n_RZ.

    (5.1 - n_RZ) / (n_RZ - 2.7) = 0.1 * Re_t^0.9
    Smoothly spans Stokes (n_RZ -> 5.1) to Newton's law regime (n_RZ -> 2.7).
    """
    if re_t <= 0.0:
        raise ValueError("Terminal Reynolds number re_t must be strictly positive.")
    term = 0.1 * (re_t**0.9)
    return float((5.1 + 2.7 * term) / (1.0 + term))


def richardson_zaki_expansion(
    u_l: float,
    d_p: float,
    rho_s: float,
    rho_l: float,
    K: float,
    n: float = 1.0,
    h_0: float = 0.5,
    voidage_0: float = 0.42,
    g: float = 9.81,
) -> dict[str, float]:
    """Compute liquid-solid fluidized-bed voidage and expanded bed height.

    Uses Richardson-Zaki (1954): U_l / U_t = eps^(n_RZ), with H = H_0 * (1 - eps_0) / (1 - eps).
    """
    if u_l <= 0.0 or h_0 <= 0.0 or not (0.0 < voidage_0 < 1.0):
        raise ValueError("Require u_l > 0, h_0 > 0, and 0 < voidage_0 < 1.")
    u_t = terminal_velocity(d_p, rho_s, rho_l, K, n=n, g=g)
    if u_l >= u_t:
        raise ValueError(f"Superficial velocity ({u_l:.4g} m/s) >= terminal velocity ({u_t:.4g} m/s); bed elutriates.")
    re_t = particle_reynolds_power_law(rho_l, u_t, d_p, K, n=n)
    n_rz = richardson_zaki_exponent(re_t)
    eps = max((u_l / u_t) ** (1.0 / n_rz), voidage_0)
    h_exp = h_0 * (1.0 - voidage_0) / (1.0 - eps)
    return {
        "u_t": u_t,
        "re_t": re_t,
        "n_rz": n_rz,
        "voidage": float(eps),
        "expanded_height": float(h_exp),
        "expansion_ratio": float(h_exp / h_0),
    }


def three_phase_bed_state(
    eps_g: float,
    eps_s: float,
    rho_g: float,
    rho_l: float,
    rho_s: float,
    h_0: float,
    eps_s0: float,
    g: float = 9.81,
) -> ThreePhaseBedState:
    """Compute closed three-phase (gas-liquid-solid) bed holdups and hydrostatic gradient.

    Enforces eps_g + eps_l + eps_s = 1 and solid inventory conservation:
        H * eps_s = H_0 * eps_s0.
    """
    if eps_g < 0.0 or eps_s <= 0.0 or (eps_g + eps_s) >= 1.0:
        raise ValueError("Require eps_g >= 0, eps_s > 0, and eps_g + eps_s < 1.")
    if h_0 <= 0.0 or not (0.0 < eps_s0 < 1.0):
        raise ValueError("Require h_0 > 0 and 0 < eps_s0 < 1.")
    eps_l = 1.0 - eps_g - eps_s
    bed_height = h_0 * (eps_s0 / eps_s)
    rho_mix = eps_g * rho_g + eps_l * rho_l + eps_s * rho_s
    dp_dl = rho_mix * g
    return ThreePhaseBedState(
        eps_g=float(eps_g),
        eps_l=float(eps_l),
        eps_s=float(eps_s),
        bed_height=float(bed_height),
        expansion_ratio=float(bed_height / h_0),
        hydrostatic_dp_dl=float(dp_dl),
        mixture_density=float(rho_mix),
    )


def evaluate_liquid_collector(
    m_dot_l_in: float,
    m_dot_g_in: float,
    m_dot_l_collected: float,
    m_dot_g_collected: float = 0.0,
    m_dot_s_collected: float = 0.0,
    m_dot_s_bed_circulation: float = 1.0,
) -> CollectorMetrics:
    """Evaluate phase-separation efficiency for an internal Y-shaped liquid collector.

    Designed for post-processing ANSYS Fluent / OpenFOAM mass-flux monitors at
    the liquid recycle collector outlet of a three-phase ebullated/fluidized bed.
    """
    if m_dot_l_in <= 0.0 or m_dot_g_in < 0.0 or m_dot_s_bed_circulation <= 0.0:
        raise ValueError("Inlet liquid and solid reference rates must be positive; gas >= 0.")
    if any(v < 0.0 for v in (m_dot_l_collected, m_dot_g_collected, m_dot_s_collected)):
        raise ValueError("Collected mass flow rates must be non-negative.")

    eta_l = m_dot_l_collected / m_dot_l_in
    recycle_ratio = m_dot_l_collected / max(m_dot_l_in - m_dot_l_collected, 1e-12) if m_dot_l_collected < m_dot_l_in else float("inf")
    gas_carryover = (m_dot_g_collected / m_dot_g_in) if m_dot_g_in > 0.0 else 0.0
    solid_carryover = m_dot_s_collected / m_dot_s_bed_circulation
    total_collected = m_dot_l_collected + m_dot_g_collected + m_dot_s_collected
    purity = (m_dot_l_collected / total_collected) if total_collected > 0.0 else 0.0
    return CollectorMetrics(
        liquid_collection_efficiency=float(eta_l),
        recycle_ratio=float(recycle_ratio),
        gas_carryover_fraction=float(gas_carryover),
        solid_carryover_fraction=float(solid_carryover),
        liquid_purity_mass_fraction=float(purity),
    )
