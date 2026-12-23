"""Single-sphere drag, Euler-Euler interphase momentum exchange, and terminal velocity.

Includes standard ANSYS Fluent / OpenFOAM / MFiX fluidized-bed drag closures
(Ergun, Wen-Yu, Gidaspow, Huilin-Gidaspow smooth blend, Syamlal-O'Brien) and
non-Newtonian power-law sphere drag (Renaud, Mauret & Chhabra 2004).
"""

from __future__ import annotations

import math
from typing import Optional

from scipy.optimize import brentq


def particle_reynolds_power_law(
    rho_f: float,
    u_rel: float,
    d_p: float,
    K: float,
    n: float = 1.0,
) -> float:
    """Generalized particle Reynolds number for a sphere in a power-law fluid.

    Re_p = rho_f * u_rel^(2 - n) * d_p^n / K
    Reduces to rho_f * u_rel * d_p / mu when n = 1, K = mu.
    """
    if rho_f <= 0.0 or d_p <= 0.0 or K <= 0.0 or n <= 0.0:
        raise ValueError("rho_f, d_p, K, and n must be strictly positive.")
    if u_rel < 0.0:
        raise ValueError("Relative velocity u_rel must be non-negative.")
    if u_rel == 0.0:
        return 0.0
    return float(rho_f * (u_rel ** (2.0 - n)) * (d_p**n) / K)


def power_law_stokes_correction(n: float) -> float:
    """Creeping-flow drag correction factor X(n) for a sphere in a power-law fluid.

    Renaud, Mauret & Chhabra (2004), Can. J. Chem. Eng. 82(5), 1066-1070:
        X(n) = 6^((n - 1) / 2) * (3 / (n^2 + n + 1))^(n + 1)

    Satisfies X(1) = 1.0 exactly (Stokes limit), X(n) > 1 for shear-thinning
    (n < 1), and X(n) < 1 for shear-thickening (n > 1). Valid for 0.2 <= n <= 1.8.
    """
    if not (0.15 <= n <= 2.0):
        raise ValueError("Flow behavior index n should lie within [0.15, 2.0].")
    return float((6.0 ** ((n - 1.0) / 2.0)) * ((3.0 / (n * n + n + 1.0)) ** (n + 1.0)))


def drag_coeff_schiller_naumann(re_p: float) -> float:
    """Schiller-Naumann (1933) sphere drag coefficient (ANSYS Fluent / OpenFOAM standard)."""
    if re_p <= 0.0:
        raise ValueError("Particle Reynolds number re_p must be strictly positive.")
    if re_p <= 1000.0:
        return float((24.0 / re_p) * (1.0 + 0.15 * (re_p**0.687)))
    return 0.44


def drag_coeff_power_law_sphere(re_p: float, n: float = 1.0) -> float:
    """Sphere drag coefficient in a power-law non-Newtonian fluid.

    Combines the Renaud-Mauret-Chhabra (2004) creeping-flow factor X(n) with
    a Schiller-Naumann-consistent inertial transition that recovers exact
    Schiller-Naumann drag when n = 1.0.
    """
    if re_p <= 0.0:
        raise ValueError("Particle Reynolds number re_p must be strictly positive.")
    if math.isclose(n, 1.0, rel_tol=1e-12, abs_tol=1e-12):
        return drag_coeff_schiller_naumann(re_p)
    x_n = power_law_stokes_correction(n)
    cd_stokes_nn = (24.0 / re_p) * x_n
    if re_p <= 1000.0:
        return float(cd_stokes_nn * (1.0 + 0.15 * (re_p**0.687)))
    return 0.44


def ergun_exchange_coeff(
    voidage: float,
    d_p: float,
    rho_f: float,
    mu_eff: float,
    u_rel: float,
) -> float:
    """Ergun (1952) dense-phase interphase momentum exchange coefficient beta [kg/(m^3.s)].

    beta_Ergun = 150 * ((1 - eps)^2 * mu_eff) / (eps * d_p^2)
                 + 1.75 * (rho_f * (1 - eps) * u_rel) / d_p
    """
    if not (0.0 < voidage < 1.0):
        raise ValueError("Voidage must satisfy 0 < voidage < 1.")
    if d_p <= 0.0 or rho_f <= 0.0 or mu_eff <= 0.0 or u_rel < 0.0:
        raise ValueError("d_p, rho_f, mu_eff must be > 0 and u_rel >= 0.")
    alpha_s = 1.0 - voidage
    viscous = 150.0 * (alpha_s**2) * mu_eff / (voidage * (d_p**2))
    inertial = 1.75 * rho_f * alpha_s * u_rel / d_p
    return float(viscous + inertial)


def wen_yu_exchange_coeff(
    voidage: float,
    d_p: float,
    rho_f: float,
    mu_eff: float,
    u_rel: float,
    n: float = 1.0,
) -> float:
    """Wen-Yu (1966) dilute-phase interphase momentum exchange coefficient beta [kg/(m^3.s)].

    beta_WenYu = 0.75 * C_D * (voidage * (1 - voidage) * rho_f * u_rel / d_p) * voidage^(-2.65)
    """
    if not (0.0 < voidage < 1.0):
        raise ValueError("Voidage must satisfy 0 < voidage < 1.")
    if d_p <= 0.0 or rho_f <= 0.0 or mu_eff <= 0.0 or u_rel < 0.0:
        raise ValueError("d_p, rho_f, mu_eff must be > 0 and u_rel >= 0.")
    alpha_s = 1.0 - voidage
    if u_rel == 0.0:
        # Exact Stokes creeping limit: 0.75 * (24 * X(n) / (rho_f * voidage * u_rel * d_p / mu_eff)) * ...
        x_n = power_law_stokes_correction(n) if not math.isclose(n, 1.0) else 1.0
        return float(18.0 * x_n * alpha_s * mu_eff * (voidage**-2.65) / (d_p**2))
    re_p = rho_f * voidage * u_rel * d_p / mu_eff
    c_d = drag_coeff_power_law_sphere(re_p, n=n)
    return float(0.75 * c_d * voidage * alpha_s * rho_f * u_rel * (voidage**-2.65) / d_p)


def gidaspow_exchange_coeff(
    voidage: float,
    d_p: float,
    rho_f: float,
    mu_eff: float,
    u_rel: float,
    n: float = 1.0,
) -> float:
    """Classic Gidaspow (1994) hybrid drag model switching at voidage = 0.8."""
    if voidage <= 0.8:
        return ergun_exchange_coeff(voidage, d_p, rho_f, mu_eff, u_rel)
    return wen_yu_exchange_coeff(voidage, d_p, rho_f, mu_eff, u_rel, n=n)


def huilin_gidaspow_exchange_coeff(
    voidage: float,
    d_p: float,
    rho_f: float,
    mu_eff: float,
    u_rel: float,
    n: float = 1.0,
) -> float:
    """Huilin-Gidaspow (2003) smooth-blended interphase drag coefficient [kg/(m^3.s)].

    Eliminates the sharp discontinuity of classic Gidaspow at eps = 0.8 via:
        psi = 0.5 + arctan(150 * 1.75 * (eps - 0.8)) / pi
        beta = (1 - psi) * beta_Ergun + psi * beta_WenYu
    """
    psi = 0.5 + math.atan(150.0 * 1.75 * (voidage - 0.8)) / math.pi
    beta_ergun = ergun_exchange_coeff(voidage, d_p, rho_f, mu_eff, u_rel)
    beta_wen_yu = wen_yu_exchange_coeff(voidage, d_p, rho_f, mu_eff, u_rel, n=n)
    return float((1.0 - psi) * beta_ergun + psi * beta_wen_yu)


def syamlal_obrien_exchange_coeff(
    voidage: float,
    d_p: float,
    rho_f: float,
    mu_eff: float,
    u_rel: float,
) -> float:
    """Syamlal-O'Brien (1989) interphase drag coefficient [kg/(m^3.s)] (MFiX / Fluent standard)."""
    if not (0.0 < voidage < 1.0):
        raise ValueError("Voidage must satisfy 0 < voidage < 1.")
    if d_p <= 0.0 or rho_f <= 0.0 or mu_eff <= 0.0 or u_rel <= 0.0:
        raise ValueError("Require d_p, rho_f, mu_eff, u_rel > 0.")

    alpha_s = 1.0 - voidage
    re_s = rho_f * u_rel * d_p / mu_eff
    a_val = voidage**4.14
    b_val = 0.8 * (voidage**1.28) if voidage <= 0.85 else (voidage**2.65)
    v_rs = 0.5 * (
        a_val
        - 0.06 * re_s
        + math.sqrt((0.06 * re_s) ** 2 + 0.12 * re_s * (2.0 * b_val - a_val) + a_val**2)
    )
    re_eff = re_s / v_rs
    c_d = (0.63 + 4.8 / math.sqrt(re_eff)) ** 2
    return float(0.75 * alpha_s * voidage * rho_f * c_d * u_rel / (v_rs * v_rs * d_p))


def terminal_velocity(
    d_p: float,
    rho_s: float,
    rho_f: float,
    K: float,
    n: float = 1.0,
    g: float = 9.81,
    u_bounds: Optional[tuple[float, float]] = None,
) -> float:
    """Solve exact single-sphere terminal settling velocity U_t [m/s] in a power-law fluid.

    Balances buoyancy against drag:
        (4/3) * d_p * (rho_s - rho_f) * g = rho_f * U_t^2 * C_D(Re_p(U_t), n)
    """
    if d_p <= 0.0 or rho_f <= 0.0 or K <= 0.0 or n <= 0.0 or g <= 0.0:
        raise ValueError("Physical parameters must be strictly positive.")
    if rho_s <= rho_f:
        raise ValueError("Particle density rho_s must exceed fluid density rho_f for settling.")

    rhs_buoyancy = (4.0 / 3.0) * d_p * (rho_s - rho_f) * g

    def residual(u: float) -> float:
        re_p = particle_reynolds_power_law(rho_f, u, d_p, K, n)
        c_d = drag_coeff_power_law_sphere(re_p, n=n)
        return rho_f * (u**2) * c_d - rhs_buoyancy

    u_low, u_high = u_bounds if u_bounds is not None else (1e-9, 1e3)
    while residual(u_low) > 0.0:
        u_low *= 0.1
    while residual(u_high) < 0.0:
        u_high *= 2.0

    return float(brentq(residual, u_low, u_high, xtol=1e-12, rtol=1e-12))
