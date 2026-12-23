"""Non-Newtonian constitutive rheology models and nonlinear parameter fitting.

Implements CFD-ready rheological models (with optional viscosity caps and
Papanastasiou exponential regularization for yield-stress fluids) along with
generalized Metzner-Reed Reynolds number and packed/fluidized-bed wall shear
rate estimators.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
from scipy.optimize import curve_fit

ArrayLike = Union[float, np.ndarray]


def _as_array(x: ArrayLike) -> Tuple[np.ndarray, bool]:
    is_scalar = np.isscalar(x)
    arr = np.asarray(x, dtype=float)
    if np.any(arr < 0.0):
        raise ValueError("Shear rate must be non-negative.")
    return arr, is_scalar


def _format_out(arr: np.ndarray, is_scalar: bool) -> ArrayLike:
    return float(arr) if is_scalar else arr


@dataclass(frozen=True)
class PowerLawModel:
    """Ostwald-de Waele power-law fluid: tau = K * gamma_dot**n.

    Parameters
    ----------
    K : float
        Flow consistency index [Pa.s^n].
    n : float
        Flow behavior index [-]. n < 1 shear-thinning, n = 1 Newtonian, n > 1 shear-thickening.
    mu_min : float, optional
        Lower apparent viscosity bound [Pa.s] (for CFD stability).
    mu_max : float, optional
        Upper apparent viscosity bound [Pa.s] (for CFD stability).
    gamma_eps : float
        Small shear-rate floor [1/s] preventing singularity at zero shear when n < 1.
    """

    K: float
    n: float
    mu_min: Optional[float] = None
    mu_max: Optional[float] = None
    gamma_eps: float = 1e-9

    def __post_init__(self) -> None:
        if self.K <= 0.0:
            raise ValueError("Consistency index K must be positive.")
        if self.n <= 0.0:
            raise ValueError("Flow behavior index n must be positive.")

    def apparent_viscosity(self, gamma_dot: ArrayLike) -> ArrayLike:
        g, is_scalar = _as_array(gamma_dot)
        g_safe = np.maximum(g, self.gamma_eps)
        mu = self.K * np.power(g_safe, self.n - 1.0)
        if self.mu_min is not None:
            mu = np.maximum(mu, self.mu_min)
        if self.mu_max is not None:
            mu = np.minimum(mu, self.mu_max)
        return _format_out(mu, is_scalar)

    def shear_stress(self, gamma_dot: ArrayLike) -> ArrayLike:
        g, is_scalar = _as_array(gamma_dot)
        mu = np.asarray(self.apparent_viscosity(g), dtype=float)
        tau = np.where(g == 0.0, 0.0, mu * g)
        return _format_out(tau, is_scalar)


@dataclass(frozen=True)
class BinghamModel:
    """Papanastasiou-regularized Bingham plastic fluid.

    tau = mu_p * gamma_dot + tau_0 * (1 - exp(-m * gamma_dot))

    As regularization parameter m -> infinity, recovers the exact Bingham model
    while remaining infinitely differentiable and finite at gamma_dot = 0:
    mu_app(0) = mu_p + m * tau_0.
    """

    tau_0: float
    mu_p: float
    m: float = 100.0

    def __post_init__(self) -> None:
        if self.tau_0 < 0.0:
            raise ValueError("Yield stress tau_0 must be non-negative.")
        if self.mu_p <= 0.0:
            raise ValueError("Plastic viscosity mu_p must be positive.")
        if self.m <= 0.0:
            raise ValueError("Papanastasiou regularization parameter m must be positive.")

    def apparent_viscosity(self, gamma_dot: ArrayLike) -> ArrayLike:
        g, is_scalar = _as_array(gamma_dot)
        # Use exact Taylor limit (1 - exp(-m*g)) / g -> m as g -> 0
        ratio = np.where(g > 1e-12, -np.expm1(-self.m * g) / np.where(g > 1e-12, g, 1.0), self.m)
        mu = self.mu_p + self.tau_0 * ratio
        return _format_out(mu, is_scalar)

    def shear_stress(self, gamma_dot: ArrayLike) -> ArrayLike:
        g, is_scalar = _as_array(gamma_dot)
        tau = self.mu_p * g + self.tau_0 * (-np.expm1(-self.m * g))
        return _format_out(tau, is_scalar)


@dataclass(frozen=True)
class HerschelBulkleyModel:
    """Papanastasiou-regularized Herschel-Bulkley yield-stress fluid.

    tau = K * gamma_dot**n + tau_0 * (1 - exp(-m * gamma_dot))

    Supports ANSYS Fluent-style critical shear-rate cap (gamma_c) on the
    power-law viscosity term for bounded zero-shear viscosity in CFD cells.
    """

    tau_0: float
    K: float
    n: float
    m: float = 100.0
    gamma_c: float = 1e-4

    def __post_init__(self) -> None:
        if self.tau_0 < 0.0:
            raise ValueError("Yield stress tau_0 must be non-negative.")
        if self.K <= 0.0 or self.n <= 0.0:
            raise ValueError("K and n must be positive.")
        if self.m <= 0.0 or self.gamma_c <= 0.0:
            raise ValueError("Regularization parameters m and gamma_c must be positive.")

    def apparent_viscosity(self, gamma_dot: ArrayLike) -> ArrayLike:
        g, is_scalar = _as_array(gamma_dot)
        g_cap = np.maximum(g, self.gamma_c)
        ratio = np.where(g > 1e-12, -np.expm1(-self.m * g) / np.where(g > 1e-12, g, 1.0), self.m)
        mu = self.K * np.power(g_cap, self.n - 1.0) + self.tau_0 * ratio
        return _format_out(mu, is_scalar)

    def shear_stress(self, gamma_dot: ArrayLike) -> ArrayLike:
        g, is_scalar = _as_array(gamma_dot)
        mu = np.asarray(self.apparent_viscosity(g), dtype=float)
        tau = np.where(g == 0.0, 0.0, mu * g)
        return _format_out(tau, is_scalar)


@dataclass(frozen=True)
class CarreauYasudaModel:
    """Carreau-Yasuda bounded non-Newtonian viscosity model.

    mu_app = mu_inf + (mu_0 - mu_inf) * [1 + (lam * gamma_dot)**a]**((n - 1) / a)

    Special case a = 2 recovers the classic Carreau model.
    """

    mu_0: float
    mu_inf: float
    lam: float
    n: float
    a: float = 2.0

    def __post_init__(self) -> None:
        if self.mu_0 <= 0.0 or self.mu_inf < 0.0:
            raise ValueError("Zero-shear viscosity must be > 0 and mu_inf >= 0.")
        if self.lam <= 0.0 or self.a <= 0.0:
            raise ValueError("Time constant lam and transition parameter a must be positive.")

    def apparent_viscosity(self, gamma_dot: ArrayLike) -> ArrayLike:
        g, is_scalar = _as_array(gamma_dot)
        mu = self.mu_inf + (self.mu_0 - self.mu_inf) * np.power(
            1.0 + np.power(self.lam * g, self.a),
            (self.n - 1.0) / self.a,
        )
        return _format_out(mu, is_scalar)

    def shear_stress(self, gamma_dot: ArrayLike) -> ArrayLike:
        g, is_scalar = _as_array(gamma_dot)
        mu = np.asarray(self.apparent_viscosity(g), dtype=float)
        return _format_out(mu * g, is_scalar)


@dataclass(frozen=True)
class RheologyFitResult:
    """Summary of nonlinear regression fit for a rheological constitutive model."""

    model_name: str
    model: object
    params: Dict[str, float]
    rmse_pa: float
    r2: float
    aic: float


def fit_rheology_models(
    gamma_dot: np.ndarray,
    shear_stress: np.ndarray,
    regularization_m: float = 200.0,
) -> List[RheologyFitResult]:
    """Fit experimental (gamma_dot, tau) rheometer data across 4 non-Newtonian models.

    Fits Power-Law, Bingham, Herschel-Bulkley, and Carreau-Yasuda models via
    bounded nonlinear least squares and returns results sorted by lowest AIC.
    """
    g = np.asarray(gamma_dot, dtype=float)
    tau = np.asarray(shear_stress, dtype=float)
    if g.ndim != 1 or tau.ndim != 1 or g.size != tau.size or g.size < 5:
        raise ValueError("Provide 1D arrays of equal length >= 5 for rheology fitting.")
    if np.any(g <= 0.0) or np.any(tau < 0.0):
        raise ValueError("Shear rates must be > 0 and shear stresses >= 0 for fitting.")

    ss_tot = float(np.sum((tau - np.mean(tau)) ** 2))
    n_pts = g.size
    results: List[RheologyFitResult] = []

    def _score(name: str, model_obj: object, params: Dict[str, float], pred: np.ndarray, k_params: int) -> None:
        resid = tau - pred
        ss_res = float(np.sum(resid**2))
        rmse = float(np.sqrt(ss_res / n_pts))
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 0.0 else 1.0
        aic = n_pts * float(np.log(max(ss_res / n_pts, 1e-30))) + 2.0 * k_params
        results.append(RheologyFitResult(name, model_obj, params, rmse, r2, aic))

    # 1. Power-Law (log-log initial guess)
    slope, intercept = np.polyfit(np.log(g), np.log(np.maximum(tau, 1e-12)), 1)
    p0_pl = [max(float(np.exp(intercept)), 1e-6), float(np.clip(slope, 0.1, 2.0))]
    popt_pl, _ = curve_fit(
        lambda x, K, n: K * np.power(x, n),
        g,
        tau,
        p0=p0_pl,
        bounds=([1e-8, 0.05], [1e5, 3.0]),
        maxfev=10000,
    )
    m_pl = PowerLawModel(K=float(popt_pl[0]), n=float(popt_pl[1]))
    _score("Power-Law", m_pl, {"K": m_pl.K, "n": m_pl.n}, np.asarray(m_pl.shear_stress(g)), 2)

    # 2. Bingham
    lin_slope, lin_int = np.polyfit(g, tau, 1)
    p0_bg = [max(float(lin_int), 1e-4), max(float(lin_slope), 1e-5)]
    popt_bg, _ = curve_fit(
        lambda x, tau_0, mu_p: mu_p * x + tau_0 * (-np.expm1(-regularization_m * x)),
        g,
        tau,
        p0=p0_bg,
        bounds=([0.0, 1e-8], [1e5, 1e4]),
        maxfev=10000,
    )
    m_bg = BinghamModel(tau_0=float(popt_bg[0]), mu_p=float(popt_bg[1]), m=regularization_m)
    _score("Bingham", m_bg, {"tau_0": m_bg.tau_0, "mu_p": m_bg.mu_p}, np.asarray(m_bg.shear_stress(g)), 2)

    # 3. Herschel-Bulkley
    p0_hb = [max(float(lin_int) * 0.5, 1e-3), m_pl.K, m_pl.n]
    popt_hb, _ = curve_fit(
        lambda x, tau_0, K, n: K * np.power(x, n) + tau_0 * (-np.expm1(-regularization_m * x)),
        g,
        tau,
        p0=p0_hb,
        bounds=([0.0, 1e-8, 0.05], [1e5, 1e5, 3.0]),
        maxfev=15000,
    )
    m_hb = HerschelBulkleyModel(
        tau_0=float(popt_hb[0]),
        K=float(popt_hb[1]),
        n=float(popt_hb[2]),
        m=regularization_m,
    )
    _score(
        "Herschel-Bulkley",
        m_hb,
        {"tau_0": m_hb.tau_0, "K": m_hb.K, "n": m_hb.n},
        np.asarray(m_hb.shear_stress(g)),
        3,
    )

    # 4. Carreau-Yasuda (a fixed at 2.0 -> classic 4-param Carreau for identifiable regression)
    mu_obs = tau / g
    p0_cy = [
        float(np.max(mu_obs) * 1.2),
        float(np.min(mu_obs) * 0.5),
        float(1.0 / np.median(g)),
        float(np.clip(m_pl.n, 0.1, 1.5)),
    ]
    popt_cy, _ = curve_fit(
        lambda x, mu_0, mu_inf, lam, n: (
            mu_inf + (mu_0 - mu_inf) * np.power(1.0 + np.power(lam * x, 2.0), (n - 1.0) / 2.0)
        )
        * x,
        g,
        tau,
        p0=p0_cy,
        bounds=([1e-6, 0.0, 1e-6, 0.05], [1e5, 1e4, 1e5, 2.0]),
        maxfev=20000,
    )
    m_cy = CarreauYasudaModel(
        mu_0=float(popt_cy[0]),
        mu_inf=float(popt_cy[1]),
        lam=float(popt_cy[2]),
        n=float(popt_cy[3]),
        a=2.0,
    )
    _score(
        "Carreau",
        m_cy,
        {"mu_0": m_cy.mu_0, "mu_inf": m_cy.mu_inf, "lam": m_cy.lam, "n": m_cy.n, "a": 2.0},
        np.asarray(m_cy.shear_stress(g)),
        4,
    )

    results.sort(key=lambda r: r.aic)
    return results


def metzner_reed_reynolds(rho: float, velocity: float, diameter: float, K: float, n: float) -> float:
    """Generalized Metzner-Reed Reynolds number for power-law flow in a circular pipe.

    Re_MR = (rho * U^(2 - n) * D^n) / (K * 8^(n - 1) * ((3n + 1) / (4n))^n)

    Reduces identically to rho * U * D / mu when n = 1 and K = mu.
    """
    if any(v <= 0.0 for v in (rho, velocity, diameter, K, n)):
        raise ValueError("All parameters must be strictly positive.")
    denom = K * (8.0 ** (n - 1.0)) * (((3.0 * n + 1.0) / (4.0 * n)) ** n)
    return float((rho * (velocity ** (2.0 - n)) * (diameter**n)) / denom)


def bed_effective_shear_rate(
    superficial_velocity: float,
    particle_diameter: float,
    voidage: float,
    n: float = 1.0,
) -> float:
    """Wall shear rate inside a packed/fluidized bed using capillary-bundle analogy.

    Uses the Rabinowitsch-Mooney correction (Christopher & Middleman 1965;
    Chhabra et al. 2001):
        gamma_w = ((3n + 1) / (4n)) * (12 * (1 - eps) * U) / (eps^2 * d_p)
    """
    if superficial_velocity < 0.0:
        raise ValueError("Superficial velocity must be non-negative.")
    if particle_diameter <= 0.0 or not (0.0 < voidage < 1.0) or n <= 0.0:
        raise ValueError("Require d_p > 0, 0 < voidage < 1, and n > 0.")
    rm_factor = (3.0 * n + 1.0) / (4.0 * n)
    return float(rm_factor * (12.0 * (1.0 - voidage) * superficial_velocity) / ((voidage**2) * particle_diameter))
