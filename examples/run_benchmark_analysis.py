"""Generate publication-grade validation & parametric benchmark plots for nnfb_toolkit.

Outputs 300-DPI PNG figures into docs/figures/:
  1. rheology_model_fit.png
  2. fluidization_curve_nonnewtonian.png
  3. gidaspow_drag_blending.png
"""

from __future__ import annotations

from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import numpy as np
import matplotlib.pyplot as plt

from nnfb_toolkit import (
    HerschelBulkleyModel,
    ergun_exchange_coeff,
    evaluate_liquid_collector,
    fit_rheology_models,
    gidaspow_exchange_coeff,
    huilin_gidaspow_exchange_coeff,
    minimum_fluidization_velocity,
    modified_ergun_pressure_gradient,
    three_phase_bed_state,
    wen_yu_exchange_coeff,
)

FIG_DIR = Path(__file__).resolve().parent.parent / "docs" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
        "axes.grid": True,
        "grid.alpha": 0.28,
        "grid.linestyle": "--",
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def plot_rheology_fit() -> None:
    """Fit synthetic shear-thinning yield-stress slurry data across 4 models."""
    rng = np.random.default_rng(42)
    true_model = HerschelBulkleyModel(tau_0=0.85, K=0.18, n=0.72, m=200.0)
    gamma_exp = np.geomspace(0.5, 400.0, 28)
    tau_clean = np.asarray(true_model.shear_stress(gamma_exp), dtype=float)
    tau_exp = tau_clean * (1.0 + rng.normal(0.0, 0.025, size=gamma_exp.size))

    fits = fit_rheology_models(gamma_exp, tau_exp, regularization_m=200.0)
    gamma_grid = np.geomspace(0.4, 450.0, 300)

    colors = {
        "Herschel-Bulkley": "#0B3D91",
        "Carreau": "#0D9488",
        "Power-Law": "#D97706",
        "Bingham": "#991B1B",
    }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.4), dpi=300)

    ax1.scatter(gamma_exp, tau_exp, color="#111827", s=26, zorder=5, label="Rheometer Data")
    ax2.scatter(gamma_exp, tau_exp / gamma_exp, color="#111827", s=26, zorder=5, label="Rheometer Data")

    for res in fits:
        tau_pred = np.asarray(res.model.shear_stress(gamma_grid), dtype=float)
        mu_pred = np.asarray(res.model.apparent_viscosity(gamma_grid), dtype=float)
        lbl = f"{res.model_name} (R²={res.r2:.4f})"
        c = colors.get(res.model_name, "#4B5563")
        lw = 2.4 if res.model_name == fits[0].model_name else 1.7
        ls = "-" if res.model_name == fits[0].model_name else "--"
        ax1.plot(gamma_grid, tau_pred, color=c, lw=lw, ls=ls, label=lbl)
        ax2.plot(gamma_grid, mu_pred, color=c, lw=lw, ls=ls, label=lbl)

    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlabel(r"Shear Rate, $\dot{\gamma}$ [s$^{-1}$]")
    ax1.set_ylabel(r"Shear Stress, $\tau$ [Pa]")
    ax1.set_title("Flow Curve Fit (Non-Newtonian Slurry)")
    ax1.legend(frameon=True, fontsize=8.5, loc="upper left")

    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xlabel(r"Shear Rate, $\dot{\gamma}$ [s$^{-1}$]")
    ax2.set_ylabel(r"Apparent Viscosity, $\mu_{\mathrm{app}}$ [Pa·s]")
    ax2.set_title("Apparent Viscosity vs. Shear Rate")
    ax2.legend(frameon=True, fontsize=8.5, loc="lower left")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "rheology_model_fit.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    print("Top rheology fit:", fits[0].model_name, fits[0].params, f"R2={fits[0].r2:.5f}")


def plot_fluidization_curves() -> None:
    """Plot modified Ergun pressure gradient & U_mf shift vs. flow behavior index n."""
    d_p = 2.0e-3  # 2 mm glass/catalyst beads
    rho_s = 2500.0
    rho_l = 1000.0
    voidage_mf = 0.42
    K = 0.015  # Pa.s^n

    n_values = [0.65, 0.80, 1.00, 1.15]
    palette = ["#0D9488", "#2563EB", "#111827", "#B91C1C"]

    u_grid = np.linspace(1e-4, 0.045, 250)
    dp_fluidized = (1.0 - voidage_mf) * (rho_s - rho_l) * 9.81 / 1000.0  # kPa/m

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.4), dpi=300)

    u_mf_list = []
    for n_val, col in zip(n_values, palette):
        fp = minimum_fluidization_velocity(d_p, rho_s, rho_l, K=K, n=n_val, voidage_mf=voidage_mf)
        u_mf_list.append(fp.u_mf * 1000.0)  # mm/s

        dp_curve = np.array(
            [
                min(
                    modified_ergun_pressure_gradient(u, d_p, voidage_mf, rho_l, K=K, n=n_val),
                    fp.dp_dl_mf,
                )
                / 1000.0
                for u in u_grid
            ]
        )
        tag = f"n = {n_val:.2f}" + (" (Newtonian)" if n_val == 1.0 else "")
        ax1.plot(u_grid * 1000.0, dp_curve, color=col, lw=2.1, label=f"{tag} | $U_{{mf}}$={fp.u_mf*1000:.2f} mm/s")
        ax1.scatter([fp.u_mf * 1000.0], [dp_fluidized], color=col, s=42, zorder=6)

    ax1.axhline(dp_fluidized, color="#6B7280", ls=":", lw=1.2, label=f"Buoyant Weight = {dp_fluidized:.2f} kPa/m")
    ax1.set_xlabel(r"Superficial Liquid Velocity, $U_l$ [mm/s]")
    ax1.set_ylabel(r"Bed Pressure Gradient, $\Delta P / L$ [kPa/m]")
    ax1.set_title(r"Non-Newtonian Fluidization Curves ($d_p$ = 2 mm, $K$ = 0.015)")
    ax1.legend(frameon=True, fontsize=8.2, loc="lower right")

    n_scan = np.linspace(0.55, 1.25, 35)
    u_mf_scan = [
        minimum_fluidization_velocity(d_p, rho_s, rho_l, K=K, n=float(nv), voidage_mf=voidage_mf).u_mf * 1000.0
        for nv in n_scan
    ]
    ax2.plot(n_scan, u_mf_scan, color="#0B3D91", lw=2.3)
    ax2.axvline(1.0, color="#6B7280", ls="--", lw=1.1)
    ax2.text(0.62, max(u_mf_scan) * 0.85, "Shear-Thinning\n(n < 1)", fontsize=9, color="#0D9488", fontweight="bold")
    ax2.text(1.03, max(u_mf_scan) * 0.35, "Shear-Thickening\n(n > 1)", fontsize=9, color="#B91C1C", fontweight="bold")
    ax2.set_xlabel("Flow Behavior Index, n [-]")
    ax2.set_ylabel(r"Minimum Fluidization Velocity, $U_{mf}$ [mm/s]")
    ax2.set_title(r"Sensitivity of $U_{mf}$ to Liquid Rheology (n)")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fluidization_curve_nonnewtonian.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_drag_blending() -> None:
    """Compare Ergun, Wen-Yu, classic Gidaspow, and Huilin-Gidaspow smooth blending."""
    d_p = 1.5e-3
    rho_f = 1000.0
    mu_eff = 0.012
    u_rel = 0.08

    eps = np.linspace(0.45, 0.96, 300)
    b_ergun = [ergun_exchange_coeff(e, d_p, rho_f, mu_eff, u_rel) for e in eps]
    b_wenyu = [wen_yu_exchange_coeff(e, d_p, rho_f, mu_eff, u_rel, n=0.75) for e in eps]
    b_gid = [gidaspow_exchange_coeff(e, d_p, rho_f, mu_eff, u_rel, n=0.75) for e in eps]
    b_huilin = [huilin_gidaspow_exchange_coeff(e, d_p, rho_f, mu_eff, u_rel, n=0.75) for e in eps]

    fig, ax = plt.subplots(figsize=(7.8, 4.5), dpi=300)
    ax.semilogy(eps, b_ergun, color="#9CA3AF", ls=":", lw=1.6, label="Ergun (Dense)")
    ax.semilogy(eps, b_wenyu, color="#D97706", ls="-.", lw=1.6, label="Wen–Yu (Dilute, n = 0.75)")
    ax.semilogy(eps, b_gid, color="#B91C1C", ls="--", lw=2.0, label="Classic Gidaspow (Sharp Switch @ ε = 0.8)")
    ax.semilogy(eps, b_huilin, color="#0B3D91", ls="-", lw=2.4, label="Huilin–Gidaspow (Smooth Blend)")
    ax.axvline(0.8, color="#374151", ls=":", lw=1.1)

    ax.set_xlabel(r"Fluid Voidage, $\varepsilon$ [-]")
    ax.set_ylabel(r"Interphase Exchange Coeff., $\beta$ [kg/(m$^3$·s)]")
    ax.set_title("Euler–Euler Interphase Drag Closure Continuity Across Dense–Dilute Transition")
    ax.legend(frameon=True, fontsize=8.8, loc="upper right")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "gidaspow_drag_blending.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def demo_three_phase_collector() -> None:
    """Demonstrate three-phase ebullated-bed state & Y-collector post-processing."""
    state = three_phase_bed_state(
        eps_g=0.14,
        eps_s=0.36,
        rho_g=1.2,
        rho_l=960.0,
        rho_s=2400.0,
        h_0=0.45,
        eps_s0=0.58,
    )
    collector = evaluate_liquid_collector(
        m_dot_l_in=0.25,
        m_dot_g_in=0.012,
        m_dot_l_collected=0.215,
        m_dot_g_collected=0.0004,
        m_dot_s_collected=0.0012,
        m_dot_s_bed_circulation=0.40,
    )
    print(f"3-Phase Bed: eps_l={state.eps_l:.3f}, H={state.bed_height:.3f} m, dP/dL={state.hydrostatic_dp_dl/1000:.2f} kPa/m")
    print(
        f"Y-Collector: eta_l={collector.liquid_collection_efficiency*100:.1f}%, "
        f"gas_carryover={collector.gas_carryover_fraction*100:.2f}%, "
        f"purity={collector.liquid_purity_mass_fraction*100:.2f}%"
    )


if __name__ == "__main__":
    plot_rheology_fit()
    plot_fluidization_curves()
    plot_drag_blending()
    demo_three_phase_collector()
    print(f"Saved all 3 benchmark plots to: {FIG_DIR}")
