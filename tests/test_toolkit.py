"""Unit & physical-limit verification suite for nnfb_toolkit."""

import math
import numpy as np
import pytest

from nnfb_toolkit import (
    BinghamModel,
    CarreauYasudaModel,
    HerschelBulkleyModel,
    PowerLawModel,
    bed_effective_shear_rate,
    drag_coeff_power_law_sphere,
    drag_coeff_schiller_naumann,
    ergun_exchange_coeff,
    evaluate_liquid_collector,
    fit_rheology_models,
    gidaspow_exchange_coeff,
    huilin_gidaspow_exchange_coeff,
    metzner_reed_reynolds,
    minimum_fluidization_velocity,
    modified_ergun_pressure_gradient,
    particle_reynolds_power_law,
    power_law_stokes_correction,
    richardson_zaki_expansion,
    richardson_zaki_exponent,
    syamlal_obrien_exchange_coeff,
    terminal_velocity,
    three_phase_bed_state,
    wen_yu_exchange_coeff,
)


def test_power_law_newtonian_limit() -> None:
    model = PowerLawModel(K=0.0035, n=1.0)
    g = np.array([0.1, 1.0, 10.0, 250.0])
    assert np.allclose(model.apparent_viscosity(g), 0.0035)
    assert np.allclose(model.shear_stress(g), 0.0035 * g)


def test_power_law_shear_thinning_and_caps() -> None:
    model = PowerLawModel(K=0.2, n=0.6, mu_min=0.01, mu_max=1.5)
    assert model.apparent_viscosity(0.0) == pytest.approx(1.5)
    assert model.apparent_viscosity(1e6) == pytest.approx(0.01)
    assert model.apparent_viscosity(10.0) < model.apparent_viscosity(1.0)


def test_papanastasiou_regularization_zero_shear_limit() -> None:
    bg = BinghamModel(tau_0=2.0, mu_p=0.05, m=100.0)
    assert bg.apparent_viscosity(0.0) == pytest.approx(0.05 + 2.0 * 100.0)
    assert bg.shear_stress(0.0) == pytest.approx(0.0)
    assert math.isfinite(bg.apparent_viscosity(1e-15))

    hb = HerschelBulkleyModel(tau_0=1.5, K=0.1, n=0.7, m=120.0, gamma_c=1e-4)
    mu0 = hb.apparent_viscosity(0.0)
    assert math.isfinite(mu0)
    assert mu0 == pytest.approx(0.1 * (1e-4 ** -0.3) + 1.5 * 120.0)


def test_carreau_yasuda_asymptotic_limits() -> None:
    cy = CarreauYasudaModel(mu_0=2.5, mu_inf=0.002, lam=0.8, n=0.55, a=2.0)
    assert cy.apparent_viscosity(0.0) == pytest.approx(2.5)
    assert cy.apparent_viscosity(1e16) == pytest.approx(0.002, rel=1e-3)


def test_metzner_reed_reduces_to_newtonian_reynolds() -> None:
    rho, u, d, mu = 1000.0, 0.5, 0.05, 0.002
    assert metzner_reed_reynolds(rho, u, d, K=mu, n=1.0) == pytest.approx(rho * u * d / mu)


def test_fit_rheology_models_recovers_herschel_bulkley() -> None:
    true_hb = HerschelBulkleyModel(tau_0=1.2, K=0.22, n=0.68, m=200.0)
    g = np.geomspace(0.5, 300.0, 30)
    tau = np.asarray(true_hb.shear_stress(g), dtype=float)
    fits = fit_rheology_models(g, tau, regularization_m=200.0)
    assert fits[0].model_name == "Herschel-Bulkley"
    assert fits[0].r2 > 0.9999
    assert fits[0].params["tau_0"] == pytest.approx(1.2, rel=1e-2)
    assert fits[0].params["K"] == pytest.approx(0.22, rel=1e-2)
    assert fits[0].params["n"] == pytest.approx(0.68, rel=1e-2)


def test_power_law_stokes_correction_benchmarks() -> None:
    assert power_law_stokes_correction(1.0) == pytest.approx(1.0, rel=1e-12)
    assert power_law_stokes_correction(0.6) > 1.3  # Shear-thinning increases Stokes X(n)
    assert power_law_stokes_correction(1.2) < 0.9  # Shear-thickening decreases Stokes X(n)
    assert drag_coeff_power_law_sphere(50.0, n=1.0) == pytest.approx(drag_coeff_schiller_naumann(50.0))


def test_terminal_velocity_force_balance_newtonian_and_non_newtonian() -> None:
    for n_val in (0.7, 1.0, 1.15):
        d_p, rho_s, rho_f, K = 2.0e-3, 2500.0, 1000.0, 0.015
        u_t = terminal_velocity(d_p, rho_s, rho_f, K=K, n=n_val)
        re_p = particle_reynolds_power_law(rho_f, u_t, d_p, K, n=n_val)
        c_d = drag_coeff_power_law_sphere(re_p, n=n_val)
        drag_term = rho_f * (u_t**2) * c_d
        buoyancy_term = (4.0 / 3.0) * d_p * (rho_s - rho_f) * 9.81
        assert drag_term == pytest.approx(buoyancy_term, rel=1e-8)


def test_huilin_gidaspow_smooth_continuity() -> None:
    args = (1.5e-3, 1000.0, 0.01, 0.05)
    b_left = huilin_gidaspow_exchange_coeff(0.7999, *args)
    b_mid = huilin_gidaspow_exchange_coeff(0.8000, *args)
    b_right = huilin_gidaspow_exchange_coeff(0.8001, *args)
    # Must sit cleanly between Ergun and Wen-Yu at 0.8 and be continuous
    b_erg = ergun_exchange_coeff(0.8, *args)
    b_wy = wen_yu_exchange_coeff(0.8, *args)
    assert b_mid == pytest.approx(0.5 * (b_erg + b_wy), rel=1e-12)
    assert abs(b_right - b_left) < abs(b_erg - b_wy)
    assert gidaspow_exchange_coeff(0.75, *args) == pytest.approx(ergun_exchange_coeff(0.75, *args))
    assert gidaspow_exchange_coeff(0.85, *args) == pytest.approx(wen_yu_exchange_coeff(0.85, *args))
    assert syamlal_obrien_exchange_coeff(0.7, *args) > 0.0


def test_modified_ergun_exact_newtonian_reduction() -> None:
    u_l, d_p, eps, rho_l, mu = 0.02, 2.0e-3, 0.42, 1000.0, 0.005
    expected = (
        150.0 * ((1.0 - eps) ** 2 / eps**3) * (mu * u_l / d_p**2)
        + 1.75 * ((1.0 - eps) / eps**3) * (rho_l * u_l**2 / d_p)
    )
    assert modified_ergun_pressure_gradient(u_l, d_p, eps, rho_l, K=mu, n=1.0) == pytest.approx(
        expected, rel=1e-12
    )


def test_minimum_fluidization_force_balance() -> None:
    for n_val in (0.65, 1.0, 1.15):
        fp = minimum_fluidization_velocity(d_p=2e-3, rho_s=2500.0, rho_l=1000.0, K=0.012, n=n_val, voidage_mf=0.42)
        dp_check = modified_ergun_pressure_gradient(fp.u_mf, 2e-3, 0.42, 1000.0, K=0.012, n=n_val)
        assert dp_check == pytest.approx(fp.dp_dl_mf, rel=1e-8)
        assert fp.gamma_w_mf == pytest.approx(bed_effective_shear_rate(fp.u_mf, 2e-3, 0.42, n=n_val))


def test_richardson_zaki_expansion_and_limits() -> None:
    assert richardson_zaki_exponent(1e-5) == pytest.approx(5.1, rel=1e-3)
    assert richardson_zaki_exponent(1e6) == pytest.approx(2.7, rel=1e-3)
    res = richardson_zaki_expansion(u_l=0.03, d_p=2e-3, rho_s=2500.0, rho_l=1000.0, K=0.005, n=0.85, h_0=0.4)
    assert res["voidage"] >= 0.42
    assert res["expanded_height"] >= 0.4


def test_three_phase_bed_and_collector_metrics() -> None:
    st = three_phase_bed_state(eps_g=0.15, eps_s=0.35, rho_g=1.2, rho_l=980.0, rho_s=2500.0, h_0=0.5, eps_s0=0.56)
    assert st.eps_g + st.eps_l + st.eps_s == pytest.approx(1.0)
    assert st.bed_height == pytest.approx(0.5 * 0.56 / 0.35)

    col = evaluate_liquid_collector(
        m_dot_l_in=0.20,
        m_dot_g_in=0.01,
        m_dot_l_collected=0.18,
        m_dot_g_collected=0.0005,
        m_dot_s_collected=0.0015,
        m_dot_s_bed_circulation=0.5,
    )
    assert col.liquid_collection_efficiency == pytest.approx(0.90)
    assert col.gas_carryover_fraction == pytest.approx(0.05)
    assert col.liquid_purity_mass_fraction == pytest.approx(0.18 / 0.182)


def test_invalid_inputs_raise_value_error() -> None:
    with pytest.raises(ValueError):
        PowerLawModel(K=-0.1, n=0.8)
    with pytest.raises(ValueError):
        ergun_exchange_coeff(1.2, 1e-3, 1000.0, 0.01, 0.1)
    with pytest.raises(ValueError):
        three_phase_bed_state(0.6, 0.5, 1.2, 1000.0, 2500.0, 0.5, 0.5)
