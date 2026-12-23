/*
 * non_newtonian_viscosity.c
 * ---------------------------------------------------------------------------
 * ANSYS Fluent User-Defined Function (UDF) for Non-Newtonian Liquid Viscosity
 * in 2D/3D Multiphase Fluidized-Bed / Ebullated-Bed Simulations.
 *
 * Implements:
 *   1. nnfb_herschel_bulkley_papanastasiou:
 *        mu_app = K * max(gamma_dot, gamma_c)^(n - 1)
 *                 + tau_0 * (1 - exp(-m * gamma_dot)) / gamma_dot
 *      Smoothly bounded as gamma_dot -> 0 (avoids zero-shear singularity in
 *      stagnant zones and near internal liquid-collector walls).
 *
 *   2. nnfb_power_law_bounded:
 *        mu_app = clamp(K * max(gamma_dot, gamma_eps)^(n - 1), mu_min, mu_max)
 *
 * Usage in ANSYS Fluent:
 *   1. Define -> User-Defined -> Functions -> Compiled...
 *   2. Add this file, click Build, then Load.
 *   3. Materials -> [Liquid Phase] -> Viscosity -> user-defined
 *      -> select nnfb_herschel_bulkley_papanastasiou or nnfb_power_law_bounded.
 *
 * Author: Rahul Dev (Dept. of Chemical Engineering, IIT Guwahati)
 * License: MIT
 */

#include "udf.h"
#include <math.h>

/* ---- Editable Rheological Parameters (SI units) ---- */
static const real NNFB_TAU_0   = 0.85;   /* Yield stress [Pa]               */
static const real NNFB_K       = 0.18;   /* Consistency index [Pa.s^n]      */
static const real NNFB_N       = 0.72;   /* Flow behavior index [-]         */
static const real NNFB_M_REG   = 150.0;  /* Papanastasiou parameter [s]     */
static const real NNFB_GAMMA_C = 1.0e-4; /* Critical shear-rate floor [1/s] */
static const real NNFB_MU_MIN  = 1.0e-3; /* Lower viscosity cap [Pa.s]      */
static const real NNFB_MU_MAX  = 25.0;   /* Upper viscosity cap [Pa.s]      */

DEFINE_PROPERTY(nnfb_herschel_bulkley_papanastasiou, c, t)
{
    real gamma_dot = C_STRAIN_RATE_MAG(c, t);
    real gamma_cap = (gamma_dot > NNFB_GAMMA_C) ? gamma_dot : NNFB_GAMMA_C;
    real yield_ratio;
    real mu_app;

    if (gamma_dot > 1.0e-12)
    {
        yield_ratio = (1.0 - exp(-NNFB_M_REG * gamma_dot)) / gamma_dot;
    }
    else
    {
        /* Exact Taylor limit as gamma_dot -> 0 */
        yield_ratio = NNFB_M_REG;
    }

    mu_app = NNFB_K * pow(gamma_cap, NNFB_N - 1.0) + NNFB_TAU_0 * yield_ratio;

    if (mu_app < NNFB_MU_MIN) mu_app = NNFB_MU_MIN;
    if (mu_app > NNFB_MU_MAX) mu_app = NNFB_MU_MAX;

    return mu_app;
}

DEFINE_PROPERTY(nnfb_power_law_bounded, c, t)
{
    real gamma_dot = C_STRAIN_RATE_MAG(c, t);
    real gamma_safe = (gamma_dot > 1.0e-9) ? gamma_dot : 1.0e-9;
    real mu_app = NNFB_K * pow(gamma_safe, NNFB_N - 1.0);

    if (mu_app < NNFB_MU_MIN) mu_app = NNFB_MU_MIN;
    if (mu_app > NNFB_MU_MAX) mu_app = NNFB_MU_MAX;

    return mu_app;
}
