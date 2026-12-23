# Non-Newtonian Fluidized-Bed Multiphase CFD Toolkit (`nnfb-toolkit`)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![CI](https://github.com/rdev6181152/non-newtonian-fluidized-bed-toolkit/actions/workflows/ci.yml/badge.svg)](https://github.com/rdev6181152/non-newtonian-fluidized-bed-toolkit/actions/workflows/ci.yml)
[![ANSYS Fluent UDF](https://img.shields.io/badge/ANSYS%20Fluent-C%20UDF%20Included-D97706)](fluent_udfs/non_newtonian_viscosity.c)

An open-source, unit-tested Python library and ANSYS Fluent UDF suite for **non-Newtonian rheology modeling**, **Euler–Euler interphase drag closures**, and **two-/three-phase fluidized- and ebullated-bed reactor hydrodynamics**.

Built alongside my M.Tech. research at the **Department of Chemical Engineering, IIT Guwahati** ([`MTP-Project`](https://github.com/rdev6181152/MTP-Project)) to support CFD pre-processing, rheological parameter fitting, boundary-condition sizing, and post-processing of internal liquid collectors.

---

## Key Capabilities

| Module | Capabilities |
| :--- | :--- |
| **`nnfb_toolkit.rheology`** | `PowerLawModel` (bounded), Papanastasiou-regularized `BinghamModel` & `HerschelBulkleyModel` (finite viscosity at $\dot{\gamma} \to 0$), `CarreauYasudaModel`, automated 4-model nonlinear regression (`fit_rheology_models` ranked by $R^2$, RMSE, AIC), generalized Metzner–Reed $Re_{MR}$, and packed/fluidized-bed Rabinowitsch–Mooney wall shear rate. |
| **`nnfb_toolkit.drag`** | Generalized power-law $Re_p$, Schiller–Naumann & Renaud–Mauret–Chhabra (2004) non-Newtonian sphere drag $X(n)$, Euler–Euler interphase exchange coefficients (**Ergun**, **Wen–Yu**, **Gidaspow**, smooth **Huilin–Gidaspow**, **Syamlal–O'Brien**), and exact root-solved `terminal_velocity`. |
| **`nnfb_toolkit.fluidization`** | Modified non-Newtonian Ergun pressure gradient (Christopher–Middleman / Chhabra), exact `minimum_fluidization_velocity` ($U_{mf}$) solver, Richardson–Zaki / Garside–Al-Dibouni bed expansion, three-phase (`gas–liquid–solid`) holdup & hydrostatic balance, and internal **Y-shaped liquid collector** separation metrics (`evaluate_liquid_collector`). |
| **`fluent_udfs/`** | Ready-to-compile ANSYS Fluent C UDF (`DEFINE_PROPERTY`) implementing Papanastasiou-regularized Herschel–Bulkley and bounded Power-Law viscosity using `C_STRAIN_RATE_MAG(c, t)`. |

---

## Installation & Quickstart

```bash
git clone https://github.com/rdev6181152/non-newtonian-fluidized-bed-toolkit.git
cd non-newtonian-fluidized-bed-toolkit
pip install -e ".[dev]"
pytest -v
```

### Example: Solving $U_{mf}$, Drag Blending & Three-Phase Collector Efficiency

```python
from nnfb_toolkit import (
    HerschelBulkleyModel,
    minimum_fluidization_velocity,
    huilin_gidaspow_exchange_coeff,
    three_phase_bed_state,
    evaluate_liquid_collector,
)

# 1. Papanastasiou-regularized Herschel-Bulkley slurry viscosity (bounded at zero shear)
slurry = HerschelBulkleyModel(tau_0=0.85, K=0.18, n=0.72, m=150.0)
print("Apparent viscosity at 25 s^-1:", round(slurry.apparent_viscosity(25.0), 4), "Pa.s")

# 2. Minimum fluidization velocity for 2 mm beads in a shear-thinning liquid (n = 0.72)
fp = minimum_fluidization_velocity(d_p=2e-3, rho_s=2500.0, rho_l=1000.0, K=0.015, n=0.72)
print(f"U_mf = {fp.u_mf * 1000:.2f} mm/s | dP/dL = {fp.dp_dl_mf / 1000:.2f} kPa/m | gamma_w = {fp.gamma_w_mf:.1f} s^-1")

# 3. Smooth Huilin-Gidaspow interphase drag at dense-dilute transition (eps = 0.80)
beta = huilin_gidaspow_exchange_coeff(voidage=0.80, d_p=1.5e-3, rho_f=1000.0, mu_eff=0.012, u_rel=0.08, n=0.75)
print(f"Interphase exchange beta = {beta:.1f} kg/(m^3.s)")

# 4. Three-phase bed holdup closure & internal Y-shaped liquid collector metrics
bed = three_phase_bed_state(eps_g=0.14, eps_s=0.36, rho_g=1.2, rho_l=960.0, rho_s=2400.0, h_0=0.45, eps_s0=0.58)
col = evaluate_liquid_collector(m_dot_l_in=0.25, m_dot_g_in=0.012, m_dot_l_collected=0.215, m_dot_g_collected=0.0004)
print(f"Expanded H = {bed.bed_height:.3f} m | Collector efficiency = {col.liquid_collection_efficiency * 100:.1f}%")
```

---

## Generated Benchmark Visualizations

Run `python examples/run_benchmark_analysis.py` to reproduce all 300-DPI validation figures below:

### 1. Multi-Model Non-Newtonian Rheology Curve Fitting
![Rheology Model Fit](docs/figures/rheology_model_fit.png)

### 2. Non-Newtonian Fluidization Curves & $U_{mf}$ Sensitivity to Flow Behavior Index ($n$)
![Fluidization Curves](docs/figures/fluidization_curve_nonnewtonian.png)

### 3. Euler–Euler Interphase Drag Continuity (Gidaspow vs. Smooth Huilin–Gidaspow)
![Drag Blending](docs/figures/gidaspow_drag_blending.png)

---

## ANSYS Fluent C UDF (`fluent_udfs/non_newtonian_viscosity.c`)

Compile directly inside ANSYS Fluent (`Define → User-Defined → Functions → Compiled...`) to hook:
- `nnfb_herschel_bulkley_papanastasiou` — smoothly regularized yield-stress + shear-thinning liquid viscosity that eliminates zero-shear-rate numerical divergence near walls and internal liquid-collector dead zones.
- `nnfb_power_law_bounded` — bounded Ostwald–de Waele apparent viscosity.

---

## Key Literature References
1. Chhabra, R. P., & Richardson, J. F. (2008). *Non-Newtonian Flow and Applied Rheology* (2nd ed.). Butterworth-Heinemann.
2. Christopher, R. H., & Middleman, S. (1965). Power-law flow through a packed tube. *Ind. Eng. Chem. Fundam.*, 4(4), 422–426.
3. Renaud, M., Mauret, E., & Chhabra, R. P. (2004). Power-law fluid flow over a sphere: Average shear rate and drag coefficient. *Can. J. Chem. Eng.*, 82(5), 1066–1070.
4. Gidaspow, D. (1994). *Multiphase Flow and Fluidization*. Academic Press; Huilin, L., & Gidaspow, D. (2003). *Chem. Eng. Sci.*, 58(16), 3777–3792.
5. Papanastasiou, T. C. (1987). Flows of materials with yield. *J. Rheol.*, 31(5), 385–404.
6. Richardson, J. F., & Zaki, W. N. (1954). Sedimentation and fluidisation: Part I. *Trans. Inst. Chem. Eng.*, 32, 35–53; Garside, J., & Al-Dibouni, M. R. (1977). *Ind. Eng. Chem. Process Des. Dev.*, 16(2), 206–214.

---

## Author & License

**Rahul Dev** — M.Tech. Chemical Engineering (Petroleum Science & Technology), IIT Guwahati · [GitHub](https://github.com/rdev6181152) · [LinkedIn](https://www.linkedin.com/in/rahul-dev-187029/). Released under the [MIT License](LICENSE).
