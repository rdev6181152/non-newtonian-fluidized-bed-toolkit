# Benchmark Figures (300 DPI)

All figures in this directory are generated reproducibly by running:

```bash
python examples/run_benchmark_analysis.py
```

- `rheology_model_fit.png` — Multi-model nonlinear least-squares rheology fitting (Power-Law, Bingham, Herschel–Bulkley, Carreau).
- `fluidization_curve_nonnewtonian.png` — Modified Ergun bed pressure drop & minimum fluidization velocity ($U_{mf}$) sensitivity to flow behavior index $n$.
- `gidaspow_drag_blending.png` — Interphase exchange coefficient $\beta$ continuity across the dense–dilute transition ($\varepsilon = 0.8$).
