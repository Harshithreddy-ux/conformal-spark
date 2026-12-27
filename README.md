# BD-04: Uncertainty-Aware Learned Cost Model with Few-Shot Hardware Adaptation

Extends Li et al. (2024), *Information Sciences* 670:120650 (DOI `10.1016/j.ins.2024.120650`), with:
1. 90% prediction intervals via quantile deep ensemble + conformal calibration (CQR).
2. Few-shot adaptation from hardware profile `source` to `target` using K ∈ {5, 10, 20} queries.
3. Risk-averse selection (minimum upper bound) among plans produced by Spark Catalyst.

## Environment
See `docs/ENV_AND_HW_SETUP.md` and `docs/PROJECT_SPEC.md`.
- Python 3.10, OpenJDK 17, Apache Spark / PySpark 3.5.3 (Scala 2.12).
- Experimental runs require `run_mode` in `{docker, cluster}`. `local[*]` runs are for development only.
