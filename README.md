# BD-04: Uncertainty-Aware Learned Cost Model with Few-Shot Hardware Adaptation

Extends Li et al. (2024), *Information Sciences* 670:120650 (DOI `10.1016/j.ins.2024.120650`), with:
1. 90% prediction intervals via quantile deep ensemble + conformal calibration (CQR).
2. Few-shot adaptation from hardware profile `source` to `target` using K ∈ {5, 10, 20} queries.
3. Risk-averse selection (minimum upper bound) among plans produced by Spark Catalyst.

## Environment & Stack
See [ENV_AND_HW_SETUP.md](docs/ENV_AND_HW_SETUP.md) and [PROJECT_SPEC.md](docs/PROJECT_SPEC.md).
- Python 3.10, OpenJDK 17, Apache Spark / PySpark 3.5.3 (Scala 2.12).
- Experimental runs require `run_mode` in `{docker, cluster}`. `local[*]` runs are never reported as experimental results.

## Key Limitations & Deviations
- Deviations `D1`–`D6` are documented in [deviations.md](docs/deviations.md).
- Unverified `[VERIFY-2024]` items awaiting human check against the full 2024 PDF are tracked in [paper_verification.md](docs/paper_verification.md).
- Docker profiles represent **resource-constrained hardware profiles** on the same physical CPU (not two physical clusters).
- Exchangeability does not strictly hold across unseen query templates or correlated plans of the same query; report **empirical** coverage rather than formal guarantees.
- `K=5` LOQO calibration triggers the small-sample fallback (`guarantee=false`).
