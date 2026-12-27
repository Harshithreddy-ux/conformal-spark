# docs/paper_verification.md — Human Verification of `[VERIFY-2024]` Items

Per `docs/PROJECT_SPEC.md §2` and `docs/ANTIGRAVITY_TASKS.md T2.4`, a human must verify every `[VERIFY-2024]` item below against the full PDF of **Li et al. (2024), *Information Sciences* 670:120650, DOI `10.1016/j.ins.2024.120650`**.

| Item | Paper Section | What the Paper Says (quote/summary) | Code Change Made | Status |
|---|---|---|---|---|
| Data embedding method (`base_model/data_stats.py`) | _TBD_ | _TBD (currently 32-16-8-16-32 autoencoder over table stats)_ | _TBD_ | UNRESOLVED |
| "Independent semantics removed" tokenization (`base_model/word2vec.py`) | _TBD_ | _TBD (currently drops expr/plan IDs, paths, aliases; maps literals to `<num>/<str>/<date>`)_ | _TBD_ | UNRESOLVED |
| Exact LSTM / attention / dense dimensions (`configs/model.yaml`) | _TBD_ | _TBD (currently follows RAAL ICDE 2022)_ | _TBD_ | UNRESOLVED |
| Published accuracy metrics (`configs/experiments.yaml:paper_reference`) | _TBD_ | _TBD (keep `null` until verified)_ | _TBD_ | UNRESOLVED |
| Limitations & future-work statements | _TBD_ | _TBD (do not claim paper states a limitation until quote-checked)_ | _TBD_ | UNRESOLVED |
