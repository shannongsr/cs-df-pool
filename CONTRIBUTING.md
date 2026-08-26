# Contributing

Please open an issue before changing the experimental protocol, model identity, or reference outputs. Code changes should preserve the chronological information boundary, keep the calibration subset separate from neural fitting and model selection, and avoid using future test prices for prediction or parameter estimation.

Before proposing a change:

```bash
python -m ruff check cs_df_pool scripts tests
python -m pytest
python scripts/verify_repository.py
```

Generated datasets, interval-level predictions, manuscript build products, and plotting caches should not be committed. New quantitative figures must aggregate the three declared runs and use the shared `cs_df_pool.plotting` style.
