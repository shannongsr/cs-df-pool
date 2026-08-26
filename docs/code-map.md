# Code map

| Area | Purpose |
|---|---|
| `cs_df_pool/data/` | Historical extraction, AEMO five-minute preparation, validation |
| `cs_df_pool/forecasting/` | TCN, recurrent, linear, PatchTST, tree, LightGBM, and KNN forecasting workflows |
| `cs_df_pool/decision/df_pool.py` | Pooling, pinball loss, asymmetric loss, rolling CQR, and metrics |
| `cs_df_pool/evaluation/run_notrust_confirmation.py` | Principal historical CS-DF-Pool workflow |
| `cs_df_pool/evaluation/run_gateR2_no_trust_ablations.py` | Pooling and shift ablations |
| `cs_df_pool/evaluation/run_gateC_nsw.py` | Historical NSW replication |
| `cs_df_pool/evaluation/run_gateR3_aemo_5min.py` | 2024 VIC two-component robustness experiment |
| `cs_df_pool/evaluation/run_gateE2a_temporal_windows.py` | Temporal-window analysis |
| `cs_df_pool/evaluation/run_gateE3_direct_baselines.py` | Direct decision baselines |
| `cs_df_pool/plotting.py` | Project-wide journal plotting standard |

Some modules retain gate-oriented filenames because the frozen result manifests and manuscript-development records reference them. The canonical method does not use the retired trust-region branch; those scripts and checkpoints are excluded from this repository.
