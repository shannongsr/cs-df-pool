# Reproduction guide

## 1. Prepare the environment

Python 3.9 or newer is required.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
python -m cs_df_pool verify-checkpoints
```

## 2. Prepare data

Follow `data/README.md`, then validate the historical VIC file:

```bash
python -m cs_df_pool.data.validate_vic \
  --data data/processed/VIC_NEM_30min_2017-2021.csv \
  --config configs/provenance/experiment_vic.yaml
```

Use `cs_df_pool.data.prepare_gateC_nsw` for the historical NSW extraction and `cs_df_pool.data.prepare_gateR3_aemo_5min` for the official 2024 AEMO archives.

## 3. Forecasting layer

The historical forecasting scripts write predictions and training records beneath `results/`:

```bash
python -m cs_df_pool.forecasting.train_gate2 --help
python -m cs_df_pool.forecasting.compare_gate2_models --help
python -m cs_df_pool.forecasting.compare_gate2_ml --help
```

The validation set is chronologically divided into model-selection and calibration subsets. The calibration subset is not used for neural fitting, early stopping, or backbone hyperparameter selection.

## 4. Principal historical analysis

After the candidate prediction files exist, run the current no-trust-region chain:

```bash
python -m cs_df_pool.evaluation.run_notrust_confirmation
python -m cs_df_pool.evaluation.run_gateR2_no_trust_ablations
python -m cs_df_pool.evaluation.run_gateE3_direct_baselines
python -m cs_df_pool.evaluation.run_gateE2a_temporal_windows
```

The sequence is: raw quantile prediction, non-crossing correction, decision-focused simplex pooling, causal rolling CQR, and cost-sensitive residual shift. Rolling CQR supplies calibrated intervals; pooling and the shift determine the median decision evaluated by the price-weighted asymmetric surrogate loss.

## 5. Replications and robustness

```bash
python -m cs_df_pool.evaluation.run_gateC_nsw
python -m cs_df_pool.evaluation.run_gateR3_aemo_5min
```

VIC and NSW losses are reported separately. The 2024 workflow is a two-component robustness variant with a five-minute target and 30-minute sampling of the seven-day history; it is not a native-resolution architecture benchmark.

## 6. Verification

Compare generated tables with `artifacts/reference_results/`. The primary uncertainty statement uses a seven-day circular block-bootstrap interval, with three- and fourteen-day blocks retained as sensitivity checks. Exact random-seed identifiers are declared once in `configs/main.yaml`; result summaries aggregate three runs as mean and sample standard deviation.
