# CS-DF-Pool

[![tests](https://github.com/shannongsr/cs-df-pool/actions/workflows/ci.yml/badge.svg)](https://github.com/shannongsr/cs-df-pool/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Official research code for **Decision-Focused Quantile Pooling with Uncertainty Calibration for Cost-Sensitive Probabilistic Wind Power Forecasting and Market-Oriented Evaluation**.

CS-DF-Pool combines heterogeneous probabilistic forecasts through validation-estimated non-negative simplex weights, applies causal rolling conformalized quantile regression (CQR) to the pooled interval, and estimates a separate cost-sensitive residual shift for the median decision. The evaluation uses an ex post regional-reference-price-weighted asymmetric surrogate loss; it is not a reconstruction of realized NEM revenue or settlement profit.

## Method at a glance

```text
causal history
  -> heterogeneous raw quantile forecasts
  -> deterministic non-crossing correction
  -> decision-focused quantile pooling
  -> rolling CQR interval calibration
  -> cost-sensitive residual shift
  -> ex post price-weighted asymmetric loss evaluation
```

The interfaces have distinct roles. Pooling and the residual shift determine the median decision. Rolling CQR adjusts interval endpoints and provides calibrated uncertainty estimates without changing that median.

## Repository contents

| Path | Contents |
|---|---|
| `cs_df_pool/` | Data, forecasting, pooling, evaluation, and plotting code |
| `configs/main.yaml` | Publication-facing experimental protocol |
| `configs/provenance/` | Frozen development configurations linked to run manifests |
| `checkpoints/` | 30 pretrained PyTorch checkpoints with SHA-256 manifest |
| `artifacts/reference_results/` | Lightweight frozen result tables and manifests |
| `data/` | Data access instructions; datasets are not committed |
| `docs/reproduction.md` | Ordered reproduction workflow |

The retired trust-region branch is deliberately excluded so that the repository exposes one method identity. Gate-oriented filenames remain only where needed to preserve traceability to frozen outputs.

## Installation

Python 3.9 or newer is required.

```bash
git clone https://github.com/shannongsr/cs-df-pool.git
cd cs-df-pool
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

An equivalent Conda specification is provided in `environment.yml`.

## Verify the release artifact

```bash
python -m cs_df_pool info
python -m cs_df_pool verify-checkpoints
python -m pytest
```

The pretrained weights total approximately 6.31 MiB and are tracked directly by Git; Git LFS is not required. Run `python -m cs_df_pool stage-checkpoints` to copy them into the runtime directory tree expected by the original experiment modules.

## Data

The historical VIC and NSW study uses the public 2017-2021 half-hourly AEMO-NEM dataset from Zenodo, DOI `10.5281/zenodo.7001165` (CC BY 4.0). The newer-period robustness experiment uses official 2024 AEMO MMSDM records for VIC. Exact filenames, hashes, transformations, and the SCADA interval-energy-proxy qualification are documented in `data/README.md`.

No dataset, raw archive, interval-level prediction matrix, or manuscript build file is committed to this repository.

## Reproducing the experiments

See `docs/reproduction.md` for the ordered workflow. The principal commands are:

```bash
python -m cs_df_pool.forecasting.train_gate2 --help
python -m cs_df_pool.evaluation.run_notrust_confirmation
python -m cs_df_pool.evaluation.run_gateR2_no_trust_ablations
python -m cs_df_pool.evaluation.run_gateC_nsw
python -m cs_df_pool.evaluation.run_gateR3_aemo_5min
```

Reference summaries are kept separate by region and period. The 2024 VIC experiment is a two-component robustness variant rather than a reproduction of the six-component historical model bank.

## Reproducibility safeguards

- chronological train, model-selection, calibration, and test partitions;
- no calibration observations in model fitting, neural early stopping, or backbone selection;
- non-crossing correction before pooling;
- pooling weights and decision shifts estimated from validation data only;
- future test RRP used only for ex post loss evaluation;
- three-run mean and sample standard deviation for quantitative model comparisons;
- seven-day circular block-bootstrap confidence intervals as the primary temporal inference, with three- and fourteen-day sensitivity checks;
- checkpoint, dataset, and reference-output hashes retained in machine-readable manifests.

## Citation and license

Citation metadata are provided in `CITATION.cff`. The source code and bundled checkpoints are released under the MIT License; the external datasets retain their original licenses and terms.
