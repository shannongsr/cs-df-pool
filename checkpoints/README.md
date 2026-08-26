# Pretrained checkpoints

The repository includes 30 compact PyTorch checkpoints (approximately 6.31 MiB in total):

- `historical_vic/`: 18 checkpoints for the primary historical VIC experiment;
- `historical_nsw/`: 6 checkpoints for the NSW regional replication;
- `vic_2024_5min/`: 6 checkpoints for the two-component 2024 VIC robustness experiment.

Each file contains a model `state_dict` and its frozen training metadata. `manifest.json` records the experiment group, byte size, and SHA-256 digest. Verify the files with:

```bash
python -m cs_df_pool verify-checkpoints
```

The historical filenames retain development-era labels so that they continue to match the run manifests. In the manuscript-facing terminology, the pool consumes the stored models' raw quantile outputs before rolling CQR. To place checkpoints at the paths expected by the original workflow modules, run:

```bash
python -m cs_df_pool stage-checkpoints
```
