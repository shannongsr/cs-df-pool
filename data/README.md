# Data access and layout

Data are not committed to this repository. Place processed files under `data/processed/` with these exact names:

| File | Role | Expected SHA-256 |
|---|---|---|
| `VIC_NEM_30min_2017-2021.csv` | Primary historical experiment | `9f4f08ed4fb3f67687b20eca9488c827cbf7203834be20c16bf71d97d477f1e4` |
| `NSW_NEM_30min_2017-2021.csv` | Regional replication | `3573594f7b4407b371b9c8d411082be72041a613204de3d1a78664bc3d9f7411` |
| `VIC_NEM_5min_2024.csv` | Newer-period robustness experiment | `ac6362bbbd5f16f471281927b00dff60de0efe27b22b2151959e4487d91eaea8` |

## Historical VIC and NSW data

The 2017-2021 half-hourly data are available from Zenodo record 7001165, DOI `10.5281/zenodo.7001165`, under CC BY 4.0. The source archive size is 194,911,740 bytes and its published MD5 is `ecee2b4a9e00f69568d93eed18ce3064`.

## 2024 VIC data

The five-minute robustness file is prepared from official AEMO MMSDM archives and AEMO Generation Information using:

```bash
python -m cs_df_pool.data.prepare_gateR3_aemo_5min
```

Dispatch-unit SCADA values are instantaneous MW readings. The preparation workflow therefore derives a five-minute interval-energy proxy with a constant-power approximation; it does not represent metered settlement energy. Half-hour rooftop-PV measurements are causally forward-filled to subsequent five-minute feature timestamps until the next release. Source URLs and hashes are preserved in `artifacts/reference_results/vic_2024_5min/aemo_5min_data_manifest.json`.

Raw archives belong under `data/raw/`; generated CSV files belong under `data/processed/`. Both locations are ignored by Git except for their documentation placeholders.
