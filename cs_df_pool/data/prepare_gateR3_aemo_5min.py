#!/usr/bin/env python3
"""Prepare a post-Five-Minute-Settlement VIC dataset from AEMO archives.

The script streams the 2024 monthly MMSDM archives, filters official AEMO
records to VIC1, aggregates wind and utility-scale solar DUID SCADA values,
and writes one compact five-minute research table. Monthly ZIP files are not
retained. A source/hash manifest records every downloaded archive.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import re
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
GENERATION_INFO = ROOT / "data" / "raw" / "aemo_5min_2024" / "nem-generation-information-october-2024.xlsx"
OUTPUT = ROOT / "data" / "processed" / "VIC_NEM_5min_2024.csv"
MANIFEST = ROOT / "results" / "gateR3_5min" / "reproducibility" / "aemo_5min_data_manifest.json"
REGION = "VIC1"
YEAR = 2024
TABLES = ("DISPATCH_UNIT_SCADA", "DISPATCHPRICE", "DISPATCHREGIONSUM", "ROOFTOP_PV_ACTUAL")


def generation_duids() -> Tuple[set[str], set[str]]:
    frame = pd.read_excel(GENERATION_INFO, sheet_name="ExistingGeneration&NewDevs", header=1)
    frame = frame[(frame["Region"] == REGION) & (frame["Asset Type"] == "Existing Plant")]
    frame = frame[frame["DUID"].notna()].copy()
    frame["DUID"] = frame["DUID"].astype(str).str.strip()
    wind = set(frame.loc[frame["Fuel Bucket Summary"] == "Wind", "DUID"])
    solar = set(frame.loc[frame["Fuel Bucket Summary"] == "Solar", "DUID"])
    if not wind or not solar:
        raise AssertionError("AEMO generation-information DUID mapping is empty")
    return wind, solar


def archive_url(month: int, table: str) -> str:
    directory = (
        f"https://www.nemweb.com.au/Data_Archive/Wholesale_Electricity/MMSDM/{YEAR}/"
        f"MMSDM_{YEAR}_{month:02d}/MMSDM_Historical_Data_SQLLoader/DATA/"
    )
    with urllib.request.urlopen(directory, timeout=120) as response:
        html = response.read().decode("utf-8", errors="replace")
    hrefs = re.findall(r'HREF="([^"]+\.zip)"', html, flags=re.IGNORECASE)
    matches = [href for href in hrefs if table in urllib.parse.unquote(href).upper()]
    exact = [href for href in matches if re.search(rf"(?:DVD_|#){re.escape(table)}(?:_|#)", urllib.parse.unquote(href), re.I)]
    if len(exact) != 1:
        raise RuntimeError(f"Expected one {table} archive for {YEAR}-{month:02d}, found {exact}")
    return urllib.parse.urljoin(directory, exact[0])


def download(url: str) -> Tuple[bytes, str]:
    request = urllib.request.Request(url, headers={"User-Agent": "FVAI-research/1.0"})
    with urllib.request.urlopen(request, timeout=300) as response:
        content = response.read()
    return content, hashlib.sha256(content).hexdigest()


def mms_rows(content: bytes, wanted: Sequence[str]) -> Iterable[Dict[str, str]]:
    with zipfile.ZipFile(io.BytesIO(content)) as archive:
        members = [name for name in archive.namelist() if name.lower().endswith((".csv", ".txt"))]
        if len(members) != 1:
            raise RuntimeError(f"Unexpected MMS archive members: {members}")
        with archive.open(members[0]) as raw:
            text = io.TextIOWrapper(raw, encoding="utf-8-sig", errors="replace", newline="")
            reader = csv.reader(text)
            header: Optional[List[str]] = None
            positions: Dict[str, int] = {}
            for row in reader:
                if not row:
                    continue
                if row[0] == "I":
                    header = row[4:]
                    positions = {name: header.index(name) + 4 for name in wanted}
                elif row[0] == "D" and header is not None:
                    yield {name: row[index] if index < len(row) else "" for name, index in positions.items()}


def process_month(month: int, wind_duids: set[str], solar_duids: set[str]) -> Tuple[pd.DataFrame, List[dict]]:
    records: Dict[str, Tuple[bytes, str, str]] = {}
    sources: List[dict] = []
    for table in TABLES:
        url = archive_url(month, table)
        content, digest = download(url)
        records[table] = (content, digest, url)
        sources.append({"year_month": f"{YEAR}-{month:02d}", "table": table,
                        "url": url, "bytes": len(content), "sha256": digest})

    generation_rows = []
    for row in mms_rows(records["DISPATCH_UNIT_SCADA"][0], ["SETTLEMENTDATE", "DUID", "SCADAVALUE"]):
        if row["DUID"] in wind_duids:
            generation_rows.append((row["SETTLEMENTDATE"], "wind", float(row["SCADAVALUE"] or 0)))
        elif row["DUID"] in solar_duids:
            generation_rows.append((row["SETTLEMENTDATE"], "solar", float(row["SCADAVALUE"] or 0)))
    generation = pd.DataFrame(generation_rows, columns=["timestamp", "fuel", "MW"])
    generation["timestamp"] = pd.to_datetime(generation["timestamp"], format="%Y/%m/%d %H:%M:%S")
    generation = generation.groupby(["timestamp", "fuel"])["MW"].sum().unstack(fill_value=0.0)
    for fuel in ("wind", "solar"):
        if fuel not in generation:
            generation[fuel] = 0.0

    prices = []
    for row in mms_rows(records["DISPATCHPRICE"][0], ["SETTLEMENTDATE", "REGIONID", "INTERVENTION", "RRP"]):
        if row["REGIONID"] == REGION and row["INTERVENTION"] == "0":
            prices.append((row["SETTLEMENTDATE"], float(row["RRP"])))
    price = pd.DataFrame(prices, columns=["timestamp", "rrp_AUD_per_MWh"])
    price["timestamp"] = pd.to_datetime(price["timestamp"], format="%Y/%m/%d %H:%M:%S")
    price = price.drop_duplicates("timestamp", keep="last").set_index("timestamp")

    demands = []
    for row in mms_rows(records["DISPATCHREGIONSUM"][0], ["SETTLEMENTDATE", "REGIONID", "INTERVENTION", "TOTALDEMAND"]):
        if row["REGIONID"] == REGION and row["INTERVENTION"] == "0":
            demands.append((row["SETTLEMENTDATE"], float(row["TOTALDEMAND"])))
    demand = pd.DataFrame(demands, columns=["timestamp", "total_demand_MW"])
    demand["timestamp"] = pd.to_datetime(demand["timestamp"], format="%Y/%m/%d %H:%M:%S")
    demand = demand.drop_duplicates("timestamp", keep="last").set_index("timestamp")

    rooftop_rows = []
    for row in mms_rows(records["ROOFTOP_PV_ACTUAL"][0], ["INTERVAL_DATETIME", "REGIONID", "POWER", "QI", "TYPE"]):
        if (row["REGIONID"] == REGION and row["TYPE"] == "MEASUREMENT"
                and row["POWER"] not in {"", None}):
            rooftop_rows.append((row["INTERVAL_DATETIME"], float(row["POWER"]), float(row["QI"] or 0)))
    rooftop = pd.DataFrame(rooftop_rows, columns=["timestamp", "rooftop_pv_MW", "quality"])
    rooftop["timestamp"] = pd.to_datetime(rooftop["timestamp"], format="%Y/%m/%d %H:%M:%S")
    rooftop = rooftop.sort_values(["timestamp", "quality"]).drop_duplicates("timestamp", keep="last")
    rooftop = rooftop.set_index("timestamp")[["rooftop_pv_MW"]]

    start = pd.Timestamp(YEAR, month, 1, 0, 5)
    end = (start + pd.offsets.MonthBegin(1)) - pd.Timedelta(minutes=5)
    index = pd.date_range(start, end, freq="5min")
    frame = pd.DataFrame(index=index)
    frame = frame.join(generation[["wind", "solar"]], how="left")
    frame = frame.join(price, how="left").join(demand, how="left")
    # ROOFTOP_PV_ACTUAL TYPE=MEASUREMENT is a 30-minute interval-ending series.
    # Forward filling exposes only the latest already released measurement to
    # each subsequent five-minute feature timestamp and therefore remains causal.
    frame = frame.join(rooftop.reindex(index, method="ffill"), how="left")
    frame[["wind", "solar"]] = frame[["wind", "solar"]].fillna(0.0)
    if frame[["rrp_AUD_per_MWh", "total_demand_MW"]].isna().any().any():
        raise AssertionError(f"Missing VIC price or demand values in {YEAR}-{month:02d}")
    frame["rooftop_pv_MW"] = frame["rooftop_pv_MW"].ffill().fillna(0.0)
    frame = frame.rename(columns={"wind": "wind_generation_MW", "solar": "solar_generation_MW"})
    frame.index.name = "timestamp"
    return frame.reset_index(), sources


def main() -> None:
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    wind_duids, solar_duids = generation_duids()
    frames: List[pd.DataFrame] = []
    sources: List[dict] = []
    for month in range(1, 13):
        print(f"Processing {YEAR}-{month:02d}", flush=True)
        frame, month_sources = process_month(month, wind_duids, solar_duids)
        frames.append(frame)
        sources.extend(month_sources)
    data = pd.concat(frames, ignore_index=True).sort_values("timestamp")
    if data["timestamp"].duplicated().any() or not data["timestamp"].is_monotonic_increasing:
        raise AssertionError("Processed five-minute timestamps are invalid")
    expected = 366 * 24 * 12
    if len(data) != expected:
        raise AssertionError(f"Expected {expected} five-minute intervals, found {len(data)}")
    data.insert(1, "region", "VIC")
    data["wind_generation_MWh"] = data["wind_generation_MW"] / 12.0
    data["solar_generation_MWh"] = data["solar_generation_MW"] / 12.0
    data["total_demand_MWh"] = data["total_demand_MW"] / 12.0
    data["rooftop_pv_MWh"] = data["rooftop_pv_MW"] / 12.0
    output_columns = ["timestamp", "region", "wind_generation_MWh", "rrp_AUD_per_MWh",
                      "total_demand_MWh", "solar_generation_MWh", "rooftop_pv_MWh"]
    data[output_columns].to_csv(OUTPUT, index=False, float_format="%.10g")
    manifest = {
        "source": "AEMO MMSDM historical archive and October 2024 NEM Generation Information",
        "region": REGION, "year": YEAR, "frequency_minutes": 5,
        "rows": len(data), "start": str(data["timestamp"].iloc[0]),
        "end": str(data["timestamp"].iloc[-1]),
        "wind_duids": sorted(wind_duids), "solar_duids": sorted(solar_duids),
        "generation_information_file": str(GENERATION_INFO.relative_to(ROOT)),
        "generation_information_sha256": hashlib.sha256(GENERATION_INFO.read_bytes()).hexdigest(),
        "monthly_archives": sources,
        "processed_file": str(OUTPUT.relative_to(ROOT)),
        "processed_sha256": hashlib.sha256(OUTPUT.read_bytes()).hexdigest(),
        "unit_conversion": "SCADA generation levels and regional MW quantities multiplied by 5/60 under a constant-power approximation to obtain five-minute interval-energy proxies in MWh; SCADAVALUE is an instantaneous reading, not metered settlement energy",
        "rooftop_pv_source": "AEMO MMSDM ROOFTOP_PV_ACTUAL, VIC1, TYPE=MEASUREMENT, POWER field",
        "rooftop_pv_native_resolution": "30-minute interval-ending observations",
        "rooftop_pv_alignment": "causal forward fill to five-minute feature timestamps; each row uses only the most recent rooftop-PV measurement available by that timestamp",
        "rooftop_pv_role": "historical input feature only; no future rooftop-PV value is used",
    }
    MANIFEST.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Wrote {OUTPUT} ({len(data):,} rows)")


if __name__ == "__main__":
    main()
