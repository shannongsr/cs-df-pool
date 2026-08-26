#!/usr/bin/env python3
"""Plot Gate E2a temporal robustness from frozen summary tables only."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
TABLE_DIR = ROOT / "results" / "tables"
FIGURE_DIR = ROOT / "results" / "figures"
from cs_df_pool.plotting import PALETTE, add_panel_label, apply_paper_style, save_figure, style_axes  # noqa: E402


def main() -> None:
    summary = pd.read_csv(TABLE_DIR / "gateE2a_temporal_windows_summary.csv")
    stats = pd.read_csv(TABLE_DIR / "gateE2a_temporal_windows_daily_statistics.csv")
    windows = ["W1", "W2", "W3", "W4"]
    labels = []
    for window in windows:
        row = summary[(summary["window"].eq(window)) & summary["variant"].eq("full")].iloc[0]
        labels.append(f"{window}\n{row['start_date'][5:]}–{row['end_date'][5:]}")

    apply_paper_style(scale=1.04)
    fig, axes = plt.subplots(2, 1, figsize=(7.8, 6.8), constrained_layout=True)
    fig.get_layout_engine().set(h_pad=0.10, hspace=0.12)
    x = np.arange(len(windows))

    ax = axes[0]
    width = 0.34
    styles = [
        ("full", "Full window", PALETTE["direct"], -width / 2),
        ("tail_trim_0.5pct", "Tail-trimmed 0.5%", PALETTE["safe"], width / 2),
    ]
    for variant, label, color, offset in styles:
        view = summary[summary["variant"].eq(variant)].set_index("window").reindex(windows)
        ax.bar(
            x + offset,
            view["relative_reduction_mean_pct"],
            width=width,
            yerr=view["relative_reduction_sd_pct"],
            color=color,
            edgecolor="black",
            linewidth=0.8,
            capsize=3,
            error_kw={"elinewidth": 1.0, "capthick": 1.0},
            label=label,
        )
    ax.axhline(0.0, color=PALETTE["annotation"], linestyle="--", linewidth=1.0)
    ax.set_xticks(x, labels)
    ax.set_ylabel("Relative loss reduction (%)", labelpad=9)
    ax.legend(loc="best", ncol=2)
    style_axes(ax)
    add_panel_label(ax, "(a)")

    ax = axes[1]
    full_stats = stats[stats["variant"].eq("full")].set_index("window").reindex(windows)
    means = full_stats["mean_daily_improvement_AUD"].to_numpy(float) / 1000.0
    lower = (full_stats["mean_daily_improvement_AUD"] - full_stats["block_bootstrap_95ci_low_AUD"]).to_numpy(float) / 1000.0
    upper = (full_stats["block_bootstrap_95ci_high_AUD"] - full_stats["mean_daily_improvement_AUD"]).to_numpy(float) / 1000.0
    ax.errorbar(
        x,
        means,
        yerr=np.vstack([lower, upper]),
        fmt="o",
        markersize=6.2,
        linewidth=0,
        elinewidth=1.5,
        capsize=4,
        color=PALETTE["risk"],
        ecolor=PALETTE["annotation"],
        label="Mean and 95% block-bootstrap CI",
    )
    ax.axhline(0.0, color=PALETTE["annotation"], linestyle="--", linewidth=1.0)
    ax.set_xticks(x, labels)
    ax.set_ylabel("Mean daily reduction (thousand AUD)", labelpad=9)
    ax.set_xlabel("Chronological test window")
    ax.legend(loc="best")
    style_axes(ax)
    add_panel_label(ax, "(b)")

    png, pdf = save_figure(fig, FIGURE_DIR / "gateE2a_temporal_robustness")
    plt.close(fig)
    manuscript_pdf = ROOT / "fig_gateE2a_temporal_robustness.pdf"
    shutil.copy2(pdf, manuscript_pdf)
    manifest_path = ROOT / "results" / "reproducibility" / "gateE2a_temporal_windows_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["figure_outputs"] = [
        str(png.relative_to(ROOT)),
        str(pdf.relative_to(ROOT)),
        str(manuscript_pdf.relative_to(ROOT)),
    ]
    manifest["figure_sha256"] = {
        str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in [png, pdf, manuscript_pdf]
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(png)
    print(pdf)
    print(manuscript_pdf)


if __name__ == "__main__":
    main()
