from __future__ import annotations

from pathlib import Path
from typing import Callable, Sequence

import matplotlib.pyplot as plt
from matplotlib import font_manager


PALETTE = {
    "safe": "#2A9D8F",
    "conditional": "#F4A261",
    "risk": "#D1495B",
    "unsafe": "#7F1D1D",
    "pgml": "#D1495B",
    "direct": "#2A6F97",
    "cfd": "#4A4A4A",
    "candidate": "#C7CDD4",
    "annotation": "#173B57",
}

FONT_CANDIDATES = (
    "Times New Roman",
    "Times",
    "Nimbus Roman",
    "TeX Gyre Termes",
    "DejaVu Serif",
)


def pick_paper_font() -> str:
    available = {item.name for item in font_manager.fontManager.ttflist}
    return next((name for name in FONT_CANDIDATES if name in available), "DejaVu Serif")


def apply_paper_style(*, scale: float = 1.0) -> str:
    """Apply the project journal style before any figure is created."""
    font_name = pick_paper_font()
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": [font_name],
            "font.size": 11.0 * scale,
            "font.weight": "normal",
            "axes.titlesize": 12.5 * scale,
            "axes.labelsize": 11.5 * scale,
            "axes.linewidth": 1.2,
            "axes.titleweight": "bold",
            "axes.labelweight": "bold",
            "xtick.labelsize": 10.5 * scale,
            "ytick.labelsize": 10.5 * scale,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.major.width": 1.1,
            "ytick.major.width": 1.1,
            "xtick.major.size": 4.8,
            "ytick.major.size": 4.8,
            "legend.fontsize": 10.5 * scale,
            "legend.frameon": False,
            "figure.dpi": 300,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "mathtext.fontset": "stix",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    return font_name


def style_axes(ax, *, grid_axis: str | None = None) -> None:
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(1.2)
    if grid_axis:
        ax.grid(
            True,
            axis=grid_axis,
            linestyle="--",
            linewidth=0.6,
            alpha=0.18,
        )
    else:
        ax.grid(False)


def add_panel_label(ax, label: str, *, inside: bool = False) -> None:
    x, y = (0.02, 0.98) if inside else (0.01, 1.015)
    ax.text(
        x,
        y,
        label,
        transform=ax.transAxes,
        ha="left",
        va="top" if inside else "bottom",
        fontsize=12.5,
        fontweight="bold",
        clip_on=False,
        zorder=30,
        bbox=(
            {"facecolor": "white", "edgecolor": "none", "alpha": 0.82, "pad": 1.8}
            if inside
            else None
        ),
    )


def add_high_contrast_annotation(
    ax,
    text: str,
    *,
    xy: tuple[float, float],
    xytext: tuple[float, float],
    fontsize: float = 10.8,
    color: str = PALETTE["annotation"],
):
    """Add a top-layer directional callout that stays clear over plotted data."""
    return ax.annotate(
        text,
        xy=xy,
        xytext=xytext,
        ha="center",
        va="center",
        fontsize=fontsize,
        fontweight="bold",
        color=color,
        bbox={
            "boxstyle": "round,pad=0.16",
            "facecolor": "white",
            "edgecolor": "none",
            "alpha": 0.90,
        },
        arrowprops={
            "arrowstyle": "-|>",
            "lw": 2.0,
            "color": color,
            "mutation_scale": 12,
            "shrinkA": 7,
            "zorder": 24,
        },
        zorder=25,
    )


def add_bar_value_labels(
    ax,
    bars,
    *,
    formatter: str | Callable[[float], str] = "{:.1f}",
    orientation: str = "vertical",
    offset_fraction: float = 0.018,
    skip_zeros: bool = True,
    fontsize: float = 10.7,
    color: str = PALETTE["annotation"],
) -> None:
    """Add manuscript-readable values outside vertical or horizontal bars."""
    if orientation not in {"vertical", "horizontal"}:
        raise ValueError("orientation must be 'vertical' or 'horizontal'")
    axis_range = (
        ax.get_ylim()[1] - ax.get_ylim()[0]
        if orientation == "vertical"
        else ax.get_xlim()[1] - ax.get_xlim()[0]
    )
    offset = axis_range * offset_fraction
    render = formatter.format if isinstance(formatter, str) else formatter
    for bar in bars:
        value = float(bar.get_height() if orientation == "vertical" else bar.get_width())
        if skip_zeros and abs(value) < 1e-12:
            continue
        if orientation == "vertical":
            x = bar.get_x() + bar.get_width() / 2
            y = value + offset
            ha, va = "center", "bottom"
        else:
            x = value + offset
            y = bar.get_y() + bar.get_height() / 2
            ha, va = "left", "center"
        ax.text(
            x,
            y,
            render(value),
            ha=ha,
            va=va,
            fontsize=fontsize,
            fontweight="bold",
            color=color,
            clip_on=False,
            zorder=20,
        )


def add_ordered_state_bands(
    ax,
    *,
    boundaries: Sequence[float] = (0.0, 0.25, 0.50, 0.75, 1.0),
    labels: Sequence[str] = ("N", "C", "H", "Cr"),
    colors: Sequence[str] = (
        PALETTE["safe"],
        PALETTE["conditional"],
        PALETTE["risk"],
        PALETTE["unsafe"],
    ),
    alpha: float = 0.075,
) -> None:
    """Add subtle ordered-risk bands, threshold lines, and short state labels."""
    if len(boundaries) != len(labels) + 1 or len(colors) != len(labels):
        raise ValueError("boundaries must have one more item than labels/colors")
    for left, right, label, color in zip(boundaries[:-1], boundaries[1:], labels, colors):
        ax.axvspan(left, right, color=color, alpha=alpha, zorder=0)
        ax.text(
            (left + right) / 2,
            0.96,
            label,
            transform=ax.get_xaxis_transform(),
            ha="center",
            va="top",
            fontsize=10.8,
            fontweight="bold",
            color=PALETTE["annotation"],
            zorder=20,
        )
    for boundary in boundaries[1:-1]:
        ax.axvline(boundary, color="#68737D", linestyle="--", linewidth=1.0, zorder=2)


def shift_panel_columns(
    fig,
    axes,
    *,
    left_shift: float = 0.02,
    right_shift: float = 0.035,
    minimum_gap: float = 0.06,
    attached_axes: Sequence | None = None,
) -> None:
    """Close a two-column layout without violating a safe axes-box gap."""
    fig.canvas.draw()
    fig.set_layout_engine(None)
    current_gap = min(
        axes[row, 1].get_position().x0 - axes[row, 0].get_position().x1
        for row in range(axes.shape[0])
    )
    requested_shift = left_shift + right_shift
    allowed_shift = max(0.0, current_gap - minimum_gap)
    scale = min(1.0, allowed_shift / requested_shift) if requested_shift > 0 else 0.0
    effective_left_shift = left_shift * scale
    effective_right_shift = right_shift * scale
    for ax in axes[:, 0]:
        box = ax.get_position()
        ax.set_position([box.x0 + effective_left_shift, box.y0, box.width, box.height])
    for ax in axes[:, 1]:
        box = ax.get_position()
        ax.set_position([box.x0 - effective_right_shift, box.y0, box.width, box.height])
    for ax in attached_axes or ():
        box = ax.get_position()
        ax.set_position([box.x0 - effective_right_shift, box.y0, box.width, box.height])


def save_figure(fig, output_base: str | Path, *, dpi: int = 300) -> tuple[Path, Path]:
    """Save stable high-resolution PNG and vector PDF outputs."""
    font_name = pick_paper_font()
    for artist in fig.findobj(match=lambda item: hasattr(item, "set_fontname")):
        artist.set_fontname(font_name)
    output_base = Path(output_base)
    output_base.parent.mkdir(parents=True, exist_ok=True)
    png_path = output_base.with_suffix(".png")
    pdf_path = output_base.with_suffix(".pdf")
    fig.savefig(png_path, dpi=dpi, bbox_inches="tight", facecolor="white")
    fig.savefig(pdf_path, bbox_inches="tight", facecolor="white")
    return png_path, pdf_path
