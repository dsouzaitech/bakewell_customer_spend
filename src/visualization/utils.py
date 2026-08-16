"""
src.visualization.utils
=======================
Reusable visualisation utilities for the Bakewell EDA and reporting pipeline.

Provides
--------
BakewellTheme
    Centralised colour palette, font sizes, and figure dimensions used
    consistently across every chart in the platform.

FigureFactory
    Factory methods that pre-apply the theme to new Matplotlib / Plotly
    figures so individual analysis modules never configure styles manually.

save_figure(fig, path)
    Saves any Plotly or Matplotlib figure with a unified API.
    - Plotly figures → ``.html`` (interactive) **and** ``.png`` (static).
    - Matplotlib figures → ``.png`` at 150 dpi.

add_watermark(fig)
    Adds a subtle "Bakewell Intelligence" watermark to Plotly figures.

build_summary_table(data, title)
    Returns a Plotly ``go.Figure`` containing a styled table — useful for
    embedding metric summaries directly alongside charts in HTML reports.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
import seaborn as sns

from src.utils.logging import get_logger

logger = get_logger(__name__)


# ──────────────────────────────────────────────────────────────────────────────
# Theme definition
# ──────────────────────────────────────────────────────────────────────────────


class BakewellTheme:
    """
    Centralised style constants shared across all visualisations.

    Using a single class prevents palette drift — every chart in the platform
    uses the same colours, fonts, and layout dimensions.
    """

    # Primary categorical palette (Plotly-compatible hex strings)
    PALETTE: list[str] = [
        "#2E86AB",  # blue
        "#A23B72",  # plum
        "#F18F01",  # amber
        "#C73E1D",  # red
        "#3B1F2B",  # dark
        "#44BBA4",  # teal
        "#E94F37",  # coral
        "#393E41",  # slate
        "#F5A623",  # gold
        "#7B2D8B",  # purple
    ]

    # Sequential palette for heatmaps / choropleth
    SEQ_PALETTE: str = "Blues"
    DIV_PALETTE: str = "RdBu_r"

    # Plotly template
    PLOTLY_TEMPLATE: str = "plotly_white"

    # Matplotlib style
    MPL_STYLE: str = "seaborn-v0_8-whitegrid"

    # Typography
    TITLE_SIZE: int = 16
    AXIS_LABEL_SIZE: int = 12
    TICK_SIZE: int = 10
    ANNOTATION_SIZE: int = 9

    # Default figure dimensions (width × height in pixels for Plotly)
    FIG_WIDTH: int = 1100
    FIG_HEIGHT: int = 550

    # Default figure size for Matplotlib (inches)
    MPL_FIGSIZE: tuple[int, int] = (14, 6)

    BACKGROUND: str = "#FAFAFA"
    GRID_COLOUR: str = "#E5E5E5"
    WATERMARK_COLOUR: str = "rgba(180,180,180,0.25)"


# Apply Matplotlib style globally at import time
plt.style.use(BakewellTheme.MPL_STYLE)

# Register a custom Plotly template
_bakewell_template = go.layout.Template()
_bakewell_template.layout = go.Layout(
    font=dict(family="Inter, Arial, sans-serif", size=BakewellTheme.AXIS_LABEL_SIZE),
    title_font=dict(size=BakewellTheme.TITLE_SIZE, color="#1A1A2E"),
    paper_bgcolor=BakewellTheme.BACKGROUND,
    plot_bgcolor=BakewellTheme.BACKGROUND,
    colorway=BakewellTheme.PALETTE,
    xaxis=dict(gridcolor=BakewellTheme.GRID_COLOUR, zeroline=False),
    yaxis=dict(gridcolor=BakewellTheme.GRID_COLOUR, zeroline=False),
    legend=dict(bgcolor="rgba(255,255,255,0.8)", bordercolor=BakewellTheme.GRID_COLOUR, borderwidth=1),
    margin=dict(l=60, r=40, t=70, b=60),
)
pio.templates["bakewell"] = _bakewell_template
pio.templates.default = "bakewell"


# ──────────────────────────────────────────────────────────────────────────────
# Figure factory
# ──────────────────────────────────────────────────────────────────────────────


class FigureFactory:
    """
    Factory for creating pre-styled Plotly and Matplotlib figures.

    Using the factory ensures every chart inherits the Bakewell theme without
    per-module style boilerplate.
    """

    @staticmethod
    def plotly(
        title: str = "",
        width: int = BakewellTheme.FIG_WIDTH,
        height: int = BakewellTheme.FIG_HEIGHT,
        **layout_kwargs: Any,
    ) -> go.Figure:
        """
        Create a new Plotly figure with the Bakewell theme applied.

        Parameters
        ----------
        title:
            Chart title text.
        width / height:
            Figure dimensions in pixels.
        **layout_kwargs:
            Additional ``go.Layout`` keyword arguments.
        """
        fig = go.Figure()
        fig.update_layout(
            title=dict(text=title, x=0.03, xanchor="left"),
            width=width,
            height=height,
            template="bakewell",
            **layout_kwargs,
        )
        return fig

    @staticmethod
    def matplotlib(
        title: str = "",
        figsize: tuple[int, int] = BakewellTheme.MPL_FIGSIZE,
        nrows: int = 1,
        ncols: int = 1,
        **subplots_kwargs: Any,
    ) -> tuple[plt.Figure, Any]:
        """
        Create a Matplotlib figure/axes pair with the Bakewell style applied.

        Returns
        -------
        tuple[Figure, Axes | np.ndarray[Axes]]
        """
        fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=figsize, **subplots_kwargs)
        fig.suptitle(title, fontsize=BakewellTheme.TITLE_SIZE, fontweight="bold", y=1.02)
        fig.patch.set_facecolor(BakewellTheme.BACKGROUND)
        return fig, axes


# ──────────────────────────────────────────────────────────────────────────────
# Save helper
# ──────────────────────────────────────────────────────────────────────────────


def save_figure(
    fig: go.Figure | plt.Figure,
    path: Path | str,
    also_png: bool = True,
    dpi: int = 150,
) -> list[Path]:
    """
    Persist a figure to disk.

    - **Plotly figures**: saved as ``.html`` (interactive).  If ``also_png``
      is ``True``, also attempts a ``.png`` export via ``kaleido``; skips
      silently if kaleido is not installed.
    - **Matplotlib figures**: saved as ``.png`` at ``dpi`` DPI.

    Parameters
    ----------
    fig:
        A Plotly or Matplotlib figure.
    path:
        Destination path.  The extension determines the primary format.
        For Plotly pass a ``.html`` path; for Matplotlib pass a ``.png`` path.
    also_png:
        For Plotly figures, also write a ``.png`` sidecar file.
    dpi:
        DPI for Matplotlib / Plotly PNG exports.

    Returns
    -------
    list[Path]
        All paths actually written.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    if isinstance(fig, go.Figure):
        html_path = path.with_suffix(".html")
        fig.write_html(str(html_path), include_plotlyjs="cdn")
        written.append(html_path)
        logger.debug("Saved Plotly HTML: {p}", p=html_path)

        if also_png:
            png_path = path.with_suffix(".png")
            try:
                fig.write_image(str(png_path), width=BakewellTheme.FIG_WIDTH, height=BakewellTheme.FIG_HEIGHT, scale=2)
                written.append(png_path)
                logger.debug("Saved Plotly PNG: {p}", p=png_path)
            except Exception:  # noqa: BLE001
                logger.debug("kaleido not available — skipping PNG export for {p}", p=png_path)
    else:
        png_path = path.with_suffix(".png")
        fig.savefig(str(png_path), dpi=dpi, bbox_inches="tight", facecolor=BakewellTheme.BACKGROUND)
        plt.close(fig)
        written.append(png_path)
        logger.debug("Saved Matplotlib PNG: {p}", p=png_path)

    return written


# ──────────────────────────────────────────────────────────────────────────────
# Watermark
# ──────────────────────────────────────────────────────────────────────────────


def add_watermark(fig: go.Figure, text: str = "Bakewell Intelligence") -> go.Figure:
    """Add a subtle diagonal watermark to a Plotly figure."""
    fig.add_annotation(
        text=text,
        xref="paper", yref="paper",
        x=0.5, y=0.5,
        showarrow=False,
        font=dict(size=36, color=BakewellTheme.WATERMARK_COLOUR),
        textangle=-30,
        opacity=0.5,
    )
    return fig


# ──────────────────────────────────────────────────────────────────────────────
# Summary table
# ──────────────────────────────────────────────────────────────────────────────


def build_summary_table(
    df: pd.DataFrame,
    title: str = "Summary",
    highlight_col: str | None = None,
) -> go.Figure:
    """
    Build a styled Plotly table figure from a DataFrame.

    Parameters
    ----------
    df:
        Data to display.
    title:
        Table title.
    highlight_col:
        Column name to highlight in gold.  ``None`` = no highlight.

    Returns
    -------
    go.Figure
        A Plotly figure containing a single ``go.Table`` trace.
    """
    header_vals = list(df.columns)
    cell_vals = [df[c].tolist() for c in df.columns]

    fill_colors: list[str | list[str]] = []
    for col in df.columns:
        if col == highlight_col:
            fill_colors.append("#FFF3CD")
        else:
            n = len(df)
            fill_colors.append(["#FFFFFF" if i % 2 == 0 else "#F7F7F7" for i in range(n)])

    fig = go.Figure(
        data=[
            go.Table(
                header=dict(
                    values=[f"<b>{v}</b>" for v in header_vals],
                    fill_color="#2E86AB",
                    font=dict(color="white", size=12),
                    align="left",
                    height=32,
                ),
                cells=dict(
                    values=cell_vals,
                    fill_color=fill_colors,
                    font=dict(size=11),
                    align="left",
                    height=28,
                ),
            )
        ]
    )
    fig.update_layout(
        title=dict(text=title, x=0.03),
        margin=dict(l=20, r=20, t=50, b=20),
        template="bakewell",
    )
    return fig


# ──────────────────────────────────────────────────────────────────────────────
# Seaborn convenience wrappers
# ──────────────────────────────────────────────────────────────────────────────


def sns_palette(n: int = 10) -> list[str]:
    """Return the Bakewell palette as a Seaborn-compatible list."""
    return BakewellTheme.PALETTE[:n]


def format_currency_axis(ax: plt.Axes, currency: str = "£") -> None:
    """Format a Matplotlib y-axis as currency (e.g. £1,234)."""
    ax.yaxis.set_major_formatter(
        mticker.FuncFormatter(lambda x, _: f"{currency}{x:,.0f}")
    )


def format_pct_axis(ax: plt.Axes) -> None:
    """Format a Matplotlib axis as percentage."""
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1.0, decimals=0))


def empty_figure(message: str = "No data available") -> go.Figure:
    """Return a Plotly figure with a centred 'no data' annotation."""
    fig = FigureFactory.plotly(title="")
    fig.add_annotation(
        text=f"⚠ {message}",
        xref="paper", yref="paper",
        x=0.5, y=0.5,
        showarrow=False,
        font=dict(size=18, color="#999999"),
    )
    return fig
