"""
src.dashboard.exporter
=======================
``DashboardExporter``
    Writes the combined HTML dashboard and individual per-section HTML files
    to ``reports/dashboards/{timestamp}/``.

    Files written:
        dashboard.html           -- combined interactive HTML (all sections)
        revenue.html
        customer.html
        regional.html
        categories.html
        forecast.html
        features.html
        mlflow.html

``ExportResult``
    Dataclass with paths to every exported file.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import plotly.graph_objects as go
import plotly.io as pio

from src.dashboard.builder import DashboardBuilder, DashboardSection
from src.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class ExportResult:
    output_dir: Path
    combined_html: Path
    section_files: dict[str, Path] = field(default_factory=dict)
    generated_at: str = ""

    def __post_init__(self) -> None:
        if not self.generated_at:
            self.generated_at = datetime.now().isoformat(timespec="seconds")


class DashboardExporter:
    """
    Exports Plotly dashboards to interactive HTML files.

    Parameters
    ----------
    report_dir:
        Root output directory.  Default ``"reports/dashboards"``.
    include_plotlyjs:
        ``"cdn"`` (default) or ``True`` to bundle Plotly JS offline.
    """

    def __init__(
        self,
        report_dir: str | Path = "reports/dashboards",
        include_plotlyjs: str | bool = "cdn",
    ) -> None:
        self.report_dir = Path(report_dir)
        self.include_plotlyjs = include_plotlyjs

    # -------------------------------------------------------------------------
    # Public API
    # -------------------------------------------------------------------------

    def export_all(
        self,
        builder: DashboardBuilder,
        run_id: str | None = None,
    ) -> ExportResult:
        """
        Write the combined dashboard + individual section files.

        Parameters
        ----------
        builder:
            Fully populated :class:`~src.dashboard.builder.DashboardBuilder`.
        run_id:
            Optional sub-directory label (e.g. ``"20250301T120000"``).
            Defaults to the current timestamp.

        Returns
        -------
        ExportResult
        """
        run_id = run_id or datetime.now().strftime("%Y%m%dT%H%M%S")
        out_dir = self.report_dir / run_id
        out_dir.mkdir(parents=True, exist_ok=True)

        # Combined
        combined_html = builder.build(include_plotlyjs=self.include_plotlyjs)
        combined_path = out_dir / "dashboard.html"
        combined_path.write_text(combined_html, encoding="utf-8")
        logger.info("[Exporter] Combined dashboard -> {p}", p=combined_path)

        # Individual sections
        section_files: dict[str, Path] = {}
        for sec in builder._sections:
            path = self._export_section(sec, out_dir)
            section_files[sec.title] = path

        result = ExportResult(
            output_dir=out_dir,
            combined_html=combined_path,
            section_files=section_files,
        )
        logger.info(
            "[Exporter] Exported {n} sections + combined dashboard to {d}",
            n=len(section_files), d=out_dir,
        )
        return result

    def export_figure(
        self,
        fig: go.Figure,
        filename: str,
        sub_dir: str | None = None,
    ) -> Path:
        """Write a single Plotly figure to HTML."""
        out_dir = self.report_dir / sub_dir if sub_dir else self.report_dir
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / filename
        pio.write_html(
            fig, str(path),
            include_plotlyjs=self.include_plotlyjs,
            config={"responsive": True, "displaylogo": False},
        )
        return path

    # -------------------------------------------------------------------------
    # Private
    # -------------------------------------------------------------------------

    def _export_section(self, sec: DashboardSection, out_dir: Path) -> Path:
        """Build a standalone HTML for one section."""
        mini_builder = DashboardBuilder()
        mini_builder.add_section(sec.title, sec.figures, sec.description)
        html = mini_builder.build(include_plotlyjs=self.include_plotlyjs)
        slug = sec.title.lower().replace(" ", "_").replace("/", "_").replace("(", "").replace(")", "")
        path = out_dir / f"{slug}.html"
        path.write_text(html, encoding="utf-8")
        logger.debug("[Exporter] Section -> {p}", p=path)
        return path
