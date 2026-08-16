"""
src.evaluation.reporter
========================
HTML model comparison report generator for Phase 7.

``generate_html_report``
    Writes a self-contained HTML file summarising all evaluated models:
    RMSE, MAE, MAPE, R2 comparison table + embedded base-64 comparison chart.

``ReportSummary``
    Dataclass carrying the paths of every generated artefact for easy logging
    to MLflow and MySQL.
"""

from __future__ import annotations

import base64
import io
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from src.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class ReportSummary:
    """
    Paths produced by a single evaluation session.

    All paths are absolute ``Path`` objects.
    """

    session_id: str
    report_dir: Path
    html_report: Path | None = None
    comparison_chart: Path | None = None
    model_dirs: dict[str, Path] = field(default_factory=dict)

    def all_files(self) -> list[Path]:
        files: list[Path] = []
        if self.html_report and self.html_report.exists():
            files.append(self.html_report)
        if self.comparison_chart and self.comparison_chart.exists():
            files.append(self.comparison_chart)
        return files


def generate_html_report(
    records: list[dict[str, Any]],
    session_id: str,
    report_dir: Path,
    comparison_fig: Any | None = None,
) -> Path:
    """
    Write a self-contained HTML model comparison report.

    Parameters
    ----------
    records:
        List of dicts, one per model, with keys:
        ``model_name``, ``algorithm``, ``split``, ``rmse``, ``mae``,
        ``mape``, ``r2``, ``n_samples``, ``training_duration_s`` (optional).
    session_id:
        ISO timestamp string used in the filename and title.
    report_dir:
        Directory where the file is saved.
    comparison_fig:
        Optional Matplotlib figure embedded as a base-64 PNG.

    Returns
    -------
    Path to the written HTML file.
    """
    report_dir.mkdir(parents=True, exist_ok=True)
    out_path = report_dir / f"evaluation_report_{session_id}.html"

    # Sort by RMSE ascending (best first)
    sorted_records = sorted(
        [r for r in records if r.get("rmse") is not None],
        key=lambda r: r["rmse"],
    )
    best_name = sorted_records[0]["model_name"] if sorted_records else ""

    # Encode comparison chart
    chart_b64 = ""
    if comparison_fig is not None:
        try:
            buf = io.BytesIO()
            comparison_fig.savefig(buf, format="png", bbox_inches="tight", dpi=130)
            buf.seek(0)
            chart_b64 = base64.b64encode(buf.read()).decode()
        except Exception:
            pass

    # Build HTML rows
    rows_html = ""
    for r in sorted_records:
        bold = "font-weight:bold;color:#27ae60;" if r["model_name"] == best_name else ""
        mape_str = f"{r['mape']:.2f}%" if r.get("mape") is not None else "N/A"
        rows_html += f"""
        <tr style="{bold}">
            <td>{'&#9733; ' if r['model_name'] == best_name else ''}{r['model_name']}</td>
            <td>{r.get('algorithm', '')}</td>
            <td>{r.get('split', 'test')}</td>
            <td>{r['rmse']:.4f}</td>
            <td>{r['mae']:.4f}</td>
            <td>{mape_str}</td>
            <td>{r['r2']:.4f}</td>
            <td>{r.get('n_samples', '')}</td>
        </tr>"""

    chart_section = ""
    if chart_b64:
        chart_section = f"""
        <h2>Model Comparison Chart</h2>
        <img src="data:image/png;base64,{chart_b64}"
             style="max-width:100%;border-radius:4px;border:1px solid #ddd;">
        """

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Bakewell Model Evaluation — {session_id}</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
          margin: 40px; color: #2c3e50; background: #f8f9fa; }}
  h1 {{ color: #2c3e50; border-bottom: 3px solid #3498db; padding-bottom: 8px; }}
  h2 {{ color: #34495e; margin-top: 40px; }}
  table {{ border-collapse: collapse; width: 100%; background: white;
           box-shadow: 0 1px 4px rgba(0,0,0,.1); border-radius: 6px;
           overflow: hidden; }}
  th {{ background: #3498db; color: white; padding: 12px 14px;
        text-align: left; font-size: 13px; }}
  td {{ padding: 10px 14px; border-bottom: 1px solid #ecf0f1; font-size: 13px; }}
  tr:hover td {{ background: #f0f8ff; }}
  .meta {{ color: #7f8c8d; font-size: 12px; margin-top: 6px; }}
  .badge {{ background: #27ae60; color: white; padding: 2px 8px;
            border-radius: 12px; font-size: 11px; }}
</style>
</head>
<body>
<h1>Bakewell Model Evaluation Report</h1>
<p class="meta">
  Session: <strong>{session_id}</strong> &nbsp;|&nbsp;
  Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} &nbsp;|&nbsp;
  Models evaluated: <strong>{len(sorted_records)}</strong> &nbsp;|&nbsp;
  Best: <span class="badge">{best_name}</span>
</p>

<h2>Evaluation Metrics Summary</h2>
<table>
  <thead>
    <tr>
      <th>Model</th>
      <th>Algorithm</th>
      <th>Split</th>
      <th>RMSE &darr;</th>
      <th>MAE &darr;</th>
      <th>MAPE &darr;</th>
      <th>R&sup2; &uarr;</th>
      <th>Samples</th>
    </tr>
  </thead>
  <tbody>
    {rows_html}
  </tbody>
</table>

{chart_section}

<p class="meta" style="margin-top:40px;">
  Platform: Bakewell Customer Spend Intelligence &nbsp;|&nbsp;
  Phase 7 — Model Evaluation &amp; Model Registry
</p>
</body>
</html>"""

    out_path.write_text(html, encoding="utf-8")
    logger.info("[Reporter] HTML report saved -> {p}", p=out_path)
    return out_path
