"""
src.dashboard
==============
Business Analytics Dashboard — Phase 10.

Public exports:
    DashboardOrchestrator   -- top-level runner
    DashboardBuilder        -- assembles Plotly figures into HTML
    DashboardExporter       -- writes HTML files to disk
    DashboardRunSummary     -- run() result dataclass
    ExportResult            -- export paths dataclass
"""

from src.dashboard.builder import DashboardBuilder
from src.dashboard.exporter import DashboardExporter, ExportResult
from src.dashboard.orchestrator import DashboardOrchestrator, DashboardRunSummary

__all__ = [
    "DashboardOrchestrator",
    "DashboardBuilder",
    "DashboardExporter",
    "ExportResult",
    "DashboardRunSummary",
]
