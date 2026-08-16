"""
src.eda
=======
Exploratory Data Analysis package for the Bakewell Customer Spend Platform.

Reads directly from MySQL via SQLAlchemy.  Every module returns structured
:class:`~src.eda.runner.EDAResult` objects and saves figures + metric JSON
files to ``reports/figures/eda/`` and ``reports/metrics/eda/``.

Sub-modules
-----------
missing_values      Null-rate heatmap and per-column missing value report.
duplicates          Duplicate row / key detection across all major tables.
customer_segments   RFM-based customer segmentation with scatter + treemap.
revenue             Monthly revenue trends, YoY comparison, moving averages.
regional            Spend and customer distribution by country.
product_category    Revenue and volume breakdown by product category.
correlation         Feature correlation heatmap from customer_features.
outliers            IQR + Z-score outlier detection on transaction amounts.
distributions       Spend, AOV and frequency distribution plots.
runner              Orchestrates all modules and writes the master summary.
"""
