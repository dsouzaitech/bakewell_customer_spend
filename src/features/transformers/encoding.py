"""
src.features.transformers.encoding
=====================================
Categorical encoding features.

Converts categorical columns (channel, category, country_code,
acquisition_channel) into numeric representations suitable for ML models.

Encoding strategies used
------------------------
* **Frequency encoding** — replace category with its occurrence rate in the
  customer's own history.  Safe for high-cardinality columns.
* **Ordinal / label encoding** — for low-cardinality columns with natural
  order (e.g. channel modes).
* **One-hot expansion** — for known low-cardinality enumerations where
  mutual-exclusivity matters.

All encodings are derived from the same ``raw_df`` slice (no external lookup
tables), so the encoding is self-consistent at every ``as_of_date``.

Features produced
-----------------
preferred_channel           Most-used purchase channel label (ordinal-encoded).
preferred_category          Most-purchased product category (ordinal-encoded).
channel_diversity           Number of distinct channels used.
category_diversity          Number of distinct product categories purchased.
online_tx_pct               Fraction of transactions through 'online' channel.
pct_spend_electronics       Fraction of spend in 'Electronics' category.
pct_spend_clothing          Fraction of spend in 'Clothing' category.
pct_spend_food              Fraction of spend in 'Food & Beverage' category.
pct_spend_home              Fraction of spend in 'Home & Garden' category.
pct_spend_health            Fraction of spend in 'Health & Beauty' category.
acquisition_channel_enc     Ordinal-encoded acquisition_channel (customer attr).
country_code_enc            Frequency-encoded country_code.
discount_utilisation_rate   Fraction of orders using any discount (> 0).
"""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from src.features.base import BaseTransformer
from src.utils.logging import get_logger

logger = get_logger(__name__)

# ── Known category → spend column mappings ────────────────────────────────────
_SPEND_CATEGORIES: dict[str, str] = {
    "Electronics": "pct_spend_electronics",
    "Clothing": "pct_spend_clothing",
    "Food & Beverage": "pct_spend_food",
    "Home & Garden": "pct_spend_home",
    "Health & Beauty": "pct_spend_health",
}


class CategoricalEncodingTransformer(BaseTransformer):
    """Encodes categorical behavioural attributes per customer."""

    def __init__(self) -> None:
        super().__init__(name="CategoricalEncodingTransformer")
        self._feature_names = [
            "preferred_channel", "preferred_category",
            "channel_diversity", "category_diversity",
            "online_tx_pct",
            "pct_spend_electronics", "pct_spend_clothing",
            "pct_spend_food", "pct_spend_home", "pct_spend_health",
            "acquisition_channel_enc", "country_code_enc",
            "discount_utilisation_rate",
        ]

    def fit_transform(self, raw_df: pd.DataFrame, as_of_date: date) -> pd.DataFrame:
        if raw_df.empty:
            logger.warning("[CategoricalEncodingTransformer] Empty input.")
            return pd.DataFrame(columns=["customer_id"] + self._feature_names)

        df = raw_df.copy()
        df["net_amount"] = pd.to_numeric(df["net_amount"], errors="coerce").fillna(0.0)
        df["discount_amount"] = pd.to_numeric(
            df.get("discount_amount", pd.Series(0.0, index=df.index)),
            errors="coerce",
        ).fillna(0.0)

        has_channel = "channel" in df.columns
        has_category = "category" in df.columns
        has_country = "country_code" in df.columns
        has_acq = "acquisition_channel" in df.columns

        # ── Population-level frequency maps for ordinal encoding ──────────────
        channel_freq: dict[str, int] = {}
        category_freq: dict[str, int] = {}
        country_freq: dict[str, float] = {}

        if has_channel:
            channel_freq = df["channel"].value_counts().to_dict()
        if has_category:
            category_freq = df["category"].value_counts().to_dict()
        if has_country:
            vc = df["country_code"].value_counts(normalize=True)
            country_freq = vc.to_dict()

        # Global channel / category rank maps (most popular = highest rank)
        channel_rank = {
            ch: i for i, ch in enumerate(sorted(channel_freq, key=channel_freq.get, reverse=True))  # type: ignore[arg-type]
        }
        category_rank = {
            cat: i for i, cat in enumerate(sorted(category_freq, key=category_freq.get, reverse=True))  # type: ignore[arg-type]
        }
        acq_rank: dict[str, int] = {}
        if has_acq:
            acq_vc = df["acquisition_channel"].value_counts()
            acq_rank = {k: i for i, k in enumerate(acq_vc.index)}

        rows: list[dict] = []

        for cid, group in df.groupby("customer_id"):
            total_spend = group["net_amount"].sum()
            n = len(group)

            # Preferred channel / category
            if has_channel:
                pref_ch = group["channel"].mode().iloc[0] if n > 0 else "unknown"
                ch_enc = channel_rank.get(pref_ch, len(channel_rank))
                ch_div = group["channel"].nunique()
                online_pct = (group["channel"].str.lower() == "online").mean()
            else:
                ch_enc = 0
                ch_div = 1
                online_pct = np.nan

            if has_category:
                pref_cat = group["category"].mode().iloc[0] if n > 0 else "unknown"
                cat_enc = category_rank.get(pref_cat, len(category_rank))
                cat_div = group["category"].nunique()
                # Per-category spend share
                cat_spend = group.groupby("category")["net_amount"].sum()
                cat_pct = {
                    col_name: float(cat_spend.get(cat, 0.0)) / total_spend
                    if total_spend > 0 else 0.0
                    for cat, col_name in _SPEND_CATEGORIES.items()
                }
            else:
                cat_enc = 0
                cat_div = 1
                cat_pct = {col: 0.0 for col in _SPEND_CATEGORIES.values()}

            country_enc = (
                float(country_freq.get(group["country_code"].iloc[0], 0.0))
                if has_country else np.nan
            )
            acq_enc = (
                float(acq_rank.get(group["acquisition_channel"].iloc[0], 0))
                if has_acq else np.nan
            )

            disc_util = (group["discount_amount"] > 0).mean()

            row: dict = {
                "customer_id": cid,
                "preferred_channel": ch_enc,
                "preferred_category": cat_enc,
                "channel_diversity": ch_div,
                "category_diversity": cat_div,
                "online_tx_pct": float(online_pct),
                "acquisition_channel_enc": acq_enc,
                "country_code_enc": country_enc,
                "discount_utilisation_rate": float(disc_util),
                **cat_pct,
            }
            rows.append(row)

        result = pd.DataFrame(rows)[["customer_id"] + self._feature_names].copy()
        result = result.fillna(0.0)
        self._log_shape(result, "output")
        return result
