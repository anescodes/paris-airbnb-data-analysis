"""Cleaning functions for the Paris Airbnb project.

Each clean_* function takes a DataFrame and returns a new one without
mutating the input. Helper runners connect directly to src.data_collection.
"""

from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd

from src.data_collection import (
    load_listings,
    load_neighbourhoods,
    load_processed_datasets,
    load_reviews,
)


def standardise_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Convert column names to clean snake_case."""
    out = df.copy()
    out.columns = (
        out.columns.astype(str)
        .str.strip()
        .str.lower()
        .str.replace(r"\W+", "_", regex=True)
        .str.strip("_")
    )
    return out


def _parse_currency_series(series: pd.Series) -> pd.Series:
    """Parse numeric prices even when strings contain currency symbols or commas."""
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce")

    cleaned = (
        series.astype(str)
        .str.replace(r"[^\d.\-]", "", regex=True)
        .replace({"": np.nan, ".": np.nan, "-": np.nan})
    )
    return pd.to_numeric(cleaned, errors="coerce")


def clean_listings(df: pd.DataFrame) -> pd.DataFrame:
    """Clean the Airbnb listings table: types, missing values, outliers, derived flags."""
    out = standardise_columns(df)

    if "neighbourhood_group" in out.columns:
        out = out.drop(columns=["neighbourhood_group"])

    for col in ["id", "host_id", "number_of_reviews", "calculated_host_listings_count"]:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")

    for col in ["latitude", "longitude", "minimum_nights", "reviews_per_month"]:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")

    if "price" in out.columns:
        out["price"] = _parse_currency_series(out["price"])

    if "last_review" in out.columns:
        out["last_review"] = pd.to_datetime(out["last_review"], errors="coerce")

    required_cols = [c for c in ["id", "latitude", "longitude", "neighbourhood"] if c in out.columns]
    if required_cols:
        out = out.dropna(subset=required_cols)

    if "id" in out.columns:
        out["id"] = out["id"].astype("int64")
    if "host_id" in out.columns and out["host_id"].notna().all():
        out["host_id"] = out["host_id"].astype("int64")

    if "price" in out.columns and out["price"].notna().any():
        price_cap = out["price"].quantile(0.995)
        out.loc[out["price"] > price_cap, "price"] = np.nan

    if "minimum_nights" in out.columns:
        med_nights = out["minimum_nights"].median()
        out["minimum_nights"] = (
            out["minimum_nights"]
            .fillna(med_nights if pd.notna(med_nights) else 1)
            .clip(lower=1)
            .round()
            .astype("int64")
        )

    if "reviews_per_month" in out.columns:
        out["reviews_per_month"] = out["reviews_per_month"].fillna(0.0)

    if "number_of_reviews" in out.columns:
        out["number_of_reviews"] = out["number_of_reviews"].fillna(0).astype("int64")

    if "calculated_host_listings_count" in out.columns:
        out["calculated_host_listings_count"] = (
            out["calculated_host_listings_count"].fillna(1).astype("int64")
        )

    if "price" in out.columns:
        out["has_price"] = out["price"].notna()
    if "number_of_reviews" in out.columns:
        out["has_reviews"] = out["number_of_reviews"] > 0
    if "room_type" in out.columns:
        out["is_entire_home"] = out["room_type"] == "Entire home/apt"
    if "calculated_host_listings_count" in out.columns:
        out["multi_listing_host"] = out["calculated_host_listings_count"] > 1

    return out.reset_index(drop=True)


def clean_reviews(df: pd.DataFrame) -> pd.DataFrame:
    """Clean the reviews table (listing_id + date)."""
    out = standardise_columns(df)
    if "listing_id" in out.columns:
        out["listing_id"] = pd.to_numeric(out["listing_id"], errors="coerce")
    if "date" in out.columns:
        out["date"] = pd.to_datetime(out["date"], errors="coerce")

    subset_cols = [c for c in ["listing_id", "date"] if c in out.columns]
    if subset_cols:
        out = out.dropna(subset=subset_cols)
    if "listing_id" in out.columns:
        out["listing_id"] = out["listing_id"].astype("int64")

    return out.drop_duplicates().reset_index(drop=True)


def clean_neighbourhoods(df: pd.DataFrame) -> pd.DataFrame:
    """Clean the neighbourhoods reference table."""
    out = standardise_columns(df)
    if "neighbourhood_group" in out.columns:
        out = out.drop(columns=["neighbourhood_group"])
    if "neighbourhood" in out.columns:
        out = out.dropna(subset=["neighbourhood"])
        out["neighbourhood"] = out["neighbourhood"].astype(str).str.strip()
    return out.drop_duplicates().reset_index(drop=True)


def load_and_clean_listings(
    data_dir: Optional[Path] = None,
    nrows: Optional[int] = None,
) -> pd.DataFrame:
    """Load listings from data_collection and return a cleaned DataFrame."""
    return clean_listings(load_listings(data_dir=data_dir, nrows=nrows))


def load_and_clean_reviews(
    data_dir: Optional[Path] = None,
    nrows: Optional[int] = None,
) -> pd.DataFrame:
    """Load reviews from data_collection and return a cleaned DataFrame."""
    return clean_reviews(load_reviews(data_dir=data_dir, nrows=nrows))


def load_and_clean_neighbourhoods(
    data_dir: Optional[Path] = None,
    nrows: Optional[int] = None,
) -> pd.DataFrame:
    """Load neighbourhoods from data_collection and return a cleaned DataFrame."""
    return clean_neighbourhoods(load_neighbourhoods(data_dir=data_dir, nrows=nrows))


def load_and_clean_datasets(
    data_dir: Optional[Path] = None,
    nrows_listings: Optional[int] = None,
    nrows_reviews: Optional[int] = None,
    nrows_neighbourhoods: Optional[int] = None,
) -> Dict[str, pd.DataFrame]:
    """Load all processed datasets via data_collection and clean each table."""
    raw_processed = load_processed_datasets(
        data_dir=data_dir,
        nrows_listings=nrows_listings,
        nrows_reviews=nrows_reviews,
        nrows_neighbourhoods=nrows_neighbourhoods,
    )
    return {
        "listings": clean_listings(raw_processed["listings"]),
        "reviews": clean_reviews(raw_processed["reviews"]),
        "neighbourhoods": clean_neighbourhoods(raw_processed["neighbourhoods"]),
    }