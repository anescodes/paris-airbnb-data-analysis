"""Transformation functions for the Paris Airbnb project.

Derived variables, summary aggregations, and joins. Each function takes a
DataFrame and returns a new one without mutating its input.
"""

from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from src.data_cleaning import load_and_clean_datasets


def count_by(df: pd.DataFrame, column: str) -> pd.DataFrame:
    """Return row counts and share of total per value of `column`, largest first."""
    counts = df[column].value_counts(dropna=False)
    total = counts.sum()
    shares = (counts / total).round(3) if total > 0 else counts.astype(float)
    out = counts.rename_axis(column).reset_index(name="rows")
    out["share"] = shares.values
    return out.reset_index(drop=True)


def neighbourhood_summary(listings: pd.DataFrame) -> pd.DataFrame:
    """Aggregate key market metrics by neighbourhood."""
    agg_spec: Dict[str, tuple] = {"n_listings": ("id", "count")}

    if "price" in listings.columns:
        agg_spec["mean_price"] = ("price", "mean")
        agg_spec["median_price"] = ("price", "median")
    if "number_of_reviews" in listings.columns:
        agg_spec["mean_reviews"] = ("number_of_reviews", "mean")
    if "availability_365" in listings.columns:
        agg_spec["mean_availability"] = ("availability_365", "mean")
    if "is_entire_home" in listings.columns:
        agg_spec["share_entire"] = ("is_entire_home", "mean")
    if "multi_listing_host" in listings.columns:
        agg_spec["share_multi_host"] = ("multi_listing_host", "mean")
    if "minimum_nights" in listings.columns:
        agg_spec["mean_min_nights"] = ("minimum_nights", "mean")

    summary = listings.groupby("neighbourhood", dropna=False).agg(**agg_spec).reset_index()

    for col in ["mean_price", "median_price", "mean_reviews", "mean_availability", "mean_min_nights"]:
        if col in summary.columns:
            summary[col] = summary[col].round(1)

    for pct_col in ["share_entire", "share_multi_host"]:
        if pct_col in summary.columns:
            summary[pct_col] = (summary[pct_col] * 100).round(1)

    return summary.sort_values("n_listings", ascending=False).reset_index(drop=True)


def room_type_summary(listings: pd.DataFrame) -> pd.DataFrame:
    """Aggregate key metrics by room_type."""
    agg_spec: Dict[str, tuple] = {"n_listings": ("id", "count")}

    if "price" in listings.columns:
        agg_spec["mean_price"] = ("price", "mean")
        agg_spec["median_price"] = ("price", "median")
    if "number_of_reviews" in listings.columns:
        agg_spec["mean_reviews"] = ("number_of_reviews", "mean")
    if "availability_365" in listings.columns:
        agg_spec["mean_availability"] = ("availability_365", "mean")
    if "multi_listing_host" in listings.columns:
        agg_spec["share_multi_host"] = ("multi_listing_host", "mean")

    summary = listings.groupby("room_type", dropna=False).agg(**agg_spec).reset_index()

    for col in ["mean_price", "median_price", "mean_reviews", "mean_availability"]:
        if col in summary.columns:
            summary[col] = summary[col].round(1)

    if "share_multi_host" in summary.columns:
        summary["share_multi_host"] = (summary["share_multi_host"] * 100).round(1)

    return summary.sort_values("n_listings", ascending=False).reset_index(drop=True)


def host_type_summary(listings: pd.DataFrame) -> pd.DataFrame:
    """Compare single-listing hosts vs multi-listing hosts."""
    df = listings.copy()
    if "multi_listing_host" not in df.columns:
        count_col = (
            "calculated_host_listings_count"
            if "calculated_host_listings_count" in df.columns
            else None
        )
        if count_col is not None:
            df["multi_listing_host"] = pd.to_numeric(df[count_col], errors="coerce").fillna(1) > 1
        else:
            df["multi_listing_host"] = False

    agg_spec: Dict[str, tuple] = {"n_listings": ("id", "count")}
    if "host_id" in df.columns:
        agg_spec["n_hosts"] = ("host_id", "nunique")
    if "price" in df.columns:
        agg_spec["mean_price"] = ("price", "mean")
        agg_spec["median_price"] = ("price", "median")
    if "number_of_reviews" in df.columns:
        agg_spec["mean_reviews"] = ("number_of_reviews", "mean")
    if "availability_365" in df.columns:
        agg_spec["mean_availability"] = ("availability_365", "mean")
    if "calculated_host_listings_count" in df.columns:
        agg_spec["mean_listings_per_host"] = ("calculated_host_listings_count", "mean")

    summary = df.groupby("multi_listing_host", dropna=False).agg(**agg_spec).reset_index()
    summary["host_type"] = summary["multi_listing_host"].map(
        {False: "Single listing", True: "Multi listing"}
    )

    for col in [
        "mean_price",
        "median_price",
        "mean_reviews",
        "mean_availability",
        "mean_listings_per_host",
    ]:
        if col in summary.columns:
            summary[col] = summary[col].round(1)

    ordered_cols: List[str] = [
        c
        for c in [
            "host_type",
            "n_listings",
            "n_hosts",
            "mean_price",
            "median_price",
            "mean_reviews",
            "mean_availability",
            "mean_listings_per_host",
        ]
        if c in summary.columns
    ]
    return summary[ordered_cols].reset_index(drop=True)


def add_stay_category(
    listings: pd.DataFrame,
    short_term_max_nights: int = 30,
) -> pd.DataFrame:
    """Classify listings into short_term vs long_term based on minimum_nights."""
    df = listings.copy()
    nights = pd.to_numeric(df["minimum_nights"], errors="coerce")
    df["stay_category"] = np.where(
        nights <= short_term_max_nights,
        "short_term",
        "long_term",
    )
    return df


def price_bins(
    listings: pd.DataFrame,
    bins: Optional[Sequence[float]] = None,
    labels: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    """Add a `price_bin` categorical column without mutating the input."""
    df = listings.copy()
    resolved_bins = list(bins) if bins is not None else [0, 100, 200, 350, 600, np.inf]
    resolved_labels = (
        list(labels)
        if labels is not None
        else ["<=100", "101-200", "201-350", "351-600", ">600"]
    )
    df["price_bin"] = pd.cut(
        df["price"],
        bins=resolved_bins,
        labels=resolved_labels,
        right=True,
    )
    return df


def reviews_per_year(reviews: pd.DataFrame) -> pd.DataFrame:
    """Count reviews by year from the reviews table."""
    r = reviews.copy()
    r["year"] = pd.to_datetime(r["date"], errors="coerce").dt.year
    r = r.dropna(subset=["year"])
    r["year"] = r["year"].astype("int64")
    return (
        r.groupby("year")
        .size()
        .reset_index(name="n_reviews")
        .sort_values("year")
        .reset_index(drop=True)
    )


def reviews_by_month(reviews: pd.DataFrame) -> pd.DataFrame:
    """Count reviews by calendar month (1-12) across all years to inspect seasonality."""
    r = reviews.copy()
    dates = pd.to_datetime(r["date"], errors="coerce")
    r["month"] = dates.dt.month
    r["month_name"] = dates.dt.month_name()
    r = r.dropna(subset=["month"])
    r["month"] = r["month"].astype("int64")
    return (
        r.groupby(["month", "month_name"], as_index=False)
        .size()
        .rename(columns={"size": "n_reviews"})
        .sort_values("month")
        .reset_index(drop=True)
    )


def join_listings_reviews_count(
    listings: pd.DataFrame,
    reviews: pd.DataFrame,
) -> pd.DataFrame:
    """Attach `reviews_in_file` per listing to validate `number_of_reviews`."""
    counts = reviews.groupby("listing_id").size().rename("reviews_in_file")
    out = listings.merge(counts, left_on="id", right_index=True, how="left")
    out["reviews_in_file"] = out["reviews_in_file"].fillna(0).astype("int64")
    return out


def build_transformed_tables(
    data_dir: Optional[Path] = None,
    nrows_listings: Optional[int] = None,
    nrows_reviews: Optional[int] = None,
    nrows_neighbourhoods: Optional[int] = None,
) -> Dict[str, pd.DataFrame]:
    """Load and clean datasets, then build transformed tables for EDA and analysis."""
    cleaned = load_and_clean_datasets(
        data_dir=data_dir,
        nrows_listings=nrows_listings,
        nrows_reviews=nrows_reviews,
        nrows_neighbourhoods=nrows_neighbourhoods,
    )
    listings_enriched = join_listings_reviews_count(cleaned["listings"], cleaned["reviews"])
    listings_enriched = add_stay_category(listings_enriched)
    listings_enriched = price_bins(listings_enriched)

    return {
        "listings": listings_enriched,
        "reviews": cleaned["reviews"],
        "neighbourhoods": cleaned["neighbourhoods"],
        "by_neighbourhood": neighbourhood_summary(listings_enriched),
        "by_room_type": room_type_summary(listings_enriched),
        "by_host_type": host_type_summary(listings_enriched),
        "reviews_per_year": reviews_per_year(cleaned["reviews"]),
        "reviews_by_month": reviews_by_month(cleaned["reviews"]),
    }