"""Statistical and market analysis functions for the Paris Airbnb project.

Consumes cleaned and transformed tables from `src.transformation` to answer the
core research questions without mutating input DataFrames.
"""

from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from scipy import stats

from src.transformation import (
    build_transformed_tables,
    host_type_summary,
    neighbourhood_summary,
    reviews_by_month,
    reviews_per_year,
    room_type_summary,
)


def price_distribution_stats(
    listings: pd.DataFrame,
    group_col: Optional[str] = None,
) -> pd.DataFrame:
    """Compute central tendency, spread (STD, IQR), and percentiles for `price`."""
    df = listings.dropna(subset=["price"]).copy()
    if df.empty:
        return pd.DataFrame()

    def _summarize(series: pd.Series) -> pd.Series:
        q25 = float(series.quantile(0.25))
        q50 = float(series.quantile(0.50))
        q75 = float(series.quantile(0.75))
        return pd.Series(
            {
                "n_priced": int(series.count()),
                "mean": round(float(series.mean()), 2),
                "std": round(float(series.std(ddof=1)), 2) if len(series) > 1 else 0.0,
                "min": round(float(series.min()), 2),
                "p10": round(float(series.quantile(0.10)), 2),
                "q25": round(q25, 2),
                "median": round(q50, 2),
                "q75": round(q75, 2),
                "iqr": round(q75 - q25, 2),
                "p90": round(float(series.quantile(0.90)), 2),
                "p95": round(float(series.quantile(0.95)), 2),
                "max": round(float(series.max()), 2),
            }
        )

    if group_col is None:
        summary = _summarize(df["price"]).to_frame().T
        summary.insert(0, "segment", "All Paris")
        return summary.reset_index(drop=True)

    grouped = (
        df.groupby(group_col, dropna=False, observed=False)["price"]
        .apply(_summarize)
        .unstack()
        .reset_index()
    )
    grouped["n_priced"] = grouped["n_priced"].astype("int64")
    return grouped.sort_values("median", ascending=False).reset_index(drop=True)


def top_bottom_neighbourhoods(
    listings: pd.DataFrame,
    metric: str = "n_listings",
    top_n: int = 5,
    min_listings: int = 30,
) -> Dict[str, pd.DataFrame]:
    """Return top-N and bottom-N neighbourhoods ranked by a summary metric."""
    summary = neighbourhood_summary(listings)
    if metric not in summary.columns:
        raise ValueError(f"Unknown metric '{metric}'. Available: {list(summary.columns)}")

    filtered = summary[summary["n_listings"] >= min_listings].dropna(subset=[metric])
    ranked = filtered.sort_values(metric, ascending=False).reset_index(drop=True)

    return {
        "top": ranked.head(top_n).reset_index(drop=True),
        "bottom": ranked.tail(top_n).sort_values(metric, ascending=True).reset_index(drop=True),
    }


def market_concentration(listings: pd.DataFrame, top_k: int = 5) -> Dict[str, float]:
    """Measure supply concentration across neighbourhoods and multi-listing hosts."""
    total_listings = len(listings)
    if total_listings == 0:
        return {
            "total_listings": 0,
            "top_k_neighbourhood_share_pct": 0.0,
            "multi_host_listing_share_pct": 0.0,
            "entire_home_share_pct": 0.0,
        }

    by_hood = neighbourhood_summary(listings)
    top_k_listings = int(by_hood.head(top_k)["n_listings"].sum())
    top_k_share = round((top_k_listings / total_listings) * 100, 2)

    multi_share = (
        round(float(listings["multi_listing_host"].mean()) * 100, 2)
        if "multi_listing_host" in listings.columns
        else np.nan
    )
    entire_share = (
        round(float(listings["is_entire_home"].mean()) * 100, 2)
        if "is_entire_home" in listings.columns
        else np.nan
    )

    return {
        "total_listings": int(total_listings),
        "top_k_neighbourhoods": int(top_k),
        "top_k_neighbourhood_share_pct": top_k_share,
        "multi_host_listing_share_pct": multi_share,
        "entire_home_share_pct": entire_share,
    }


def pairwise_correlations(
    listings: pd.DataFrame,
    columns: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    """Compute Pearson and Spearman correlations with p-values for numeric pairs."""
    default_cols = [
        "price",
        "availability_365",
        "minimum_nights",
        "number_of_reviews",
        "reviews_per_month",
        "calculated_host_listings_count",
    ]
    selected = [c for c in (columns or default_cols) if c in listings.columns]

    rows: List[Dict[str, object]] = []
    for i, col_x in enumerate(selected):
        for col_y in selected[i + 1 :]:
            pair = listings[[col_x, col_y]].dropna()
            if len(pair) < 3:
                continue
            x = pd.to_numeric(pair[col_x], errors="coerce").to_numpy()
            y = pd.to_numeric(pair[col_y], errors="coerce").to_numpy()
            if np.std(x) == 0 or np.std(y) == 0:
                continue

            pearson_r, pearson_p = stats.pearsonr(x, y)
            spearman_rho, spearman_p = stats.spearmanr(x, y)
            rows.append(
                {
                    "var_x": col_x,
                    "var_y": col_y,
                    "n_pairs": int(len(pair)),
                    "pearson_r": round(float(pearson_r), 4),
                    "pearson_p": float(pearson_p),
                    "spearman_rho": round(float(spearman_rho), 4),
                    "spearman_p": float(spearman_p),
                }
            )

    return pd.DataFrame(rows)


def stay_regulation_breakdown(listings: pd.DataFrame) -> pd.DataFrame:
    """Compare short-term vs long-term listings (Paris 30-night threshold)."""
    df = listings.copy()
    if "stay_category" not in df.columns:
        nights = pd.to_numeric(df["minimum_nights"], errors="coerce")
        df["stay_category"] = np.where(nights <= 30, "short_term", "long_term")

    agg_spec: Dict[str, tuple] = {
        "n_listings": ("id", "count"),
        "median_min_nights": ("minimum_nights", "median"),
    }
    if "price" in df.columns:
        agg_spec["mean_price"] = ("price", "mean")
        agg_spec["median_price"] = ("price", "median")
    if "availability_365" in df.columns:
        agg_spec["mean_availability"] = ("availability_365", "mean")
    if "number_of_reviews" in df.columns:
        agg_spec["mean_reviews"] = ("number_of_reviews", "mean")

    out = df.groupby("stay_category", dropna=False).agg(**agg_spec).reset_index()
    total = out["n_listings"].sum()
    out["share_pct"] = ((out["n_listings"] / total) * 100).round(2) if total > 0 else 0.0

    for col in ["mean_price", "median_price", "mean_availability", "mean_reviews", "median_min_nights"]:
        if col in out.columns:
            out[col] = out[col].round(1)

    return out.sort_values("n_listings", ascending=False).reset_index(drop=True)


def review_trends_and_seasonality(reviews: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    """Compute annual review growth (YoY %) and monthly seasonal index."""
    yearly = reviews_per_year(reviews).copy()
    if not yearly.empty:
        yearly["yoy_change_pct"] = (yearly["n_reviews"].pct_change() * 100).round(1)
        total_reviews = yearly["n_reviews"].sum()
        yearly["share_pct"] = (
            ((yearly["n_reviews"] / total_reviews) * 100).round(2) if total_reviews > 0 else 0.0
        )

    monthly = reviews_by_month(reviews).copy()
    if not monthly.empty:
        avg_month = monthly["n_reviews"].mean()
        monthly["seasonal_index"] = (
            (monthly["n_reviews"] / avg_month).round(2) if avg_month > 0 else 0.0
        )

    return {
        "yearly": yearly,
        "monthly": monthly,
    }


def run_full_analysis(
    data_dir: Optional[Path] = None,
    nrows_listings: Optional[int] = None,
    nrows_reviews: Optional[int] = None,
    nrows_neighbourhoods: Optional[int] = None,
) -> Dict[str, object]:
    """Execute the full analysis pipeline on top of `build_transformed_tables`."""
    tables = build_transformed_tables(
        data_dir=data_dir,
        nrows_listings=nrows_listings,
        nrows_reviews=nrows_reviews,
        nrows_neighbourhoods=nrows_neighbourhoods,
    )
    listings = tables["listings"]
    reviews = tables["reviews"]

    price_by_room = (
        price_distribution_stats(listings, group_col="room_type")
        if "room_type" in listings.columns
        else pd.DataFrame()
    )
    review_stats = review_trends_and_seasonality(reviews)

    return {
        "overall_price_stats": price_distribution_stats(listings),
        "price_stats_by_room_type": price_by_room,
        "market_concentration": market_concentration(listings, top_k=5),
        "neighbourhood_rankings_by_supply": top_bottom_neighbourhoods(
            listings, metric="n_listings", top_n=5, min_listings=1
        ),
        "neighbourhood_rankings_by_price": top_bottom_neighbourhoods(
            listings, metric="median_price", top_n=5, min_listings=30
        ),
        "by_neighbourhood": tables["by_neighbourhood"],
        "by_room_type": tables["by_room_type"],
        "by_host_type": host_type_summary(listings),
        "stay_regulation": stay_regulation_breakdown(listings),
        "correlations": pairwise_correlations(listings),
        "reviews_yearly_growth": review_stats["yearly"],
        "reviews_seasonality": review_stats["monthly"],
    }