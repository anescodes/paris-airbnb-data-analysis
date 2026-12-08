"""Visualization functions for the Paris Airbnb project.

Generates publication-ready charts from transformed and analyzed DataFrames
without mutating inputs, optionally saving figures to `reports/figures/`.
"""

from pathlib import Path
from typing import Dict, Optional, Union

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

matplotlib.use("Agg")

DEFAULT_FIGURES_DIR = Path(__file__).resolve().parents[1] / "reports" / "figures"

MONTH_ORDER = [
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
]


def _resolve_output_path(
    save_path: Optional[Union[str, Path]],
    default_filename: str,
    figures_dir: Optional[Union[str, Path]] = None,
) -> Optional[Path]:
    """Resolve destination path when saving is requested."""
    if save_path is not None:
        return Path(save_path)
    if figures_dir is not None:
        return Path(figures_dir) / default_filename
    return None


def _finalize_figure(fig: plt.Figure, out_path: Optional[Path]) -> plt.Figure:
    """Apply tight layout and optionally write figure to disk."""
    fig.tight_layout()
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
    return fig


def plot_price_distribution(
    listings: pd.DataFrame,
    price_col: str = "price",
    upper_percentile: float = 99.0,
    save_path: Optional[Union[str, Path]] = None,
    figures_dir: Optional[Union[str, Path]] = None,
) -> plt.Figure:
    """Plot histogram and boxplot of listing prices with median and mean markers."""
    prices = pd.to_numeric(listings[price_col], errors="coerce").dropna()
    if not prices.empty:
        cap = float(np.percentile(prices, upper_percentile))
        capped = prices[prices <= cap]
    else:
        capped = prices

    fig, (ax_hist, ax_box) = plt.subplots(
        nrows=2,
        ncols=1,
        figsize=(10, 6),
        sharex=True,
        gridspec_kw={"height_ratios": [3, 1]},
    )

    if capped.empty:
        ax_hist.text(0.5, 0.5, "No valid price values", ha="center", va="center")
        ax_hist.set_title("Paris Airbnb Nightly Price Distribution")
    else:
        median_val = float(capped.median())
        mean_val = float(capped.mean())

        ax_hist.hist(capped, bins=40, color="#2b6cb0", edgecolor="white", alpha=0.85)
        ax_hist.axvline(
            median_val,
            color="#d97706",
            linestyle="--",
            linewidth=2,
            label=f"Median: €{median_val:.1f}",
        )
        ax_hist.axvline(
            mean_val,
            color="#dc2626",
            linestyle="-.",
            linewidth=2,
            label=f"Mean: €{mean_val:.1f}",
        )
        ax_hist.set_ylabel("Number of Listings")
        ax_hist.set_title(
            f"Paris Airbnb Nightly Price Distribution (<= {upper_percentile:.0f}th Percentile)"
        )
        ax_hist.legend()
        ax_hist.grid(axis="y", alpha=0.25)

        ax_box.boxplot(
            capped,
            vert=False,
            patch_artist=True,
            boxprops={"facecolor": "#90cdf4", "color": "#2b6cb0"},
            medianprops={"color": "#d97706", "linewidth": 2},
        )
        ax_box.set_xlabel("Price (EUR per night)")
        ax_box.set_yticks([])
        ax_box.grid(axis="x", alpha=0.25)

    out_path = _resolve_output_path(save_path, "price_distribution.png", figures_dir)
    return _finalize_figure(fig, out_path)


def plot_top_neighbourhoods(
    by_neighbourhood: pd.DataFrame,
    metric: str = "n_listings",
    top_n: int = 10,
    title: Optional[str] = None,
    xlabel: Optional[str] = None,
    save_path: Optional[Union[str, Path]] = None,
    figures_dir: Optional[Union[str, Path]] = None,
) -> plt.Figure:
    """Plot horizontal bar chart of top-N Paris neighbourhoods for a given metric."""
    df = by_neighbourhood.dropna(subset=[metric]).sort_values(metric, ascending=False).head(top_n)
    df_plot = df.iloc[::-1]

    fig, ax = plt.subplots(figsize=(10, 6))
    if df_plot.empty:
        ax.text(0.5, 0.5, f"No data for metric '{metric}'", ha="center", va="center")
    else:
        ax.barh(df_plot["neighbourhood"].astype(str), df_plot[metric], color="#1e40af", alpha=0.88)
        ax.set_xlabel(xlabel or metric)
        ax.set_ylabel("Neighbourhood")
        ax.set_title(title or f"Top {top_n} Paris Neighbourhoods by {metric}")
        ax.grid(axis="x", alpha=0.25)

    default_name = f"top_{top_n}_neighbourhoods_{metric}.png"
    out_path = _resolve_output_path(save_path, default_name, figures_dir)
    return _finalize_figure(fig, out_path)


def plot_room_type_comparison(
    by_room_type: pd.DataFrame,
    metric: str = "median_price",
    save_path: Optional[Union[str, Path]] = None,
    figures_dir: Optional[Union[str, Path]] = None,
) -> plt.Figure:
    """Plot bar comparison across room types for listing counts or prices."""
    df = by_room_type.dropna(subset=[metric]).sort_values(metric, ascending=False)

    fig, ax = plt.subplots(figsize=(9, 5))
    if df.empty:
        ax.text(0.5, 0.5, f"No data for metric '{metric}'", ha="center", va="center")
    else:
        ax.bar(df["room_type"].astype(str), df[metric], color="#0f766e", alpha=0.88)
        ax.set_xlabel("Room Type")
        ax.set_ylabel(metric.replace("_", " ").title())
        ax.set_title(f"Paris Airbnb {metric.replace('_', ' ').title()} by Room Type")
        ax.tick_params(axis="x", rotation=15)
        ax.grid(axis="y", alpha=0.25)

    out_path = _resolve_output_path(save_path, f"room_type_{metric}.png", figures_dir)
    return _finalize_figure(fig, out_path)


def plot_reviews_over_time(
    reviews_per_year_df: pd.DataFrame,
    save_path: Optional[Union[str, Path]] = None,
    figures_dir: Optional[Union[str, Path]] = None,
) -> plt.Figure:
    """Plot annual review volume as a line chart with markers."""
    df = reviews_per_year_df.sort_values("year")

    fig, ax = plt.subplots(figsize=(10, 5))
    if df.empty:
        ax.text(0.5, 0.5, "No annual review data", ha="center", va="center")
    else:
        ax.plot(
            df["year"],
            df["n_reviews"],
            marker="o",
            linewidth=2.2,
            color="#b45309",
        )
        ax.set_xlabel("Year")
        ax.set_ylabel("Number of Reviews")
        ax.set_title("Paris Airbnb Annual Review Volume")
        ax.grid(True, alpha=0.25)

    out_path = _resolve_output_path(save_path, "reviews_per_year.png", figures_dir)
    return _finalize_figure(fig, out_path)


def plot_reviews_seasonality(
    reviews_by_month_df: pd.DataFrame,
    save_path: Optional[Union[str, Path]] = None,
    figures_dir: Optional[Union[str, Path]] = None,
) -> plt.Figure:
    """Plot review counts across calendar months (January-December) to highlight seasonality."""
    df = reviews_by_month_df.copy()
    if "month" in df.columns:
        df = df.sort_values("month")
    elif "month_name" in df.columns:
        cat_type = pd.CategoricalDtype(categories=MONTH_ORDER, ordered=True)
        df["month_name"] = df["month_name"].astype(cat_type)
        df = df.sort_values("month_name")

    labels = (
        df["month_name"].astype(str).str[:3]
        if "month_name" in df.columns
        else df["month"].astype(str)
    )

    fig, ax = plt.subplots(figsize=(10, 5))
    if df.empty:
        ax.text(0.5, 0.5, "No monthly review data", ha="center", va="center")
    else:
        ax.bar(labels, df["n_reviews"], color="#7c3aed", alpha=0.85)
        if "seasonal_index" in df.columns:
            ax.axhline(
                df["n_reviews"].mean(),
                color="#dc2626",
                linestyle="--",
                linewidth=1.5,
                label="Monthly Average",
            )
            ax.legend()
        ax.set_xlabel("Month")
        ax.set_ylabel("Number of Reviews")
        ax.set_title("Paris Airbnb Review Seasonality by Month")
        ax.grid(axis="y", alpha=0.25)

    out_path = _resolve_output_path(save_path, "reviews_seasonality.png", figures_dir)
    return _finalize_figure(fig, out_path)


def generate_all_figures(
    tables: Dict[str, pd.DataFrame],
    figures_dir: Optional[Union[str, Path]] = None,
) -> Dict[str, Path]:
    """Generate and save the core report figures from transformed/analyzed tables."""
    out_dir = Path(figures_dir) if figures_dir is not None else DEFAULT_FIGURES_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: Dict[str, Path] = {}

    if "listings" in tables and "price" in tables["listings"].columns:
        p_price = out_dir / "price_distribution.png"
        fig = plot_price_distribution(tables["listings"], save_path=p_price)
        plt.close(fig)
        saved["price_distribution"] = p_price

    if "by_neighbourhood" in tables and not tables["by_neighbourhood"].empty:
        hood_df = tables["by_neighbourhood"]
        if "n_listings" in hood_df.columns:
            p_supply = out_dir / "top_10_neighbourhoods_supply.png"
            fig = plot_top_neighbourhoods(
                hood_df,
                metric="n_listings",
                top_n=10,
                title="Top 10 Paris Neighbourhoods by Listing Count",
                xlabel="Number of Listings",
                save_path=p_supply,
            )
            plt.close(fig)
            saved["top_10_neighbourhoods_supply"] = p_supply

        if "median_price" in hood_df.columns:
            p_price_hood = out_dir / "top_10_neighbourhoods_median_price.png"
            fig = plot_top_neighbourhoods(
                hood_df,
                metric="median_price",
                top_n=10,
                title="Top 10 Paris Neighbourhoods by Median Price",
                xlabel="Median Nightly Price (EUR)",
                save_path=p_price_hood,
            )
            plt.close(fig)
            saved["top_10_neighbourhoods_median_price"] = p_price_hood

    if "by_room_type" in tables and not tables["by_room_type"].empty:
        room_df = tables["by_room_type"]
        if "median_price" in room_df.columns:
            p_room = out_dir / "room_type_median_price.png"
            fig = plot_room_type_comparison(room_df, metric="median_price", save_path=p_room)
            plt.close(fig)
            saved["room_type_median_price"] = p_room

    yearly_key = "reviews_yearly_growth" if "reviews_yearly_growth" in tables else "reviews_per_year"
    if yearly_key in tables and not tables[yearly_key].empty:
        p_yearly = out_dir / "reviews_per_year.png"
        fig = plot_reviews_over_time(tables[yearly_key], save_path=p_yearly)
        plt.close(fig)
        saved["reviews_per_year"] = p_yearly

    monthly_key = "reviews_seasonality" if "reviews_seasonality" in tables else "reviews_by_month"
    if monthly_key in tables and not tables[monthly_key].empty:
        p_monthly = out_dir / "reviews_seasonality.png"
        fig = plot_reviews_seasonality(tables[monthly_key], save_path=p_monthly)
        plt.close(fig)
        saved["reviews_seasonality"] = p_monthly

    return saved