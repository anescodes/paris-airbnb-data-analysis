"""Unit and integration tests for src/analysis.py."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.analysis import (
    market_concentration,
    pairwise_correlations,
    price_distribution_stats,
    review_trends_and_seasonality,
    run_full_analysis,
    stay_regulation_breakdown,
    top_bottom_neighbourhoods,
)


def _sample_listings() -> pd.DataFrame:
    """Create a deterministic listings DataFrame for unit tests."""
    return pd.DataFrame(
        {
            "id": [1, 2, 3, 4, 5, 6],
            "host_id": [101, 101, 102, 103, 104, 105],
            "neighbourhood": [
                "Quartier A",
                "Quartier A",
                "Quartier A",
                "Quartier B",
                "Quartier B",
                "Quartier C",
            ],
            "room_type": [
                "Entire home/apt",
                "Entire home/apt",
                "Private room",
                "Entire home/apt",
                "Hotel room",
                "Entire home/apt",
            ],
            "price": [100.0, 200.0, 150.0, 300.0, np.nan, 400.0],
            "minimum_nights": [2, 3, 30, 45, 5, 1],
            "number_of_reviews": [20, 10, 5, 1, 8, 30],
            "reviews_per_month": [2.0, 1.0, 0.4, 0.1, 0.7, 3.1],
            "calculated_host_listings_count": [2, 2, 1, 1, 1, 1],
            "multi_listing_host": [True, True, False, False, False, False],
            "is_entire_home": [True, True, False, True, False, True],
            "availability_365": [120.0, 150.0, 200.0, 300.0, 90.0, 60.0],
        }
    )


def _sample_reviews() -> pd.DataFrame:
    """Create a deterministic reviews DataFrame across two years and months."""
    return pd.DataFrame(
        {
            "listing_id": [1, 1, 2, 3, 6, 6],
            "date": pd.to_datetime(
                [
                    "2023-01-10",
                    "2023-05-12",
                    "2024-01-15",
                    "2024-05-20",
                    "2024-05-25",
                    "2024-09-01",
                ]
            ),
        }
    )


def test_price_distribution_stats_overall_and_grouped_without_mutation():
    df = _sample_listings()
    snapshot = df.copy(deep=True)

    overall = price_distribution_stats(df)
    pd.testing.assert_frame_equal(df, snapshot)
    assert len(overall) == 1
    assert overall.loc[0, "segment"] == "All Paris"
    assert overall.loc[0, "n_priced"] == 5
    assert overall.loc[0, "median"] == 200.0
    assert overall.loc[0, "iqr"] == 150.0

    grouped = price_distribution_stats(df, group_col="room_type")
    pd.testing.assert_frame_equal(df, snapshot)
    assert "Entire home/apt" in grouped["room_type"].values


def test_top_bottom_neighbourhoods_and_market_concentration():
    df = _sample_listings()
    snapshot = df.copy(deep=True)

    ranked = top_bottom_neighbourhoods(df, metric="n_listings", top_n=2, min_listings=1)
    pd.testing.assert_frame_equal(df, snapshot)
    assert ranked["top"].loc[0, "neighbourhood"] == "Quartier A"
    assert ranked["top"].loc[0, "n_listings"] == 3
    assert ranked["bottom"].loc[0, "neighbourhood"] == "Quartier C"

    conc = market_concentration(df, top_k=2)
    assert conc["total_listings"] == 6
    assert conc["top_k_neighbourhood_share_pct"] == round((5 / 6) * 100, 2)
    assert conc["multi_host_listing_share_pct"] == round((2 / 6) * 100, 2)
    assert conc["entire_home_share_pct"] == round((4 / 6) * 100, 2)


def test_pairwise_correlations_and_stay_regulation_breakdown():
    df = _sample_listings()
    snapshot = df.copy(deep=True)

    corr = pairwise_correlations(df, columns=["price", "availability_365", "minimum_nights"])
    pd.testing.assert_frame_equal(df, snapshot)
    assert not corr.empty
    assert {"var_x", "var_y", "n_pairs", "pearson_r", "spearman_rho"}.issubset(corr.columns)

    reg = stay_regulation_breakdown(df)
    pd.testing.assert_frame_equal(df, snapshot)
    assert set(reg["stay_category"]) == {"short_term", "long_term"}
    assert reg["share_pct"].sum() == pytest.approx(100.0, abs=0.1)


def test_review_trends_and_seasonality():
    reviews = _sample_reviews()
    snapshot = reviews.copy(deep=True)

    trends = review_trends_and_seasonality(reviews)
    pd.testing.assert_frame_equal(reviews, snapshot)

    yearly = trends["yearly"]
    assert list(yearly["year"]) == [2023, 2024]
    assert yearly.loc[yearly["year"] == 2024, "yoy_change_pct"].iloc[0] == 100.0

    monthly = trends["monthly"]
    assert not monthly.empty
    assert "seasonal_index" in monthly.columns


@pytest.mark.integration
def test_run_full_analysis_real_data():
    """Verify full analysis runs cleanly on processed Paris Airbnb data."""
    project_root = Path(__file__).resolve().parents[1]
    processed_dir = project_root / "data" / "processed"
    if not processed_dir.exists():
        pytest.skip("data/processed directory does not exist yet")

    results = run_full_analysis(data_dir=processed_dir)
    assert results["market_concentration"]["total_listings"] == 77149
    assert not results["overall_price_stats"].empty
    assert not results["correlations"].empty
    assert len(results["reviews_seasonality"]) == 12