"""Unit and integration tests for src/transformation.py."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.transformation import (
    add_stay_category,
    build_transformed_tables,
    count_by,
    host_type_summary,
    join_listings_reviews_count,
    neighbourhood_summary,
    price_bins,
    reviews_by_month,
    reviews_per_year,
    room_type_summary,
)


def _sample_clean_listings() -> pd.DataFrame:
    """Create a small cleaned listings DataFrame for deterministic unit tests."""
    return pd.DataFrame(
        {
            "id": [1, 2, 3, 4],
            "host_id": [10, 10, 20, 30],
            "neighbourhood": ["Montmartre", "Montmartre", "Le Louvre", "Passy"],
            "room_type": [
                "Entire home/apt",
                "Entire home/apt",
                "Private room",
                "Entire home/apt",
            ],
            "price": [120.0, 240.0, 80.0, 450.0],
            "minimum_nights": [2, 45, 1, 7],
            "number_of_reviews": [10, 0, 5, 2],
            "reviews_per_month": [1.2, 0.0, 0.8, 0.3],
            "is_entire_home": [True, True, False, True],
            "multi_listing_host": [True, True, False, False],
            "calculated_host_listings_count": [2, 2, 1, 1],
            "availability_365": [180.0, 30.0, 250.0, 120.0],
        }
    )


def _sample_clean_reviews() -> pd.DataFrame:
    """Create a small cleaned reviews DataFrame across multiple years and months."""
    return pd.DataFrame(
        {
            "listing_id": [1, 1, 3, 1],
            "date": pd.to_datetime(
                ["2023-06-15", "2024-09-20", "2024-09-25", "2024-12-05"]
            ),
        }
    )


def test_count_by_computes_counts_and_shares_without_mutation():
    df = _sample_clean_listings()
    snapshot = df.copy(deep=True)

    result = count_by(df, "neighbourhood")

    pd.testing.assert_frame_equal(df, snapshot)
    assert list(result.columns) == ["neighbourhood", "rows", "share"]
    assert result.loc[0, "neighbourhood"] == "Montmartre"
    assert result.loc[0, "rows"] == 2
    assert result.loc[0, "share"] == 0.5
    assert round(result["share"].sum(), 3) == 1.0


def test_neighbourhood_summary_aggregates_without_mutation():
    df = _sample_clean_listings()
    snapshot = df.copy(deep=True)

    summary = neighbourhood_summary(df)

    pd.testing.assert_frame_equal(df, snapshot)
    assert len(summary) == 3
    assert summary.loc[0, "neighbourhood"] == "Montmartre"
    assert summary.loc[0, "n_listings"] == 2
    assert summary.loc[0, "mean_price"] == 180.0
    assert summary.loc[0, "median_price"] == 180.0
    assert summary.loc[0, "share_entire"] == 100.0
    assert summary.loc[0, "share_multi_host"] == 100.0


def test_room_type_summary_and_host_type_summary():
    df = _sample_clean_listings()

    by_room = room_type_summary(df)
    assert set(by_room["room_type"]) == {"Entire home/apt", "Private room"}
    assert by_room.loc[0, "room_type"] == "Entire home/apt"
    assert by_room.loc[0, "n_listings"] == 3

    by_host = host_type_summary(df)
    assert list(by_host["host_type"]) == ["Single listing", "Multi listing"]
    assert by_host.loc[by_host["host_type"] == "Multi listing", "n_hosts"].iloc[0] == 1
    assert by_host.loc[by_host["host_type"] == "Single listing", "n_hosts"].iloc[0] == 2


def test_add_stay_category_and_price_bins_without_mutation():
    df = _sample_clean_listings()
    snapshot = df.copy(deep=True)

    with_stay = add_stay_category(df, short_term_max_nights=30)
    with_bins = price_bins(with_stay)

    pd.testing.assert_frame_equal(df, snapshot)
    assert "stay_category" not in df.columns
    assert "price_bin" not in df.columns
    assert with_stay["stay_category"].tolist() == [
        "short_term",
        "long_term",
        "short_term",
        "short_term",
    ]
    assert with_bins["price_bin"].tolist() == [
        "101-200",
        "201-350",
        "<=100",
        "351-600",
    ]


def test_reviews_per_year_and_reviews_by_month():
    reviews = _sample_clean_reviews()
    snapshot = reviews.copy(deep=True)

    per_year = reviews_per_year(reviews)
    by_month = reviews_by_month(reviews)

    pd.testing.assert_frame_equal(reviews, snapshot)
    assert per_year.to_dict(orient="records") == [
        {"year": 2023, "n_reviews": 1},
        {"year": 2024, "n_reviews": 3},
    ]
    assert set(by_month["month"]) == {6, 9, 12}
    sept_row = by_month[by_month["month"] == 9].iloc[0]
    assert sept_row["month_name"] == "September"
    assert sept_row["n_reviews"] == 2


def test_join_listings_reviews_count():
    listings = _sample_clean_listings()
    reviews = _sample_clean_reviews()

    joined = join_listings_reviews_count(listings, reviews)

    assert "reviews_in_file" in joined.columns
    assert joined["reviews_in_file"].dtype == np.int64
    assert joined.loc[joined["id"] == 1, "reviews_in_file"].iloc[0] == 3
    assert joined.loc[joined["id"] == 2, "reviews_in_file"].iloc[0] == 0
    assert joined.loc[joined["id"] == 3, "reviews_in_file"].iloc[0] == 1


@pytest.mark.integration
def test_build_transformed_tables_real_data():
    """Verify end-to-end table shapes on the processed Paris Airbnb dataset."""
    project_root = Path(__file__).resolve().parents[1]
    processed_dir = project_root / "data" / "processed"
    if not processed_dir.exists():
        pytest.skip("data/processed directory does not exist yet")

    tables = build_transformed_tables(data_dir=processed_dir)
    assert tables["listings"].shape == (77149, 25)
    assert tables["reviews"].shape == (2473359, 2)
    assert tables["neighbourhoods"].shape == (20, 1)
    assert tables["by_neighbourhood"].shape == (20, 9)
    assert tables["by_room_type"].shape == (4, 7)
    assert tables["by_host_type"].shape == (2, 8)
    assert tables["reviews_per_year"].shape == (17, 2)
    assert tables["reviews_by_month"].shape == (12, 3)