"""Comprehensive unit and integration tests for src/data_cleaning.py."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data_cleaning import (
    clean_listings,
    clean_neighbourhoods,
    clean_reviews,
    load_and_clean_datasets,
    load_and_clean_listings,
    load_and_clean_neighbourhoods,
    load_and_clean_reviews,
    standardise_columns,
)


def _sample_listings_df() -> pd.DataFrame:
    """Create a realistic sample listings DataFrame with messy columns and edge cases."""
    rows = []
    for i in range(1, 205):
        rows.append(
            {
                " ID ": float(i),
                "Host ID": float(1000 + i),
                "Neighbourhood": "Le Louvre" if i % 2 == 0 else "Montmartre",
                "Neighbourhood Group": None,
                "Latitude": 48.8566 + (i * 0.0001),
                "Longitude": 2.3522 + (i * 0.0001),
                "Room Type": "Entire home/apt" if i % 3 != 0 else "Private room",
                "Price": f"€{100 + (i % 50)}.00",
                "Minimum Nights": 2.0 if i % 10 != 0 else np.nan,
                "Number of Reviews": float(i % 15),
                "Last Review": "2025-06-15" if i % 4 != 0 else None,
                "Reviews per Month": 1.5 if i % 4 != 0 else np.nan,
                "Calculated Host Listings Count": 2.0 if i % 5 == 0 else 1.0,
            }
        )
    # Add an extreme price outlier at the end so the 99.5th percentile cap triggers
    rows[-1]["Price"] = "€99,999.00"
    return pd.DataFrame(rows)


def test_standardise_columns_normalises_names_and_does_not_mutate():
    raw = pd.DataFrame({"  Listing ID ": [1], "Room-Type!!": ["Entire home/apt"], "Price ($)": [120]})
    snapshot = raw.copy(deep=True)

    cleaned = standardise_columns(raw)

    pd.testing.assert_frame_equal(raw, snapshot)
    assert list(cleaned.columns) == ["listing_id", "room_type", "price"]


def test_clean_listings_types_flags_and_immutability():
    raw = _sample_listings_df()
    snapshot = raw.copy(deep=True)

    cleaned = clean_listings(raw)

    # Original DataFrame must remain untouched
    pd.testing.assert_frame_equal(raw, snapshot)

    # Dropped empty/unused column
    assert "neighbourhood_group" not in cleaned.columns

    # Expected dtypes
    assert cleaned["id"].dtype == np.int64
    assert cleaned["host_id"].dtype == np.int64
    assert pd.api.types.is_float_dtype(cleaned["price"])
    assert cleaned["minimum_nights"].dtype == np.int64
    assert cleaned["number_of_reviews"].dtype == np.int64
    assert cleaned["calculated_host_listings_count"].dtype == np.int64
    assert pd.api.types.is_datetime64_any_dtype(cleaned["last_review"])
    assert cleaned["reviews_per_month"].dtype == np.float64

    # Derived flags exist and have expected boolean values
    expected_flags = {"has_price", "has_reviews", "is_entire_home", "multi_listing_host"}
    assert expected_flags.issubset(cleaned.columns)
    for col in expected_flags:
        assert cleaned[col].dtype == bool

    # Missing minimum_nights imputed with median (2)
    assert (cleaned["minimum_nights"] >= 1).all()
    assert not cleaned["minimum_nights"].isna().any()

    # Missing reviews_per_month imputed with 0.0
    assert (cleaned["reviews_per_month"] >= 0.0).all()
    assert not cleaned["reviews_per_month"].isna().any()

    # Extreme outlier capped to NaN and has_price set to False
    assert pd.isna(cleaned.loc[len(cleaned) - 1, "price"])
    assert cleaned.loc[len(cleaned) - 1, "has_price"] is np.bool_(False)


def test_clean_listings_handles_missing_id_before_int_cast():
    df = pd.DataFrame(
        {
            "id": [10, np.nan, 30],
            "host_id": [100, 200, 300],
            "latitude": [48.85, 48.86, 48.87],
            "longitude": [2.35, 2.36, 2.37],
            "neighbourhood": ["Passy", "Passy", "Passy"],
            "price": ["120", "150", "180"],
            "minimum_nights": [1, 2, 3],
            "number_of_reviews": [5, 0, 10],
            "reviews_per_month": [0.5, np.nan, 1.2],
            "last_review": ["2025-01-01", None, "2025-02-01"],
            "room_type": ["Entire home/apt", "Private room", "Entire home/apt"],
            "calculated_host_listings_count": [1, 2, 1],
        }
    )

    cleaned = clean_listings(df)
    assert len(cleaned) == 2
    assert cleaned["id"].tolist() == [10, 30]


def test_clean_reviews_parses_dates_drops_invalid_and_deduplicates():
    raw = pd.DataFrame(
        {
            "Listing ID": ["501", "501", "502", None, "503"],
            "Date": ["2024-05-10", "2024-05-10", "2024-06-01", "2024-06-02", "not-a-date"],
        }
    )
    snapshot = raw.copy(deep=True)

    cleaned = clean_reviews(raw)

    pd.testing.assert_frame_equal(raw, snapshot)
    assert list(cleaned.columns) == ["listing_id", "date"]
    assert cleaned["listing_id"].dtype == np.int64
    assert pd.api.types.is_datetime64_any_dtype(cleaned["date"])
    assert len(cleaned) == 2
    assert cleaned["listing_id"].tolist() == [501, 502]


def test_clean_neighbourhoods_strips_whitespace_and_deduplicates():
    raw = pd.DataFrame(
        {
            "Neighbourhood": ["  Louvre  ", "Louvre", "Montmartre", None, "  "],
            "Neighbourhood Group": [None, None, None, None, None],
        }
    )
    snapshot = raw.copy(deep=True)

    cleaned = clean_neighbourhoods(raw)

    pd.testing.assert_frame_equal(raw, snapshot)
    assert "neighbourhood_group" not in cleaned.columns
    assert "Louvre" in cleaned["neighbourhood"].tolist()
    assert "Montmartre" in cleaned["neighbourhood"].tolist()


def test_load_and_clean_from_custom_processed_dir(tmp_path: Path):
    processed_dir = tmp_path / "data" / "processed"
    processed_dir.mkdir(parents=True)

    _sample_listings_df().to_csv(processed_dir / "listing.csv", index=False)
    pd.DataFrame(
        {
            "listing_id": [1, 1, 2],
            "date": ["2025-01-10", "2025-01-10", "2025-01-12"],
        }
    ).to_csv(processed_dir / "reviews.csv", index=False)
    pd.DataFrame(
        {
            "neighbourhood": ["Le Louvre", "Montmartre", "Le Louvre"],
        }
    ).to_csv(processed_dir / "neighbourhoods .csv", index=False)

    listings = load_and_clean_listings(data_dir=processed_dir)
    reviews = load_and_clean_reviews(data_dir=processed_dir)
    neighbourhoods = load_and_clean_neighbourhoods(data_dir=processed_dir)
    bundle = load_and_clean_datasets(data_dir=processed_dir)

    assert len(listings) == 204
    assert len(reviews) == 2
    assert len(neighbourhoods) == 2
    assert set(bundle.keys()) == {"listings", "reviews", "neighbourhoods"}
    assert len(bundle["listings"]) == len(listings)
    assert len(bundle["reviews"]) == len(reviews)
    assert len(bundle["neighbourhoods"]) == len(neighbourhoods)


@pytest.mark.integration
def test_real_processed_datasets_end_to_end():
    """Run against the actual project data/processed/ files if present."""
    project_root = Path(__file__).resolve().parents[1]
    processed_dir = project_root / "data" / "processed"
    if not processed_dir.exists():
        pytest.skip("data/processed directory does not exist yet")

    bundle = load_and_clean_datasets(data_dir=processed_dir)
    assert len(bundle["listings"]) > 0
    assert len(bundle["reviews"]) > 0
    assert len(bundle["neighbourhoods"]) == 20