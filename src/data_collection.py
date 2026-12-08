"""Data loading utilities for Paris Airbnb datasets stored in data/processed/."""

from pathlib import Path
from typing import Dict, Iterable, Optional

import pandas as pd


def get_project_root() -> Path:
    """Return the repository root directory (parent of src/)."""
    return Path(__file__).resolve().parents[1]


def get_processed_data_dir(data_dir: Optional[Path] = None) -> Path:
    """Resolve and validate the data/processed directory."""
    resolved_dir = Path(data_dir) if data_dir is not None else get_project_root() / "data" / "processed"
    if not resolved_dir.exists() or not resolved_dir.is_dir():
        raise FileNotFoundError(f"Processed data directory not found: {resolved_dir}")
    return resolved_dir


def _resolve_csv_path(directory: Path, candidates: Iterable[str], label: str) -> Path:
    """Find the first existing CSV file among candidate filenames."""
    for name in candidates:
        candidate_path = directory / name
        if candidate_path.is_file():
            return candidate_path

    # Fallback: match case-insensitively after stripping whitespace in filenames
    normalized_targets = {name.replace(" ", "").lower() for name in candidates}
    for file_path in directory.iterdir():
        if file_path.is_file() and file_path.suffix.lower() == ".csv":
            normalized_name = file_path.name.replace(" ", "").lower()
            if normalized_name in normalized_targets:
                return file_path

    checked = ", ".join(candidates)
    raise FileNotFoundError(
        f"Could not find {label} CSV in '{directory}'. Checked: [{checked}]"
    )


def load_csv(
    file_path: Path,
    nrows: Optional[int] = None,
    encoding: str = "utf-8",
) -> pd.DataFrame:
    """Load a CSV file into a pandas DataFrame with consistent defaults."""
    return pd.read_csv(
        file_path,
        encoding=encoding,
        low_memory=False,
        nrows=nrows,
    )


def load_listings(
    data_dir: Optional[Path] = None,
    nrows: Optional[int] = None,
) -> pd.DataFrame:
    """Load the processed listings CSV from data/processed/."""
    processed_dir = get_processed_data_dir(data_dir)
    csv_path = _resolve_csv_path(
        processed_dir,
        candidates=["listing.csv", "listings.csv"],
        label="listings",
    )
    return load_csv(csv_path, nrows=nrows)


def load_reviews(
    data_dir: Optional[Path] = None,
    nrows: Optional[int] = None,
) -> pd.DataFrame:
    """Load the processed reviews CSV from data/processed/."""
    processed_dir = get_processed_data_dir(data_dir)
    csv_path = _resolve_csv_path(
        processed_dir,
        candidates=["reviews.csv", "review.csv"],
        label="reviews",
    )
    return load_csv(csv_path, nrows=nrows)


def load_neighbourhoods(
    data_dir: Optional[Path] = None,
    nrows: Optional[int] = None,
) -> pd.DataFrame:
    """Load the processed neighbourhoods CSV from data/processed/."""
    processed_dir = get_processed_data_dir(data_dir)
    csv_path = _resolve_csv_path(
        processed_dir,
        candidates=["neighbourhoods.csv", "neighbourhoods .csv", "neighbourhood.csv"],
        label="neighbourhoods",
    )
    return load_csv(csv_path, nrows=nrows)


def load_processed_datasets(
    data_dir: Optional[Path] = None,
    nrows_listings: Optional[int] = None,
    nrows_reviews: Optional[int] = None,
    nrows_neighbourhoods: Optional[int] = None,
) -> Dict[str, pd.DataFrame]:
    """Load listings, reviews, and neighbourhoods from data/processed/."""
    return {
        "listings": load_listings(data_dir=data_dir, nrows=nrows_listings),
        "reviews": load_reviews(data_dir=data_dir, nrows=nrows_reviews),
        "neighbourhoods": load_neighbourhoods(data_dir=data_dir, nrows=nrows_neighbourhoods),
    }