"""Unit tests for src/visualization.py."""

import matplotlib.pyplot as plt
import pandas as pd

from src.visualization import (
    generate_all_figures,
    plot_price_distribution,
    plot_reviews_over_time,
    plot_reviews_seasonality,
    plot_room_type_comparison,
    plot_top_neighbourhoods,
)


def _sample_tables() -> dict[str, pd.DataFrame]:
    """Create sample transformed/analyzed tables for visualization tests."""
    listings = pd.DataFrame(
        {
            "id": [1, 2, 3, 4],
            "neighbourhood": ["Quartier A", "Quartier A", "Quartier B", "Quartier C"],
            "room_type": ["Entire home/apt", "Entire home/apt", "Private room", "Entire home/apt"],
            "price": [120.0, 240.0, 90.0, 310.0],
        }
    )
    by_neighbourhood = pd.DataFrame(
        {
            "neighbourhood": ["Quartier A", "Quartier B", "Quartier C"],
            "n_listings": [50, 30, 20],
            "median_price": [220.0, 110.0, 290.0],
        }
    )
    by_room_type = pd.DataFrame(
        {
            "room_type": ["Entire home/apt", "Private room"],
            "n_listings": [80, 20],
            "median_price": [240.0, 95.0],
        }
    )
    reviews_per_year = pd.DataFrame(
        {
            "year": [2022, 2023, 2024],
            "n_reviews": [100, 150, 210],
        }
    )
    reviews_by_month = pd.DataFrame(
        {
            "month": [1, 5, 9],
            "month_name": ["January", "May", "September"],
            "n_reviews": [40, 120, 110],
            "seasonal_index": [0.44, 1.33, 1.22],
        }
    )
    return {
        "listings": listings,
        "by_neighbourhood": by_neighbourhood,
        "by_room_type": by_room_type,
        "reviews_per_year": reviews_per_year,
        "reviews_by_month": reviews_by_month,
    }


def test_individual_plots_return_figure_and_do_not_mutate_inputs(tmp_path):
    tables = _sample_tables()
    snapshots = {k: v.copy(deep=True) for k, v in tables.items()}

    fig1 = plot_price_distribution(tables["listings"], save_path=tmp_path / "price.png")
    fig2 = plot_top_neighbourhoods(
        tables["by_neighbourhood"], metric="n_listings", top_n=2, save_path=tmp_path / "hood.png"
    )
    fig3 = plot_room_type_comparison(
        tables["by_room_type"], metric="median_price", save_path=tmp_path / "room.png"
    )
    fig4 = plot_reviews_over_time(tables["reviews_per_year"], save_path=tmp_path / "year.png")
    fig5 = plot_reviews_seasonality(
        tables["reviews_by_month"], save_path=tmp_path / "month.png"
    )

    for fig in (fig1, fig2, fig3, fig4, fig5):
        assert isinstance(fig, plt.Figure)
        plt.close(fig)

    for key, df in tables.items():
        pd.testing.assert_frame_equal(df, snapshots[key])

    for fname in ("price.png", "hood.png", "room.png", "year.png", "month.png"):
        out_file = tmp_path / fname
        assert out_file.exists()
        assert out_file.stat().st_size > 0


def test_generate_all_figures_writes_expected_files(tmp_path):
    tables = _sample_tables()
    saved = generate_all_figures(tables, figures_dir=tmp_path)

    assert len(saved) >= 4
    for path in saved.values():
        assert path.exists()
        assert path.suffix == ".png"
        assert path.stat().st_size > 0