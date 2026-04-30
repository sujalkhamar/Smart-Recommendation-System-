from __future__ import annotations

import pandas as pd


def clean_movies(movies: pd.DataFrame) -> pd.DataFrame:
    """Clean movie metadata while preserving MovieLens identifiers."""
    cleaned = movies.copy()
    cleaned["title"] = cleaned["title"].fillna("Unknown title").str.strip()
    cleaned["genres"] = cleaned["genres"].fillna("unknown").str.replace("-", "", regex=False)
    return cleaned.drop_duplicates(subset=["movie_id"]).reset_index(drop=True)


def clean_ratings(ratings: pd.DataFrame) -> pd.DataFrame:
    """Remove malformed ratings and duplicate user/movie events."""
    cleaned = ratings.copy()
    cleaned = cleaned.dropna(subset=["user_id", "movie_id", "rating"])
    cleaned["rating"] = cleaned["rating"].clip(1, 5)
    cleaned = cleaned.drop_duplicates(subset=["user_id", "movie_id"], keep="last")
    return cleaned.reset_index(drop=True)


def merge_datasets(ratings: pd.DataFrame, movies: pd.DataFrame) -> pd.DataFrame:
    """Merge ratings with movie metadata."""
    merged = clean_ratings(ratings).merge(clean_movies(movies), on="movie_id", how="inner")
    return merged.reset_index(drop=True)


def filter_low_rating_movies(
    ratings: pd.DataFrame,
    movies: pd.DataFrame,
    min_ratings: int = 5,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Keep movies with at least min_ratings ratings."""
    counts = ratings.groupby("movie_id").size().rename("rating_count")
    keep_ids = counts[counts >= min_ratings].index
    filtered_ratings = ratings[ratings["movie_id"].isin(keep_ids)].copy()
    filtered_movies = movies[movies["movie_id"].isin(keep_ids)].copy()
    return filtered_ratings.reset_index(drop=True), filtered_movies.reset_index(drop=True)


def build_eda_summary(ratings: pd.DataFrame, movies: pd.DataFrame) -> dict[str, float | int]:
    """Return lightweight EDA metrics for notebooks or app display."""
    return {
        "num_ratings": int(len(ratings)),
        "num_users": int(ratings["user_id"].nunique()),
        "num_movies": int(movies["movie_id"].nunique()),
        "rating_mean": float(ratings["rating"].mean()),
        "rating_min": int(ratings["rating"].min()),
        "rating_max": int(ratings["rating"].max()),
        "sparsity": float(
            1
            - len(ratings)
            / max(ratings["user_id"].nunique() * movies["movie_id"].nunique(), 1)
        ),
    }
