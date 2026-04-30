from __future__ import annotations

from pathlib import Path

import pandas as pd


RATING_COLUMNS = ["user_id", "movie_id", "rating", "timestamp"]
MOVIE_COLUMNS = [
    "movie_id",
    "title",
    "release_date",
    "video_release_date",
    "imdb_url",
    "unknown",
    "Action",
    "Adventure",
    "Animation",
    "Children",
    "Comedy",
    "Crime",
    "Documentary",
    "Drama",
    "Fantasy",
    "Film-Noir",
    "Horror",
    "Musical",
    "Mystery",
    "Romance",
    "Sci-Fi",
    "Thriller",
    "War",
    "Western",
]

GENRE_COLUMNS = MOVIE_COLUMNS[5:]


class DatasetNotFoundError(FileNotFoundError):
    """Raised when MovieLens 100K files are not available locally."""


def _resolve_file(data_dir: str | Path, candidates: list[str]) -> Path:
    root = Path(data_dir)
    for name in candidates:
        path = root / name
        if path.exists():
            return path
    expected = ", ".join(candidates)
    raise DatasetNotFoundError(
        f"MovieLens 100K file not found in {root.resolve()}. Expected one of: {expected}. "
        "Download ml-100k.zip from https://grouplens.org/datasets/movielens/100k/, "
        "extract it, and copy u.data and u.item into the data folder."
    )


def load_ratings(data_dir: str | Path = "data") -> pd.DataFrame:
    """Load MovieLens 100K ratings from local disk."""
    path = _resolve_file(data_dir, ["u.data", "ml-100k/u.data"])
    ratings = pd.read_csv(path, sep="\t", names=RATING_COLUMNS, encoding="latin-1")
    ratings["timestamp"] = pd.to_datetime(ratings["timestamp"], unit="s")
    return ratings


def load_movies(data_dir: str | Path = "data") -> pd.DataFrame:
    """Load MovieLens 100K movie metadata and derive a clean genre string."""
    path = _resolve_file(data_dir, ["u.item", "ml-100k/u.item"])
    movies = pd.read_csv(
        path,
        sep="|",
        names=MOVIE_COLUMNS,
        encoding="latin-1",
        usecols=range(len(MOVIE_COLUMNS)),
    )
    movies["release_date"] = pd.to_datetime(movies["release_date"], errors="coerce")
    movies["genres"] = movies[GENRE_COLUMNS].apply(
        lambda row: " ".join([genre for genre, value in row.items() if int(value) == 1]) or "unknown",
        axis=1,
    )
    return movies


def load_movielens_100k(data_dir: str | Path = "data") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return ratings and movies dataframes."""
    return load_ratings(data_dir), load_movies(data_dir)
