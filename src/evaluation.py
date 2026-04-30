from __future__ import annotations

from collections import defaultdict

import pandas as pd
from surprise import Prediction


def precision_recall_at_k(
    predictions: list[Prediction],
    k: int = 10,
    threshold: float = 4.0,
) -> tuple[float, float]:
    """Compute mean Precision@K and Recall@K from Surprise predictions."""
    user_est_true: dict[int, list[tuple[float, float]]] = defaultdict(list)
    for prediction in predictions:
        user_est_true[prediction.uid].append((prediction.est, prediction.r_ui))

    precisions = {}
    recalls = {}
    for user_id, user_ratings in user_est_true.items():
        user_ratings.sort(key=lambda item: item[0], reverse=True)
        recommended = user_ratings[:k]
        relevant_count = sum(true_rating >= threshold for _, true_rating in user_ratings)
        recommended_relevant_count = sum(true_rating >= threshold for _, true_rating in recommended)

        precisions[user_id] = recommended_relevant_count / k
        recalls[user_id] = (
            recommended_relevant_count / relevant_count if relevant_count else 0.0
        )

    return (
        float(sum(precisions.values()) / len(precisions)) if precisions else 0.0,
        float(sum(recalls.values()) / len(recalls)) if recalls else 0.0,
    )


def movie_popularity_baseline(ratings: pd.DataFrame, movies: pd.DataFrame, top_n: int = 10) -> pd.DataFrame:
    """Return a useful baseline table for EDA and sanity checks."""
    stats = (
        ratings.groupby("movie_id")["rating"]
        .agg(["count", "mean"])
        .rename(columns={"count": "rating_count", "mean": "average_rating"})
        .reset_index()
    )
    return (
        stats.merge(movies[["movie_id", "title", "genres"]], on="movie_id", how="left")
        .sort_values(["average_rating", "rating_count"], ascending=False)
        .head(top_n)
        .reset_index(drop=True)
    )
