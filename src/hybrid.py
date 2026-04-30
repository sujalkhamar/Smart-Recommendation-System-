from __future__ import annotations

import pandas as pd

from src.collaborative import CollaborativeRecommender
from src.content_based import ContentBasedRecommender


class HybridRecommender:
    """Weighted hybrid recommender combining content similarity and SVD rating estimates."""

    def __init__(
        self,
        content_model: ContentBasedRecommender,
        collaborative_model: CollaborativeRecommender,
        content_weight: float = 0.4,
        collaborative_weight: float = 0.6,
    ) -> None:
        total = content_weight + collaborative_weight
        self.content_model = content_model
        self.collaborative_model = collaborative_model
        self.content_weight = content_weight / total
        self.collaborative_weight = collaborative_weight / total

    def recommend(
        self,
        user_id: int,
        movie_title: str,
        ratings: pd.DataFrame,
        movies: pd.DataFrame,
        top_n: int = 5,
    ) -> pd.DataFrame:
        content_scores = self.content_model.score_all(movie_title)
        rated_movie_ids = set(ratings.loc[ratings["user_id"] == user_id, "movie_id"])
        candidates = content_scores[~content_scores["movie_id"].isin(rated_movie_ids)].copy()

        candidates["collaborative_score"] = candidates["movie_id"].apply(
            lambda mid: self.collaborative_model.predict_rating(user_id, mid)
        )
        candidates["normalized_collaborative_score"] = candidates["collaborative_score"] / 5.0
        candidates["score"] = (
            self.content_weight * candidates["content_score"]
            + self.collaborative_weight * candidates["normalized_collaborative_score"]
        )

        movie_columns = ["movie_id", "title", "genres"]
        return (
            candidates.merge(movies[movie_columns], on=["movie_id", "title", "genres"], how="left")
            .sort_values("score", ascending=False)
            [["movie_id", "title", "genres", "content_score", "collaborative_score", "score"]]
            .head(top_n)
            .reset_index(drop=True)
        )
