from __future__ import annotations

import pandas as pd
from surprise import Dataset, Reader, SVD, accuracy
from surprise.model_selection import train_test_split


class CollaborativeRecommender:
    """Matrix factorization recommender backed by Surprise SVD."""

    def __init__(self, random_state: int = 42) -> None:
        self.random_state = random_state
        self.model = SVD(random_state=random_state)
        self.trainset = None
        self.global_mean = 3.0

    def fit(self, ratings: pd.DataFrame) -> "CollaborativeRecommender":
        reader = Reader(rating_scale=(1, 5))
        data = Dataset.load_from_df(ratings[["user_id", "movie_id", "rating"]], reader)
        self.trainset = data.build_full_trainset()
        self.model.fit(self.trainset)
        self.global_mean = float(ratings["rating"].mean())
        return self

    def predict_rating(self, user_id: int, movie_id: int) -> float:
        return float(self.model.predict(user_id, movie_id).est)

    def recommend(
        self,
        user_id: int,
        ratings: pd.DataFrame,
        movies: pd.DataFrame,
        top_n: int = 5,
    ) -> pd.DataFrame:
        rated_movie_ids = set(ratings.loc[ratings["user_id"] == user_id, "movie_id"])
        candidates = movies[~movies["movie_id"].isin(rated_movie_ids)].copy()
        candidates["score"] = candidates["movie_id"].apply(lambda mid: self.predict_rating(user_id, mid))
        return (
            candidates.sort_values("score", ascending=False)
            [["movie_id", "title", "genres", "score"]]
            .head(top_n)
            .reset_index(drop=True)
        )


def evaluate_svd_rmse(
    ratings: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
) -> float:
    reader = Reader(rating_scale=(1, 5))
    data = Dataset.load_from_df(ratings[["user_id", "movie_id", "rating"]], reader)
    trainset, testset = train_test_split(data, test_size=test_size, random_state=random_state)
    model = SVD(random_state=random_state)
    model.fit(trainset)
    predictions = model.test(testset)
    return float(accuracy.rmse(predictions, verbose=False))
