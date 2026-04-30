from __future__ import annotations

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class ContentBasedRecommender:
    """TF-IDF genre recommender for item-to-item recommendations."""

    def __init__(self) -> None:
        self.movies: pd.DataFrame | None = None
        self.similarity = None
        self.title_to_index: dict[str, int] = {}

    def fit(self, movies: pd.DataFrame) -> "ContentBasedRecommender":
        self.movies = movies.reset_index(drop=True).copy()
        tfidf = TfidfVectorizer(token_pattern=r"(?u)\b[\w-]+\b")
        genre_matrix = tfidf.fit_transform(self.movies["genres"].fillna("unknown"))
        self.similarity = cosine_similarity(genre_matrix)
        self.title_to_index = {
            title: idx for idx, title in enumerate(self.movies["title"].astype(str).tolist())
        }
        return self

    def recommend(self, movie_title: str, top_n: int = 5) -> pd.DataFrame:
        if self.movies is None or self.similarity is None:
            raise RuntimeError("ContentBasedRecommender must be fitted before recommending.")
        if movie_title not in self.title_to_index:
            raise ValueError(f"Unknown movie title: {movie_title}")

        idx = self.title_to_index[movie_title]
        scores = list(enumerate(self.similarity[idx]))
        ranked = sorted(scores, key=lambda item: item[1], reverse=True)
        ranked = [(movie_idx, score) for movie_idx, score in ranked if movie_idx != idx][:top_n]

        result = self.movies.iloc[[movie_idx for movie_idx, _ in ranked]][
            ["movie_id", "title", "genres"]
        ].copy()
        result["score"] = [float(score) for _, score in ranked]
        return result.reset_index(drop=True)

    def score_all(self, movie_title: str) -> pd.DataFrame:
        if self.movies is None or self.similarity is None:
            raise RuntimeError("ContentBasedRecommender must be fitted before scoring.")
        idx = self.title_to_index[movie_title]
        scores = self.movies[["movie_id", "title", "genres"]].copy()
        scores["content_score"] = self.similarity[idx].astype(float)
        return scores[scores["title"] != movie_title].reset_index(drop=True)
