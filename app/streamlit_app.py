from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.collaborative import CollaborativeRecommender, evaluate_svd_rmse
from src.content_based import ContentBasedRecommender
from src.data_loader import DatasetNotFoundError, load_movielens_100k
from src.hybrid import HybridRecommender
from src.preprocessing import build_eda_summary, filter_low_rating_movies


@st.cache_data(show_spinner=False)
def load_data(min_ratings: int) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, float | int]]:
    ratings, movies = load_movielens_100k(ROOT / "data")
    ratings, movies = filter_low_rating_movies(ratings, movies, min_ratings=min_ratings)
    summary = build_eda_summary(ratings, movies)
    return ratings, movies, summary


@st.cache_resource(show_spinner=False)
def train_models(
    ratings: pd.DataFrame,
    movies: pd.DataFrame,
) -> tuple[ContentBasedRecommender, CollaborativeRecommender, HybridRecommender]:
    content_model = ContentBasedRecommender().fit(movies)
    collaborative_model = CollaborativeRecommender().fit(ratings)
    hybrid_model = HybridRecommender(content_model, collaborative_model)
    return content_model, collaborative_model, hybrid_model


def show_recommendations(df: pd.DataFrame) -> None:
    display = df.copy()
    score_columns = [column for column in display.columns if "score" in column]
    for column in score_columns:
        display[column] = display[column].astype(float).round(4)
    st.dataframe(display, hide_index=True, use_container_width=True)


def main() -> None:
    st.set_page_config(page_title="Movie Recommendation System", layout="wide")
    st.title("Movie Recommendation System")
    st.caption("MovieLens 100K recommendations with content-based, collaborative, and hybrid models.")

    with st.sidebar:
        st.header("Controls")
        min_ratings = st.slider("Minimum ratings per movie", min_value=1, max_value=50, value=5)
        top_n = st.slider("Recommendations", min_value=3, max_value=20, value=5)

    try:
        ratings, movies, summary = load_data(min_ratings)
    except DatasetNotFoundError as exc:
        st.error(str(exc))
        st.stop()

    with st.spinner("Training recommendation models..."):
        content_model, collaborative_model, hybrid_model = train_models(ratings, movies)

    metric_cols = st.columns(4)
    metric_cols[0].metric("Ratings", f"{summary['num_ratings']:,}")
    metric_cols[1].metric("Users", f"{summary['num_users']:,}")
    metric_cols[2].metric("Movies", f"{summary['num_movies']:,}")
    metric_cols[3].metric("Avg rating", f"{summary['rating_mean']:.2f}")

    control_cols = st.columns([2, 1, 1])
    movie_title = control_cols[0].selectbox("Movie", movies["title"].sort_values().tolist())
    user_id = control_cols[1].selectbox("User ID", sorted(ratings["user_id"].unique()))
    mode = control_cols[2].selectbox(
        "Model",
        ["Content-based", "Collaborative", "Hybrid"],
    )

    if mode == "Content-based":
        recommendations = content_model.recommend(movie_title, top_n=top_n)
    elif mode == "Collaborative":
        recommendations = collaborative_model.recommend(user_id, ratings, movies, top_n=top_n)
    else:
        recommendations = hybrid_model.recommend(user_id, movie_title, ratings, movies, top_n=top_n)

    st.subheader(f"{mode} recommendations")
    show_recommendations(recommendations)

    with st.expander("Evaluation"):
        if st.button("Calculate SVD RMSE"):
            with st.spinner("Running train/test evaluation..."):
                rmse = evaluate_svd_rmse(ratings)
            st.metric("Collaborative filtering RMSE", f"{rmse:.4f}")


if __name__ == "__main__":
    main()
