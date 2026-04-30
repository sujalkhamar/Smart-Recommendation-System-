# Movie Recommendation System

A complete, modular MovieLens 100K recommendation project with content-based filtering, collaborative filtering with SVD, and a weighted hybrid recommender.

## Project Overview

This project loads the local MovieLens 100K dataset, cleans and filters the data, trains recommendation models, evaluates collaborative filtering quality, and exposes recommendations through a Streamlit app.

Implemented recommenders:

- Content-based filtering using TF-IDF over movie genres and cosine similarity
- Collaborative filtering using matrix factorization with Surprise SVD
- Hybrid recommendations combining content similarity and predicted SVD ratings

## Architecture

```text
recommender-system/
├── data/
├── notebooks/
├── src/
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── content_based.py
│   ├── collaborative.py
│   ├── hybrid.py
│   └── evaluation.py
├── app/
│   └── streamlit_app.py
├── requirements.txt
└── README.md
```

## Dataset Setup

Download MovieLens 100K from GroupLens:

https://grouplens.org/datasets/movielens/100k/

Extract the archive and place either these files:

```text
data/u.data
data/u.item
```

or the extracted folder:

```text
data/ml-100k/u.data
data/ml-100k/u.item
```

## How To Run

Create and activate a virtual environment:

```bash
python -m venv .venv
.venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the Streamlit app:

```bash
streamlit run app/streamlit_app.py
```

Python 3.10-3.12 is recommended because `scikit-surprise` may lag behind the newest Python releases.

## Features

- Loads ratings and movie metadata from local `data/`
- Cleans titles, genres, ratings, and duplicate user/movie ratings
- Filters movies with low rating counts
- Provides lightweight EDA summary metrics
- Recommends similar movies from genre TF-IDF similarity
- Trains Surprise SVD on the full user-item rating set
- Predicts ratings for unseen movies per user
- Combines content and collaborative scores in a weighted hybrid model
- Reports collaborative filtering RMSE
- Includes reusable Precision@K and Recall@K evaluation helpers

## Screenshots

Add screenshots here after launching the app locally.

```text
docs/screenshots/app-home.png
docs/screenshots/recommendations.png
```

## Notes

The app caches loaded data and trained models to keep interactions fast. If you move or change dataset files, restart Streamlit or clear the app cache.
