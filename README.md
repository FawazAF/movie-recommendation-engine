# Movie Recommendation Engine

## Streamlit App
[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://movie-recommendation-engine-efetrnct3ba47q8hbbqt3c.streamlit.app/)

**Live App:** [https://movie-recommendation-engine-efetrnct3ba47q8hbbqt3c.streamlit.app/](https://movie-recommendation-engine-efetrnct3ba47q8hbbqt3c.streamlit.app/)
## About

An end-to-end movie recommendation system built with Python using the MovieLens Latest Small dataset, exploring Content-Based Filtering, Collaborative Filtering (`TruncatedSVD`), Hybrid weighting, offline ranking/rating evaluation, and an interactive Streamlit interface.

## Project Structure

- `src/preprocessing.py`: Loads MovieLens CSV files, normalizes movie titles, aggregates tags, and builds movie feature representations.
- `src/recommender.py`: Builds TF-IDF vectors (`ngram_range=(1, 2)`, `sublinear_tf=True`) and computes cosine similarity for content-based recommendations.
- `src/collaborative_filtering.py`: Splits ratings into train/test sets, fits a mean-centered `TruncatedSVD` model, predicts ratings, and generates personalized recommendations.
- `src/hybrid_recommender.py`: Combines normalized collaborative filtering predictions with weighted content similarity scores.
- `src/evaluation.py`: Evaluates rating prediction (`RMSE`, `MAE`) and top-N ranking (`Precision@K`, `Recall@K`, `NDCG@K`).
- `run_experiments.py`: Runs model experiments and exports comparison results to `data/processed/model_comparison.csv`.
- `app.py`: Interactive Streamlit web application for content-based search, personalized recommendations, and evaluation results.

## Setup and Usage

1. Create and activate a virtual environment, then install dependencies:

```powershell
pip install -r requirements.txt
