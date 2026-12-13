import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import train_test_split


def split_ratings(ratings: pd.DataFrame, test_size: float = 0.2, random_state: int = 42):
    train_df, test_df = train_test_split(
        ratings,
        test_size=test_size,
        random_state=random_state,
    )
    return train_df.reset_index(drop=True), test_df.reset_index(drop=True)


def fit_svd_collaborative_model(train_df: pd.DataFrame, n_components: int = 20, random_state: int = 42):
    user_item_matrix = train_df.pivot(index="userId", columns="movieId", values="rating")

    user_means = user_item_matrix.mean(axis=1)
    global_mean = train_df["rating"].mean()

    centered_matrix = user_item_matrix.sub(user_means, axis=0).fillna(0.0)

    max_components = min(centered_matrix.shape) - 1
    k = max(1, min(n_components, max_components))

    svd = TruncatedSVD(n_components=k, random_state=random_state)
    latent_user_factors = svd.fit_transform(centered_matrix)
    latent_item_factors = svd.components_

    reconstructed_centered = np.dot(latent_user_factors, latent_item_factors)
    predicted_matrix = pd.DataFrame(
        reconstructed_centered,
        index=user_item_matrix.index,
        columns=user_item_matrix.columns,
    ).add(user_means, axis=0)

    predicted_matrix = predicted_matrix.clip(lower=0.5, upper=5.0)

    return {
        "predicted_matrix": predicted_matrix,
        "user_item_train": user_item_matrix,
        "user_means": user_means,
        "global_mean": float(global_mean),
        "svd": svd,
    }


def predict_rating(user_id: int, movie_id: int, model: dict) -> float:
    pred_matrix = model["predicted_matrix"]
    user_means = model["user_means"]
    global_mean = model["global_mean"]

    if user_id in pred_matrix.index and movie_id in pred_matrix.columns:
        val = pred_matrix.loc[user_id, movie_id]
        if pd.notna(val):
            return float(val)

    if user_id in user_means.index and pd.notna(user_means.loc[user_id]):
        return float(user_means.loc[user_id])

    return float(global_mean)


def evaluate_collaborative_model(test_df: pd.DataFrame, model: dict) -> dict:
    y_true = test_df["rating"].astype(float).to_numpy()
    y_pred = np.array(
        [
            predict_rating(int(row.userId), int(row.movieId), model)
            for row in test_df.itertuples(index=False)
        ],
        dtype=float,
    )

    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    return {"rmse": round(rmse, 4), "mae": round(mae, 4)}


def recommend_for_user(
    user_id: int,
    movies: pd.DataFrame,
    model: dict,
    top_n: int = 10,
) -> pd.DataFrame:
    pred_matrix = model["predicted_matrix"]
    train_matrix = model["user_item_train"]

    if user_id not in pred_matrix.index:
        return pd.DataFrame(columns=["movieId", "title", "genres", "predicted_rating"])

    user_preds = pred_matrix.loc[user_id].copy()
    seen_movies = train_matrix.loc[user_id].dropna().index
    unseen_preds = user_preds.drop(index=seen_movies, errors="ignore").dropna()

    top_movie_ids = unseen_preds.sort_values(ascending=False).head(top_n)

    recs = movies[movies["movieId"].isin(top_movie_ids.index)].copy()
    recs["predicted_rating"] = recs["movieId"].map(top_movie_ids).round(3)
    recs = recs.sort_values("predicted_rating", ascending=False)

    return recs[["movieId", "title", "genres", "predicted_rating"]].reset_index(drop=True)