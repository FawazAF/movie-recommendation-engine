import numpy as np
import pandas as pd


def compute_content_user_scores(
    user_id: int,
    movies: pd.DataFrame,
    train_df: pd.DataFrame,
    similarity_matrix: np.ndarray,
    movie_id_to_idx: dict = None,
    rating_threshold: float = 4.0,
) -> np.ndarray:
    user_ratings = train_df[
        (train_df["userId"] == user_id) & (train_df["rating"] >= rating_threshold)
    ]

    if user_ratings.empty:
        user_ratings = train_df[train_df["userId"] == user_id]

    if user_ratings.empty:
        return np.zeros(len(movies), dtype=float)

    if movie_id_to_idx is None:
        movie_id_to_idx = {
            int(mid): int(idx) for idx, mid in enumerate(movies["movieId"])
        }

    indices = []
    weights = []
    for mid, rating in zip(user_ratings["movieId"], user_ratings["rating"]):
        idx = movie_id_to_idx.get(int(mid))
        if idx is not None:
            indices.append(idx)
            weights.append(float(rating))

    if not indices:
        return np.zeros(len(movies), dtype=float)

    weights_arr = np.array(weights, dtype=float)
    weighted_sim = np.dot(weights_arr, similarity_matrix[indices]) / weights_arr.sum()
    return weighted_sim


def recommend_hybrid_for_user(
    user_id: int,
    movies: pd.DataFrame,
    similarity_matrix: np.ndarray,
    cf_model: dict,
    train_df: pd.DataFrame,
    alpha: float = 0.7,
    top_n: int = 10,
    movie_id_to_idx: dict = None,
) -> pd.DataFrame:
    pred_matrix = cf_model["predicted_matrix"]
    train_matrix = cf_model["user_item_train"]

    if user_id not in pred_matrix.index:
        return pd.DataFrame(
            columns=["movieId", "title", "genres", "hybrid_score", "cf_rating", "content_score"]
        )

    if movie_id_to_idx is None:
        movie_id_to_idx = {
            int(mid): int(idx) for idx, mid in enumerate(movies["movieId"])
        }

    movie_ids = movies["movieId"].to_numpy()
    cf_vals = (
        pred_matrix.loc[user_id]
        .reindex(movie_ids)
        .fillna(cf_model["global_mean"])
        .to_numpy(dtype=float)
    )

    cf_norm = np.clip((cf_vals - 0.5) / 4.5, 0.0, 1.0)
    cb_vals = compute_content_user_scores(
        user_id=user_id,
        movies=movies,
        train_df=train_df,
        similarity_matrix=similarity_matrix,
        movie_id_to_idx=movie_id_to_idx,
    )
    cb_norm = np.clip(cb_vals, 0.0, 1.0)

    hybrid_scores = alpha * cf_norm + (1.0 - alpha) * cb_norm

    seen_movies = set(train_matrix.loc[user_id].dropna().index.astype(int))
    unseen_mask = ~np.isin(movie_ids, list(seen_movies))

    unseen_indices = np.where(unseen_mask)[0]
    if len(unseen_indices) == 0:
        return pd.DataFrame(
            columns=["movieId", "title", "genres", "hybrid_score", "cf_rating", "content_score"]
        )

    top_local = unseen_indices[np.argsort(hybrid_scores[unseen_indices])[::-1][:top_n]]

    result = pd.DataFrame(
        {
            "movieId": movie_ids[top_local],
            "title": movies["title"].iloc[top_local].to_numpy(),
            "genres": movies["genres"].iloc[top_local].to_numpy(),
            "hybrid_score": np.round(hybrid_scores[top_local], 4),
            "cf_rating": np.round(cf_vals[top_local], 3),
            "content_score": np.round(cb_norm[top_local], 3),
        }
    )

    return result.reset_index(drop=True)