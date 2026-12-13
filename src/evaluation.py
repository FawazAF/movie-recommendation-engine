import numpy as np
import pandas as pd

from src.collaborative_filtering import predict_rating


def precision_recall_ndcg_at_k(recommended_ids, relevant_ids, k: int = 10):
    if k <= 0:
        return 0.0, 0.0, 0.0

    top_k = list(recommended_ids[:k])
    relevant_set = set(relevant_ids)

    if not relevant_set:
        return 0.0, 0.0, 0.0

    hits = sum(1 for mid in top_k if mid in relevant_set)
    precision = hits / float(k)
    recall = hits / float(len(relevant_set))

    dcg = 0.0
    for idx, mid in enumerate(top_k):
        if mid in relevant_set:
            dcg += 1.0 / np.log2(idx + 2.0)

    ideal_hits = min(len(relevant_set), k)
    idcg = sum(1.0 / np.log2(i + 2.0) for i in range(ideal_hits))
    ndcg = (dcg / idcg) if idcg > 0.0 else 0.0

    return float(precision), float(recall), float(ndcg)


def evaluate_cf_ranking(
    test_df: pd.DataFrame,
    train_df: pd.DataFrame,
    cf_model: dict,
    k: int = 10,
    relevance_threshold: float = 4.0,
) -> dict:
    pred_matrix = cf_model["predicted_matrix"]
    train_matrix = cf_model["user_item_train"]

    precisions, recalls, ndcgs = [], [], []

    test_users = test_df["userId"].unique()
    for uid in test_users:
        uid = int(uid)
        if uid not in pred_matrix.index:
            continue

        user_test = test_df[
            (test_df["userId"] == uid) & (test_df["rating"] >= relevance_threshold)
        ]
        relevant_movies = set(user_test["movieId"].astype(int))
        if not relevant_movies:
            continue

        seen_movies = (
            set(train_matrix.loc[uid].dropna().index.astype(int))
            if uid in train_matrix.index
            else set()
        )

        user_preds = pred_matrix.loc[uid].drop(index=list(seen_movies), errors="ignore").dropna()
        top_ids = list(user_preds.sort_values(ascending=False).head(k).index.astype(int))

        p, r, n = precision_recall_ndcg_at_k(top_ids, relevant_movies, k=k)
        precisions.append(p)
        recalls.append(r)
        ndcgs.append(n)

    return {
        f"precision@{k}": round(float(np.mean(precisions)), 4) if precisions else 0.0,
        f"recall@{k}": round(float(np.mean(recalls)), 4) if recalls else 0.0,
        f"ndcg@{k}": round(float(np.mean(ndcgs)), 4) if ndcgs else 0.0,
        "evaluated_users": int(len(precisions)),
    }


def evaluate_hybrid_ranking(
    test_df: pd.DataFrame,
    train_df: pd.DataFrame,
    movies: pd.DataFrame,
    similarity_matrix,
    cf_model: dict,
    alpha: float = 0.7,
    k: int = 10,
    relevance_threshold: float = 4.0,
) -> dict:
    from src.hybrid_recommender import recommend_hybrid_for_user

    relevant_by_user = {}
    relevant_rows = test_df[test_df["rating"] >= relevance_threshold]
    for uid, grp in relevant_rows.groupby("userId"):
        relevant_by_user[int(uid)] = set(grp["movieId"].astype(int))

    movie_id_to_idx = {
        int(mid): int(idx) for idx, mid in enumerate(movies["movieId"])
    }

    precisions, recalls, ndcgs = [], [], []
    for uid, relevant_movies in relevant_by_user.items():
        if not relevant_movies:
            continue

        recs = recommend_hybrid_for_user(
            user_id=uid,
            movies=movies,
            similarity_matrix=similarity_matrix,
            cf_model=cf_model,
            train_df=train_df,
            alpha=alpha,
            top_n=k,
            movie_id_to_idx=movie_id_to_idx,
        )
        if recs.empty:
            continue

        top_ids = list(recs["movieId"].astype(int))
        p, r, n = precision_recall_ndcg_at_k(top_ids, relevant_movies, k=k)
        precisions.append(p)
        recalls.append(r)
        ndcgs.append(n)

    return {
        f"precision@{k}": round(float(np.mean(precisions)), 4) if precisions else 0.0,
        f"recall@{k}": round(float(np.mean(recalls)), 4) if recalls else 0.0,
        f"ndcg@{k}": round(float(np.mean(ndcgs)), 4) if ndcgs else 0.0,
        "evaluated_users": int(len(precisions)),
    }


def evaluate_rating_predictions(test_df: pd.DataFrame, cf_model: dict) -> dict:
    y_true = test_df["rating"].astype(float).to_numpy()
    y_pred = np.array(
        [
            predict_rating(int(row.userId), int(row.movieId), cf_model)
            for row in test_df.itertuples(index=False)
        ],
        dtype=float,
    )
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    mae = float(np.mean(np.abs(y_true - y_pred)))
    return {"rmse": round(rmse, 4), "mae": round(mae, 4)}