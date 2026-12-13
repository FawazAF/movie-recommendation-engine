import os
import pandas as pd

from src.collaborative_filtering import fit_svd_collaborative_model, split_ratings
from src.evaluation import (
    evaluate_cf_ranking,
    evaluate_hybrid_ranking,
    evaluate_rating_predictions,
)
from src.preprocessing import load_data, prepare_movies
from src.recommender import build_similarity_matrix


def main():
    movies, ratings, tags, _ = load_data()
    prepared_movies = prepare_movies(movies, tags)
    similarity_matrix = build_similarity_matrix(prepared_movies)

    train_df, test_df = split_ratings(ratings, test_size=0.2, random_state=42)

    results = []

    for k_factors in [10, 20]:
        cf_model = fit_svd_collaborative_model(train_df, n_components=k_factors, random_state=42)
        rating_m = evaluate_rating_predictions(test_df, cf_model)
        cf_rank_m = evaluate_cf_ranking(
            test_df=test_df,
            train_df=train_df,
            cf_model=cf_model,
            k=10,
            relevance_threshold=4.0,
        )
        results.append(
            {
                "model": f"SVD_k{k_factors}",
                "alpha": None,
                "rmse": rating_m["rmse"],
                "mae": rating_m["mae"],
                "precision@10": cf_rank_m["precision@10"],
                "recall@10": cf_rank_m["recall@10"],
                "ndcg@10": cf_rank_m["ndcg@10"],
                "evaluated_users": cf_rank_m["evaluated_users"],
            }
        )

    cf_model_20 = fit_svd_collaborative_model(train_df, n_components=20, random_state=42)
    rating_m_20 = evaluate_rating_predictions(test_df, cf_model_20)

    for alpha in [0.5, 0.7, 0.9]:
        hyb_rank_m = evaluate_hybrid_ranking(
            test_df=test_df,
            train_df=train_df,
            movies=prepared_movies,
            similarity_matrix=similarity_matrix,
            cf_model=cf_model_20,
            alpha=alpha,
            k=10,
            relevance_threshold=4.0,
        )
        results.append(
            {
                "model": "Hybrid_SVD20_CB",
                "alpha": alpha,
                "rmse": rating_m_20["rmse"],
                "mae": rating_m_20["mae"],
                "precision@10": hyb_rank_m["precision@10"],
                "recall@10": hyb_rank_m["recall@10"],
                "ndcg@10": hyb_rank_m["ndcg@10"],
                "evaluated_users": hyb_rank_m["evaluated_users"],
            }
        )

    os.makedirs("data/processed", exist_ok=True)
    out_path = os.path.join("data", "processed", "model_comparison.csv")
    df_results = pd.DataFrame(results)
    df_results.to_csv(out_path, index=False)
    print(f"Saved comparison results to {out_path}")
    print(df_results.to_string(index=False))


if __name__ == "__main__":
    main()