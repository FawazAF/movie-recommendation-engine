from src.collaborative_filtering import fit_svd_collaborative_model, split_ratings
from src.evaluation import evaluate_cf_ranking, evaluate_rating_predictions
from src.preprocessing import load_data


def main():
    _, ratings, _, _ = load_data()
    train_df, test_df = split_ratings(ratings, test_size=0.2, random_state=42)

    for k_factors in [10, 20]:
        model = fit_svd_collaborative_model(train_df, n_components=k_factors, random_state=42)
        rating_metrics = evaluate_rating_predictions(test_df, model)
        ranking_metrics = evaluate_cf_ranking(
            test_df=test_df,
            train_df=train_df,
            cf_model=model,
            k=10,
            relevance_threshold=4.0,
        )
        print(f"SVD factors={k_factors} -> Rating: {rating_metrics} | Ranking: {ranking_metrics}")


if __name__ == "__main__":
    main()