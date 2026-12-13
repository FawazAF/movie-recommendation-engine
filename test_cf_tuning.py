from src.collaborative_filtering import (
    evaluate_collaborative_model,
    fit_svd_collaborative_model,
    split_ratings,
)
from src.preprocessing import load_data


def main():
    movies, ratings, tags, links = load_data()
    train_df, test_df = split_ratings(ratings, test_size=0.2, random_state=42)

    for k in [10, 20, 50]:
        model = fit_svd_collaborative_model(train_df, n_components=k, random_state=42)
        metrics = evaluate_collaborative_model(test_df, model)
        print(f"k={k:2d} -> RMSE: {metrics['rmse']}, MAE: {metrics['mae']}")


if __name__ == "__main__":
    main()