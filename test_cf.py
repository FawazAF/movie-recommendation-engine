from src.collaborative_filtering import (
    evaluate_collaborative_model,
    fit_svd_collaborative_model,
    recommend_for_user,
    split_ratings,
)
from src.preprocessing import load_data


def main():
    movies, ratings, tags, links = load_data()

    train_df, test_df = split_ratings(ratings, test_size=0.2, random_state=42)

    model = fit_svd_collaborative_model(train_df, n_components=20, random_state=42)

    metrics = evaluate_collaborative_model(test_df, model)
    print("Evaluation Metrics:", metrics)

    user_id = 1
    recs = recommend_for_user(user_id=user_id, movies=movies, model=model, top_n=10)
    print(f"\nTop recommendations for user {user_id}:")
    print(recs.to_string(index=False))


if __name__ == "__main__":
    main()