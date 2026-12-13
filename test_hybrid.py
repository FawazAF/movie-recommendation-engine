from src.collaborative_filtering import fit_svd_collaborative_model, split_ratings
from src.hybrid_recommender import recommend_hybrid_for_user
from src.preprocessing import load_data, prepare_movies
from src.recommender import build_similarity_matrix


def main():
    movies, ratings, tags, links = load_data()
    prepared_movies = prepare_movies(movies, tags)
    similarity_matrix = build_similarity_matrix(prepared_movies)

    train_df, _ = split_ratings(ratings, test_size=0.2, random_state=42)
    cf_model = fit_svd_collaborative_model(train_df, n_components=10, random_state=42)

    user_id = 1
    recs = recommend_hybrid_for_user(
        user_id=user_id,
        movies=prepared_movies,
        similarity_matrix=similarity_matrix,
        cf_model=cf_model,
        train_df=train_df,
        alpha=0.7,
        top_n=10,
    )

    print(f"Hybrid recommendations for user {user_id}:")
    print(recs.to_string(index=False))


if __name__ == "__main__":
    main()