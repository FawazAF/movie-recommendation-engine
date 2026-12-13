import time
from src.collaborative_filtering import fit_svd_collaborative_model, split_ratings
from src.evaluation import evaluate_cf_ranking, evaluate_hybrid_ranking
from src.preprocessing import load_data, prepare_movies
from src.recommender import build_similarity_matrix


def main():
    t0 = time.time()
    movies, ratings, tags, _ = load_data()
    prepared_movies = prepare_movies(movies, tags)
    similarity_matrix = build_similarity_matrix(prepared_movies)

    train_df, test_df = split_ratings(ratings, test_size=0.2, random_state=42)
    cf_model = fit_svd_collaborative_model(train_df, n_components=20, random_state=42)

    cf_metrics = evaluate_cf_ranking(
        test_df=test_df,
        train_df=train_df,
        cf_model=cf_model,
        k=10,
        relevance_threshold=4.0,
    )
    print(f"Collaborative (SVD k=20): {cf_metrics} ({time.time() - t0:.1f}s)")

    for alpha in [0.5, 0.7, 0.9]:
        t_a = time.time()
        hyb_metrics = evaluate_hybrid_ranking(
            test_df=test_df,
            train_df=train_df,
            movies=prepared_movies,
            similarity_matrix=similarity_matrix,
            cf_model=cf_model,
            alpha=alpha,
            k=10,
            relevance_threshold=4.0,
        )
        print(f"Hybrid (alpha={alpha})      : {hyb_metrics} ({time.time() - t_a:.1f}s)")


if __name__ == "__main__":
    main()