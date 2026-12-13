
from src.preprocessing import load_data, prepare_movies

from src.recommender import (
    build_similarity_matrix,
    recommend_movies
)


def main():

    print("Loading datasets...")

    movies, ratings, tags, links = load_data()

    print("Preparing movie data...")

    movies = prepare_movies(movies, tags)

    print("Building recommendation model...")

    similarity_matrix = build_similarity_matrix(movies)

    test_movies = [
        "Toy Story",
        "The Matrix",
        "Titanic",
        "Finding Nemo",
        "The Dark Knight"
    ]

    for title in test_movies:

        print("\n" + "=" * 65)
        print(f"Recommendations for: {title}")
        print("=" * 65)

        results = recommend_movies(
            title=title,
            movies=movies,
            similarity_matrix=similarity_matrix,
            top_n=5
        )

        if results.empty:
            print("Movie not found in dataset.")
        else:
            print(results.to_string(index=False))

    print("\nTesting completed!")


if __name__ == "__main__":
    main()
