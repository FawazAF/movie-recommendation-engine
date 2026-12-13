import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.preprocessing import normalize_title


def build_similarity_matrix(movies: pd.DataFrame):
    """Build TF-IDF vectors and calculate cosine similarity."""
    tfidf = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2),
        sublinear_tf=True,
    )

    tfidf_matrix = tfidf.fit_transform(movies["features"].fillna(""))
    similarity_matrix = cosine_similarity(tfidf_matrix)
    return similarity_matrix


def recommend_movies(
    title: str,
    movies: pd.DataFrame,
    similarity_matrix,
    top_n: int = 5,
) -> pd.DataFrame:
    """Recommend movies based on content similarity."""
    movies = movies.reset_index(drop=True)
    search_title = normalize_title(title)

    matches = movies[movies["normalized_title"] == search_title]
    if matches.empty:
        return pd.DataFrame(columns=["title", "genres", "similarity", "has_tags"])

    movie_idx = int(matches.index[0])

    similarity_scores = [
        (idx, float(score))
        for idx, score in enumerate(similarity_matrix[movie_idx])
        if idx != movie_idx
    ]

    similarity_scores.sort(key=lambda item: item[1], reverse=True)

    recommendations = []
    for idx, score in similarity_scores[:top_n]:
        row = movies.iloc[idx]
        recommendations.append(
            {
                "title": row["title"],
                "genres": row["genres"],
                "similarity": round(score, 3),
                "has_tags": bool(row["has_tags"]) if "has_tags" in row else None,
            }
        )

    return pd.DataFrame(recommendations)