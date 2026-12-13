import re
import pandas as pd


def normalize_title(title: str) -> str:
    """Normalize movie titles for flexible searching."""
    if not isinstance(title, str):
        title = "" if pd.isna(title) else str(title)

    cleaned = title.lower().strip()

    # Remove release year in parentheses, e.g. "(1999)"
    cleaned = re.sub(r"\s*\(\d{4}\)\s*$", "", cleaned).strip()

    # Move trailing article ("the", "a", "an") to the front, e.g. "matrix, the" -> "the matrix"
    match = re.match(r"^(.*),\s*(the|a|an)$", cleaned)
    if match:
        cleaned = f"{match.group(2)} {match.group(1)}".strip()

    # Collapse multiple spaces
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned


def load_data(data_dir: str = "data"):
    """Load all MovieLens datasets."""
    movies = pd.read_csv(f"{data_dir}/movies.csv")
    ratings = pd.read_csv(f"{data_dir}/ratings.csv")
    tags = pd.read_csv(f"{data_dir}/tags.csv")
    links = pd.read_csv(f"{data_dir}/links.csv")
    return movies, ratings, tags, links


def prepare_movies(movies: pd.DataFrame, tags: pd.DataFrame) -> pd.DataFrame:
    """Prepare movie features using genres and tags with clean indexing."""
    prepared = movies.copy()

    # Aggregate tags for each movie
    movie_tags = (
        tags.dropna(subset=["tag"])
        .groupby("movieId")["tag"]
        .apply(lambda x: " ".join(x.astype(str).str.strip()))
        .reset_index()
        .rename(columns={"tag": "aggregated_tags"})
    )

    # Merge tags with movie metadata
    prepared = prepared.merge(movie_tags, on="movieId", how="left")
    prepared["aggregated_tags"] = prepared["aggregated_tags"].fillna("")
    prepared["has_tags"] = prepared["aggregated_tags"].str.len() > 0

    # Normalize titles once for consistent lookup
    prepared["normalized_title"] = prepared["title"].apply(normalize_title)

    # Clean genres and combine with aggregated tags (slight weight on tags)
    clean_genres = (
        prepared["genres"]
        .fillna("")
        .replace("(no genres listed)", "", regex=False)
        .str.replace("|", " ", regex=False)
        .str.strip()
    )

    prepared["features"] = (
        clean_genres + " " + prepared["aggregated_tags"] + " " + prepared["aggregated_tags"]
    ).str.strip()

    return prepared.reset_index(drop=True)