import os
import pandas as pd
import streamlit as st

from src.collaborative_filtering import fit_svd_collaborative_model, recommend_for_user, split_ratings
from src.hybrid_recommender import recommend_hybrid_for_user
from src.preprocessing import load_data, prepare_movies
from src.recommender import build_similarity_matrix, recommend_movies


st.set_page_config(page_title="Movie Recommendation Engine", layout="wide")


@st.cache_data
def load_prepared_data():
    movies, ratings, tags, links = load_data()
    prepared_movies = prepare_movies(movies, tags)
    similarity_matrix = build_similarity_matrix(prepared_movies)
    train_df, test_df = split_ratings(ratings, test_size=0.2, random_state=42)
    return prepared_movies, ratings, train_df, test_df, similarity_matrix


@st.cache_resource
def get_cf_model(train_df: pd.DataFrame, n_components: int = 20):
    return fit_svd_collaborative_model(train_df, n_components=n_components, random_state=42)


def main():
    st.title("Movie Recommendation Engine")
    st.caption("Content-Based Filtering, Collaborative Filtering (SVD), and Hybrid Comparison")

    prepared_movies, ratings, train_df, test_df, similarity_matrix = load_prepared_data()
    cf_model = get_cf_model(train_df, n_components=20)

    tab1, tab2, tab3 = st.tabs(
        ["Similar Movies (Content-Based)", "Personalized (CF vs. Hybrid)", "Model Comparison"]
    )

    with tab1:
        st.subheader("Content-Based Movie Recommendations")
        sample_titles = prepared_movies["title"].tolist()
        selected_title = st.selectbox("Choose a movie", options=sample_titles, index=0)
        top_n_cb = st.slider(
            "Number of recommendations", min_value=3, max_value=15, value=5, key="cb_top_n"
        )

        if st.button("Get Similar Movies", key="btn_cb"):
            recs_cb = recommend_movies(
                title=selected_title,
                movies=prepared_movies,
                similarity_matrix=similarity_matrix,
                top_n=top_n_cb,
            )
            if recs_cb.empty:
                st.warning("No similar movies found.")
            else:
                st.dataframe(recs_cb, width="stretch", hide_index=True)

    with tab2:
        st.subheader("Personalized Recommendations")
        user_ids = sorted(train_df["userId"].unique().tolist())
        selected_user = st.selectbox("Select User ID", options=user_ids, index=0)
        alpha = st.slider(
            "Hybrid weight (alpha for SVD)", min_value=0.0, max_value=1.0, value=0.9, step=0.1
        )
        top_n_pers = st.slider(
            "Number of recommendations", min_value=3, max_value=15, value=10, key="pers_top_n"
        )

        if st.button("Generate Recommendations", key="btn_pers"):
            col_cf, col_hyb = st.columns(2)

            with col_cf:
                st.markdown("**Collaborative Filtering (SVD k=20)**")
                recs_cf = recommend_for_user(
                    user_id=int(selected_user),
                    movies=prepared_movies,
                    model=cf_model,
                    top_n=top_n_pers,
                )
                st.dataframe(recs_cf, width="stretch", hide_index=True)

            with col_hyb:
                st.markdown(f"**Hybrid Model (alpha={alpha:.1f})**")
                recs_hyb = recommend_hybrid_for_user(
                    user_id=int(selected_user),
                    movies=prepared_movies,
                    similarity_matrix=similarity_matrix,
                    cf_model=cf_model,
                    train_df=train_df,
                    alpha=float(alpha),
                    top_n=top_n_pers,
                )
                st.dataframe(recs_hyb, width="stretch", hide_index=True)

    with tab3:
        st.subheader("Offline Evaluation Summary")
        comparison_path = os.path.join("data", "processed", "model_comparison.csv")
        if os.path.exists(comparison_path):
            df_comp = pd.read_csv(comparison_path)
            st.dataframe(df_comp, width="stretch", hide_index=True)
        else:
            st.info("Run run_experiments.py first to generate data/processed/model_comparison.csv.")


if __name__ == "__main__":
    main()