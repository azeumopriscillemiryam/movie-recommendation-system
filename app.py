
import streamlit as st
import pandas as pd

from pathlib import Path
from recommender import MovieRecommender

st.set_page_config(
    page_title="CineMatch AI",
    page_icon="🎬",
    layout="wide"
)


@st.cache_resource
def load_recommender():
    return MovieRecommender()


recommender = load_recommender()

st.title("🎬 CineMatch AI")

st.subheader(
    "Intelligent Movie Recommendation System"
)

st.caption(
    "IBM AI Internship | Week 3 | "
    "Data Science & Statistical Modeling"
)

# Dataset overview
ratings = pd.read_csv(
    "data/ml-latest-small/ratings.csv"
)

movies = recommender.movies

col1, col2, col3 = st.columns(3)

col1.metric(
    "Users",
    f"{ratings['userId'].nunique():,}"
)

col2.metric(
    "Movies",
    f"{len(movies):,}"
)

col3.metric(
    "Ratings",
    f"{len(ratings):,}"
)

st.sidebar.header("Recommendation Settings")

user_id = st.sidebar.selectbox(
    "Select User",
    recommender.model["user_ids"].tolist()
)

methods = {
    "Popularity-Based": "popularity",
    "User-Based Collaborative Filtering": "user_based",
    "Item-Based Collaborative Filtering": "item_based",
    "Matrix Factorization (SVD)": "svd"
}

selected_method = st.sidebar.selectbox(
    "Select Algorithm",
    list(methods.keys())
)

top_n = st.sidebar.slider(
    "Number of recommendations",
    min_value=5,
    max_value=20,
    value=10
)

tab1, tab2, tab3, tab4 = st.tabs([
    "Recommendations",
    "User Profile",
    "Statistical Analysis",
    "Model Evaluation"
])

with tab1:

    st.header("Personalized Recommendations")

    if st.button(
        "Generate Recommendations",
        type="primary"
    ):

        recommendations = recommender.recommend(
            int(user_id),
            top_n=top_n,
            method=methods[selected_method]
        )

        st.session_state["recommendations"] = (
            recommendations
        )

        st.session_state["selection"] = (
            int(user_id),
            selected_method,
            top_n
        )

    current_selection = (
        int(user_id),
        selected_method,
        top_n
    )

    if (
        "recommendations" in st.session_state
        and st.session_state.get("selection")
        == current_selection
    ):

        recommendations = st.session_state[
            "recommendations"
        ]

        st.success("Recommendations generated!")

        st.dataframe(
            recommendations,
            use_container_width=True,
            hide_index=True
        )

        st.bar_chart(
            recommendations.set_index("title")[
                "predicted_rating"
            ]
        )

        st.download_button(
            "Download Recommendations",
            recommendations.to_csv(index=False),
            file_name="recommendations.csv",
            mime="text/csv"
        )

with tab2:

    st.header(f"User Profile: {user_id}")

    train = pd.read_csv(
        "data/processed/train.csv"
    )

    user_ratings = train[
        train["userId"] == user_id
    ].merge(
        movies,
        on="movieId"
    )

    col1, col2 = st.columns(2)

    col1.metric(
        "Rated movies in training set",
        len(user_ratings)
    )

    col2.metric(
        "Average rating",
        round(user_ratings["rating"].mean(), 2)
    )

    st.subheader("Favorite Movies")

    st.dataframe(
        user_ratings.sort_values(
            "rating",
            ascending=False
        )[["title", "genres", "rating"]].head(15),
        use_container_width=True,
        hide_index=True
    )

    st.subheader("Rating Distribution")

    st.bar_chart(
        user_ratings["rating"].value_counts().sort_index()
    )

with tab3:

    st.header("Exploratory Data Analysis")

    st.dataframe(
        ratings["rating"].describe()
    )

    charts = [
        "rating_distribution.png",
        "popular_movies.png",
        "user_activity.png",
        "rating_boxplot.png",
        "genre_distribution.png"
    ]

    for chart in charts:
        path = Path("results") / chart

        if path.exists():
            st.image(str(path))

with tab4:

    st.header("Model Performance Comparison")

    path = Path("results/model_comparison.csv")

    if path.exists():

        results = pd.read_csv(path)

        st.dataframe(
            results.round(4),
            use_container_width=True,
            hide_index=True
        )

        best = results.loc[
            results["RMSE"].idxmin()
        ]

        st.metric(
            "Lowest RMSE",
            round(best["RMSE"], 4)
        )

        st.info(
            f"Best rating prediction model: {best['Model']}"
        )

        best_ranking = results.loc[
            results["Recall@10"].idxmax()
        ]

        st.info(
            "Best model by Recall@10: "
            f"{best_ranking['Model']}"
        )

        st.bar_chart(
            results.set_index("Model")[
                ["RMSE", "MAE"]
            ]
        )

        st.bar_chart(
            results.set_index("Model")[
                ["Precision@10", "Recall@10", "HitRate@10"]
            ]
        )

    else:
        st.warning("Run evaluate.py first.")

st.divider()

st.caption(
    "CineMatch AI | Python | Scikit-learn | "
    "Collaborative Filtering | Truncated SVD"
)
