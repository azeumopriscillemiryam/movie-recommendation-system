
import joblib
import numpy as np
import pandas as pd

from functools import lru_cache


class MovieRecommender:

    def __init__(self):
        self.model = joblib.load(
            "models/recommender.joblib"
        )

        self.movies = pd.read_csv(
            "data/processed/movies.csv"
        )

        self.user_index = {
            int(uid): i
            for i, uid in enumerate(
                self.model["user_ids"]
            )
        }

        self.movie_index = {
            int(mid): i
            for i, mid in enumerate(
                self.model["movie_ids"]
            )
        }

    @lru_cache(maxsize=128)
    def predict_all(self, user_id, method="svd"):
        m = self.model

        if user_id not in self.user_index:
            return m["popularity"].copy()

        u = self.user_index[user_id]

        if method == "popularity":
            predictions = m["popularity"].copy()

        elif method == "user_based":
            weights = np.maximum(
                m["user_similarity"][u], 0
            )

            numerator = weights @ m["centered"]

            denominator = weights @ m["observed"]

            residuals = np.divide(
                numerator,
                denominator,
                out=np.zeros_like(numerator),
                where=denominator > 0
            )

            predictions = (
                m["user_means"][u] + residuals
            )

        elif method == "item_based":
            similarity = m["item_similarity"]

            rated_indices = np.flatnonzero(
                m["observed"][u]
            )

            weights = similarity[:, rated_indices].copy()

            weights.data = np.maximum(
                weights.data, 0
            )

            numerator = np.asarray(
                weights @ m["centered"][u, rated_indices]
            ).ravel()

            denominator = np.asarray(
                weights.sum(axis=1)
            ).ravel()

            residuals = np.divide(
                numerator,
                denominator,
                out=np.zeros_like(numerator),
                where=denominator > 0
            )

            predictions = (
                m["user_means"][u] + residuals
            )

        elif method == "svd":
            predictions = m["svd_predictions"][u].copy()

        else:
            raise ValueError("Unknown recommendation method")

        # Fallback for movies unseen during training
        predictions = np.where(
            m["counts"] > 0,
            predictions,
            m["global_mean"]
        )

        return np.clip(predictions, 0.5, 5)

    def recommend(self, user_id, top_n=10, method="svd"):
        predictions = self.predict_all(
            user_id, method
        )

        df = pd.DataFrame({
            "movieId": self.model["movie_ids"],
            "predicted_rating": predictions
        })

        # Exclude items with no training interactions
        df = df[self.model["counts"] > 0]

        # Exclude already rated movies
        if user_id in self.user_index:
            u = self.user_index[user_id]

            rated_movies = self.model["movie_ids"][
                self.model["observed"][u]
            ]

            df = df[
                ~df["movieId"].isin(rated_movies)
            ]

        df = df.merge(self.movies, on="movieId")

        df = df.sort_values(
            "predicted_rating",
            ascending=False
        ).head(top_n)

        df["predicted_rating"] = df[
            "predicted_rating"
        ].round(3)

        return df[
            ["movieId", "title", "genres",
             "predicted_rating"]
        ].reset_index(drop=True)


if __name__ == "__main__":
    recommender = MovieRecommender()

    user_id = int(input("Enter User ID (1-610): "))

    print("\n===== PERSONALIZED RECOMMENDATIONS =====")

    print(
        recommender.recommend(
            user_id,
            top_n=10,
            method="svd"
        ).to_string(index=False)
    )
