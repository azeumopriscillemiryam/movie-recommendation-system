
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.metrics import mean_squared_error
from sklearn.metrics import mean_absolute_error

from recommender import MovieRecommender

Path("results").mkdir(exist_ok=True)

test = pd.read_csv("data/processed/test.csv")

recommender = MovieRecommender()

METHODS = [
    "popularity",
    "user_based",
    "item_based",
    "svd"
]

K = 10

results = []

for method in METHODS:

    print(f"\nEvaluating {method}...")

    y_true = []
    y_pred = []

    precisions = []
    recalls = []
    hits = []

    for user_id, user_test in test.groupby("userId"):

        user_id = int(user_id)

        predictions = recommender.predict_all(
            user_id, method
        )

        for row in user_test.itertuples():

            if row.movieId not in recommender.movie_index:
                continue

            movie_index = recommender.movie_index[
                row.movieId
            ]

            y_true.append(row.rating)
            y_pred.append(predictions[movie_index])

        relevant_movies = set(
            user_test.loc[
                user_test["rating"] >= 4,
                "movieId"
            ]
        )

        if not relevant_movies:
            continue

        recommendations = recommender.recommend(
            user_id,
            top_n=K,
            method=method
        )

        recommended_movies = set(
            recommendations["movieId"]
        )

        correct = len(
            relevant_movies & recommended_movies
        )

        precisions.append(correct / K)

        recalls.append(
            correct / len(relevant_movies)
        )

        hits.append(int(correct > 0))

    rmse = np.sqrt(
        mean_squared_error(y_true, y_pred)
    )

    mae = mean_absolute_error(y_true, y_pred)

    results.append({
        "Model": method,
        "RMSE": rmse,
        "MAE": mae,
        "Precision@10": np.mean(precisions),
        "Recall@10": np.mean(recalls),
        "HitRate@10": np.mean(hits)
    })

    print(f"RMSE: {rmse:.4f}")
    print(f"MAE: {mae:.4f}")

results_df = pd.DataFrame(results)

results_df.to_csv(
    "results/model_comparison.csv",
    index=False
)

print("\n===== MODEL COMPARISON =====")
print(results_df.round(4).to_string(index=False))

# RMSE and MAE comparison
results_df.set_index("Model")[
    ["RMSE", "MAE"]
].plot(
    kind="bar",
    figsize=(10, 6)
)

plt.title("Rating Prediction Performance")
plt.ylabel("Prediction Error")
plt.xticks(rotation=15)
plt.tight_layout()

plt.savefig(
    "results/model_error_comparison.png",
    dpi=150
)

plt.close()

# Ranking metrics
results_df.set_index("Model")[
    ["Precision@10", "Recall@10", "HitRate@10"]
].plot(
    kind="bar",
    figsize=(10, 6)
)

plt.title("Top-10 Recommendation Performance")
plt.ylabel("Score")
plt.xticks(rotation=15)
plt.tight_layout()

plt.savefig(
    "results/ranking_comparison.png",
    dpi=150
)

plt.close()

print("\nEvaluation completed successfully!")
print("Results saved in results/")
