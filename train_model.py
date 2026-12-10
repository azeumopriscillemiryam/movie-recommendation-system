
import numpy as np
import pandas as pd
import joblib

from pathlib import Path
from scipy.sparse import csr_matrix
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.decomposition import TruncatedSVD

MODEL_PATH = Path("models")
MODEL_PATH.mkdir(exist_ok=True)

# Load training data only
train = pd.read_csv("data/processed/train.csv")

movies = pd.read_csv("data/processed/movies.csv")

# Create user-item matrix
matrix = train.pivot(
    index="userId",
    columns="movieId",
    values="rating"
)

matrix = matrix.reindex(
    columns=movies["movieId"].tolist()
)

user_ids = matrix.index.to_numpy()
movie_ids = matrix.columns.to_numpy()

observed = matrix.notna().to_numpy()
ratings = matrix.fillna(0).to_numpy(dtype=np.float32)

global_mean = train["rating"].mean()

user_means = matrix.mean(axis=1).to_numpy(
    dtype=np.float32
)

# Center observed ratings
centered = np.where(
    observed,
    ratings - user_means[:, None],
    0
).astype(np.float32)

sparse_matrix = csr_matrix(centered)

# Baseline model
print("Training Popularity-Based model...")

stats = train.groupby("movieId")["rating"].agg(
    ["mean", "count"]
).reindex(movie_ids)

counts = stats["count"].fillna(0).to_numpy()

means = stats["mean"].fillna(
    global_mean
).to_numpy()

# Bayesian weighted mean
m = 10

popularity = (
    counts * means + m * global_mean
) / (counts + m)

# User-Based Collaborative Filtering
print("Training User-Based model...")

user_similarity = cosine_similarity(sparse_matrix)

np.fill_diagonal(user_similarity, 0)

# Item-Based Collaborative Filtering
print("Training Item-Based model...")

item_similarity = cosine_similarity(
    sparse_matrix.T,
    dense_output=False
)

item_similarity.setdiag(0)
item_similarity.eliminate_zeros()

# Matrix Factorization
print("Training Truncated SVD model...")

svd = TruncatedSVD(
    n_components=50,
    random_state=42
)

user_factors = svd.fit_transform(sparse_matrix)

item_factors = svd.components_

svd_predictions = (
    user_factors @ item_factors
    + user_means[:, None]
)

svd_predictions = np.clip(
    svd_predictions, 0.5, 5
)

# Save trained models
bundle = {
    "user_ids": user_ids,
    "movie_ids": movie_ids,
    "ratings": ratings,
    "observed": observed,
    "centered": centered,
    "user_means": user_means,
    "global_mean": global_mean,
    "popularity": popularity,
    "counts": counts,
    "user_similarity": user_similarity,
    "item_similarity": item_similarity,
    "svd_predictions": svd_predictions
}

joblib.dump(
    bundle,
    MODEL_PATH / "recommender.joblib",
    compress=3
)

print("\n===== TRAINING COMPLETED =====")
print("User-item matrix:", matrix.shape)
print("SVD components:", svd.n_components)

print(
    "Explained variance ratio:",
    round(svd.explained_variance_ratio_.sum(), 4)
)

print("Models saved successfully!")
