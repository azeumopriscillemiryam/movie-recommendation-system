
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

Path("results").mkdir(exist_ok=True)

sns.set_theme(style="whitegrid")

# Load datasets
ratings = pd.read_csv(
    "data/ml-latest-small/ratings.csv"
)

movies = pd.read_csv(
    "data/ml-latest-small/movies.csv"
)

# Dataset overview
print("\n===== DATASET OVERVIEW =====")

print("Ratings:", len(ratings))
print("Movies:", len(movies))
print("Users:", ratings["userId"].nunique())

print("\n===== FIRST FIVE RATINGS =====")
print(ratings.head())

# Data quality
print("\n===== MISSING VALUES =====")
print(ratings.isnull().sum())
print(movies.isnull().sum())

print("\n===== DUPLICATES =====")
print(ratings.duplicated().sum())

# Descriptive statistics
print("\n===== DESCRIPTIVE STATISTICS =====")
print(ratings["rating"].describe())

print("\nMean:", ratings["rating"].mean())
print("Median:", ratings["rating"].median())
print("Variance:", ratings["rating"].var())
print("Standard deviation:", ratings["rating"].std())
print("Skewness:", ratings["rating"].skew())
print("Kurtosis:", ratings["rating"].kurt())

# Merge datasets
data = ratings.merge(movies, on="movieId")

# Rating distribution
plt.figure(figsize=(10, 6))

sns.countplot(data=ratings, x="rating")

plt.title("Distribution of Movie Ratings")
plt.xlabel("Rating")
plt.ylabel("Frequency")
plt.tight_layout()

plt.savefig(
    "results/rating_distribution.png",
    dpi=150
)

plt.close()

# Most rated movies
popular = data["title"].value_counts().head(10)

plt.figure(figsize=(12, 7))

popular.sort_values().plot(kind="barh")

plt.title("Top 10 Most Rated Movies")
plt.xlabel("Number of Ratings")
plt.tight_layout()

plt.savefig(
    "results/popular_movies.png",
    dpi=150
)

plt.close()

# User activity distribution
user_activity = ratings.groupby("userId").size()

plt.figure(figsize=(10, 6))

sns.histplot(user_activity, bins=40, kde=True)

plt.title("User Activity Distribution")
plt.xlabel("Number of Ratings per User")
plt.ylabel("Number of Users")
plt.tight_layout()

plt.savefig(
    "results/user_activity.png",
    dpi=150
)

plt.close()

# Rating boxplot
plt.figure(figsize=(10, 4))

sns.boxplot(x=ratings["rating"])

plt.title("Movie Ratings Boxplot")
plt.tight_layout()

plt.savefig(
    "results/rating_boxplot.png",
    dpi=150
)

plt.close()

# Genre analysis
genres = movies["genres"].str.split("|").explode()
genre_counts = genres.value_counts()

plt.figure(figsize=(12, 7))

genre_counts.sort_values().plot(kind="barh")

plt.title("Movie Genre Distribution")
plt.xlabel("Number of Movies")
plt.tight_layout()

plt.savefig(
    "results/genre_distribution.png",
    dpi=150
)

plt.close()

# Matrix sparsity
n_users = ratings["userId"].nunique()
n_movies = movies["movieId"].nunique()

sparsity = 1 - (
    len(ratings) / (n_users * n_movies)
)

print("\n===== MATRIX SPARSITY =====")
print(f"Sparsity: {sparsity:.2%}")

print("\n===== TOP 10 MOST RATED MOVIES =====")
print(popular)

print("\nAnalysis completed successfully!")
print("Charts saved in results/")
