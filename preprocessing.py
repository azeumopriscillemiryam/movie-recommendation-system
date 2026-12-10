
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

DATA_PATH = Path("data/ml-latest-small")
OUTPUT_PATH = Path("data/processed")


def load_data():
    ratings = pd.read_csv(DATA_PATH / "ratings.csv")
    movies = pd.read_csv(DATA_PATH / "movies.csv")

    return ratings, movies


def clean_data(ratings, movies):
    ratings = ratings.dropna(
        subset=["userId", "movieId", "rating"]
    )

    ratings = ratings.drop_duplicates(
        subset=["userId", "movieId"]
    )

    ratings = ratings[
        ratings["rating"].between(0.5, 5)
    ]

    movies = movies.drop_duplicates(
        subset=["movieId"]
    )

    ratings = ratings[
        ratings["movieId"].isin(movies["movieId"])
    ]

    return ratings, movies


def split_data(ratings):
    train, test = train_test_split(
        ratings,
        test_size=0.20,
        random_state=42,
        stratify=ratings["userId"]
    )

    return train, test


def main():
    OUTPUT_PATH.mkdir(parents=True, exist_ok=True)

    ratings, movies = load_data()

    ratings, movies = clean_data(ratings, movies)

    train, test = split_data(ratings)

    train.to_csv(
        OUTPUT_PATH / "train.csv", index=False
    )

    test.to_csv(
        OUTPUT_PATH / "test.csv", index=False
    )

    movies.to_csv(
        OUTPUT_PATH / "movies.csv", index=False
    )

    print("===== DATA PREPROCESSING =====")
    print("Total ratings:", len(ratings))
    print("Training samples:", len(train))
    print("Testing samples:", len(test))
    print("Users:", ratings["userId"].nunique())
    print("Movies:", movies["movieId"].nunique())
    print("Preprocessing completed successfully!")


if __name__ == "__main__":
    main()
