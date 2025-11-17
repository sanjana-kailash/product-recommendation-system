import pandas as pd
from pathlib import Path

DATA_PATH = Path("data/raw/products.csv")

def load_ratings():
    df = pd.read_csv(DATA_PATH)

    if "reviews.username" not in df.columns:
        raise ValueError("reviews.username column missing")

    if "reviews.rating" not in df.columns:
        raise ValueError("reviews.rating column missing")

    if "id" not in df.columns:
        raise ValueError("id column missing (product_id)")

    ratings = df[["reviews.username", "id", "reviews.rating"]].dropna()

    ratings = ratings.rename(columns={
        "reviews.username": "user_id",
        "id": "product_id",
        "reviews.rating": "rating"
    })

    ratings["rating"] = ratings["rating"].astype(float)
    ratings["user_id"] = ratings["user_id"].astype(str)
    ratings["product_id"] = ratings["product_id"].astype(str)

    return ratings


if __name__ == "__main__":
    r = load_ratings()
    print(r.head())
    print(r.shape)
