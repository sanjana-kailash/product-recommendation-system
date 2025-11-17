import pandas as pd
from pathlib import Path

DATA_PATH = Path("data/raw/products.csv")


def load_ratings() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)

    # Check required columns
    for col in ["reviews.username", "id", "reviews.rating"]:
        if col not in df.columns:
            raise ValueError(f"Required column missing: {col}")

    ratings = df[["reviews.username", "id", "reviews.rating"]].dropna()

    ratings = ratings.rename(columns={
        "reviews.username": "user_id",
        "id": "product_id",
        "reviews.rating": "rating"
    })

    # Basic cleaning
    ratings["user_id"] = ratings["user_id"].astype(str)
    ratings["product_id"] = ratings["product_id"].astype(str)
    ratings["rating"] = ratings["rating"].astype(float)

    # Keep only sensible ratings (1–5, just in case)
    ratings = ratings[(ratings["rating"] >= 1.0) & (ratings["rating"] <= 5.0)]

    return ratings


if __name__ == "__main__":
    r = load_ratings()
    print(r.head())
    print(r.shape)
