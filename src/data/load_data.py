import pandas as pd
from pathlib import Path

DATA_DIR = Path("data/raw")


def load_products(filename: str = "products.csv") -> pd.DataFrame:
    path = DATA_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"Could not find {path}. "
                                f"Make sure your dataset is saved there.")

    df = pd.read_csv(path)

    # Rename key columns from the Amazon dataset to our standard names
    rename_map = {
        "id": "product_id",
        "name": "product_title",
        "categories": "product_category",
        "reviews.text": "review_text",
    }
    df = df.rename(columns=rename_map)

    # Make sure these exist
    required_cols = ["product_id", "product_title"]
    for col in required_cols:
        if col not in df.columns:
            raise ValueError(f"Required column missing after rename: {col}")

    # Ensure text columns are strings
    for col in ["product_id", "product_title", "product_category", "review_text"]:
        if col in df.columns:
            df[col] = df[col].astype(str)

    return df


if __name__ == "__main__":
    products = load_products()
    print(products.head())
    print(products.columns)
