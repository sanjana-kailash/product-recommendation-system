from src.data.load_data import load_products
from src.models.content_based import ContentBasedRecommender


def main():
    products = load_products()

    # If dataset is huge, limit for now
    if len(products) > 5000:
        products = products.head(5000)

    print("Columns:", products.columns)

    model = ContentBasedRecommender(max_features=5000)
    model.fit(products)

    sample_id = str(products["product_id"].iloc[0])
    print("Sample product_id:", sample_id)
    print("Sample title:", products["product_title"].iloc[0])

    rec_ids = model.recommend_similar(sample_id, top_k=5)
    print("Top-5 similar product_ids:", rec_ids)

    subset = products[products["product_id"].astype(str).isin([sample_id] + rec_ids)][
        ["product_id", "product_title"]
    ]
    print("\nSample + recommended products:")
    print(subset)


if __name__ == "__main__":
    main()
