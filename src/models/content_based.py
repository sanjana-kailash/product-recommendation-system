from typing import List
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class ContentBasedRecommender:
    """
    Content-based product recommender using TF-IDF over product text
    (title + category + review text) and cosine similarity.
    """

    def __init__(self, max_features: int = 10000):
        self.vectorizer = TfidfVectorizer(
            max_features=max_features,
            stop_words="english"
        )
        self.product_embeddings = None
        self.product_ids: List[str] = []

    def _build_corpus(self, products: pd.DataFrame) -> pd.Series:
        title = products["product_title"].fillna("")
        category = (
            products["product_category"]
            if "product_category" in products.columns
            else ""
        )
        category = category.fillna("")

        if "review_text" in products.columns:
            review = products["review_text"].fillna("")
        else:
            review = ""

        corpus = title.astype(str) + " " + category.astype(str) + " " + review.astype(str)
        return corpus

    def fit(self, products: pd.DataFrame) -> "ContentBasedRecommender":
        if "product_id" not in products.columns:
            raise ValueError("product_id column is required")

        self.product_ids = products["product_id"].astype(str).tolist()
        corpus = self._build_corpus(products)
        self.product_embeddings = self.vectorizer.fit_transform(corpus)
        return self

    def recommend_similar(self, product_id: str, top_k: int = 10) -> List[str]:
        if self.product_embeddings is None or not self.product_ids:
            raise RuntimeError("Model has not been fit yet.")

        product_id = str(product_id)
        if product_id not in self.product_ids:
            raise ValueError(f"{product_id} not found in known product_ids")

        idx = self.product_ids.index(product_id)
        query_vec = self.product_embeddings[idx]

        similarities = cosine_similarity(query_vec, self.product_embeddings)[0]
        ranked_indices = similarities.argsort()[::-1]

        recommendations: List[str] = []
        for i in ranked_indices:
            pid = self.product_ids[i]
            if pid == product_id:
                continue
            recommendations.append(pid)
            if len(recommendations) >= top_k:
                break

        return recommendations
