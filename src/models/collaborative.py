import implicit
import pandas as pd
from scipy.sparse import coo_matrix


class CollaborativeRecommender:
    def __init__(self, factors=50, regularization=0.1, iterations=20):
        self.model = implicit.als.AlternatingLeastSquares(
            factors=factors,
            regularization=regularization,
            iterations=iterations
        )
        self.user_map = {}
        self.item_map = {}
        self.user_map_reverse = {}
        self.item_map_reverse = {}

    def fit(self, ratings: pd.DataFrame):
        users = ratings["user_id"].astype("category")
        items = ratings["product_id"].astype("category")

        self.user_map = dict(enumerate(users.cat.categories))
        self.item_map = dict(enumerate(items.cat.categories))

        self.user_map_reverse = {v: k for k, v in self.user_map.items()}
        self.item_map_reverse = {v: k for k, v in self.item_map.items()}

        matrix = coo_matrix(
            (ratings["rating"], (users.cat.codes, items.cat.codes))
        )

        self.model.fit(matrix.tocsr())
        return self

    def recommend_for_user(self, user_id: str, top_k=5):
        if user_id not in self.user_map_reverse:
            raise ValueError(f"Unknown user_id: {user_id}")

        uid = self.user_map_reverse[user_id]
        results = self.model.recommend(
            uid,
            None,
            N=top_k
        )

        return [
            self.item_map[item_id]
            for item_id, score in results
        ]
