"""Item-to-item collaborative filtering product recommender using cosine similarity."""

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity


class ProductRecommender:
    """Computes product-to-product similarity from customer co-purchase behavior."""

    def __init__(
        self,
        similarity_matrix: pd.DataFrame,
        co_purchase_counts: pd.DataFrame,
        product_metadata: pd.DataFrame,
    ) -> None:
        self.similarity_matrix = similarity_matrix
        self.co_purchase_counts = co_purchase_counts
        self.product_metadata = product_metadata.set_index("id")

    @classmethod
    def fit(
        cls,
        orders: pd.DataFrame,
        order_items: pd.DataFrame,
        product_variants: pd.DataFrame,
        products: pd.DataFrame,
        categories: pd.DataFrame | None = None,
    ) -> "ProductRecommender":
        interactions = (
            order_items[["order_id", "product_variant_id", "quantity"]]
            .merge(orders[["id", "customer_id"]], left_on="order_id", right_on="id", how="inner")
            .merge(
                product_variants[["id", "product_id"]],
                left_on="product_variant_id",
                right_on="id",
                how="inner",
                suffixes=("", "_pv"),
            )
        )

        # Product x Customer matrix
        prod_cust = (
            interactions.groupby(["product_id", "customer_id"])["quantity"]
            .sum()
            .unstack(fill_value=0.0)
        )

        sim_values = cosine_similarity(prod_cust.to_numpy(dtype=float))
        sim_df = pd.DataFrame(sim_values, index=prod_cust.index, columns=prod_cust.index)

        binary = (prod_cust.to_numpy() > 0).astype(np.int32)
        co_counts = pd.DataFrame(binary @ binary.T, index=prod_cust.index, columns=prod_cust.index)

        meta = products[["id", "name", "category_id"]].copy()
        if categories is not None and {"id", "name"}.issubset(categories.columns):
            meta = meta.merge(
                categories[["id", "name"]].rename(columns={"id": "category_id", "name": "category"}),
                on="category_id",
                how="left",
            )
        else:
            meta["category"] = "Unknown"

        return cls(similarity_matrix=sim_df, co_purchase_counts=co_counts, product_metadata=meta)

    @property
    def product_count(self) -> int:
        return int(len(self.similarity_matrix))

    def recommend(self, product_id: int, top_n: int = 5) -> pd.DataFrame:
        """Return the top-N most similar products excluding the query product itself."""
        if product_id not in self.similarity_matrix.index:
            raise KeyError(f"Product ID {product_id} not found in interaction matrix.")

        scores = self.similarity_matrix.loc[product_id].drop(index=product_id)
        top_scores = scores.sort_values(ascending=False).head(top_n)

        rows = []
        for rank, (sim_id, score) in enumerate(top_scores.items(), start=1):
            name = (
                str(self.product_metadata.loc[sim_id, "name"])
                if sim_id in self.product_metadata.index
                else f"Product {sim_id}"
            )
            category = (
                str(self.product_metadata.loc[sim_id, "category"])
                if sim_id in self.product_metadata.index
                else "Unknown"
            )
            shared = int(self.co_purchase_counts.loc[product_id, sim_id])
            rows.append(
                {
                    "rank": rank,
                    "similar_product_id": int(sim_id),
                    "similar_product": name,
                    "category": category,
                    "similarity": round(float(score), 4),
                    "shared_customers": shared,
                }
            )
        return pd.DataFrame(rows)

    def export_batch(self, product_ids: list[int], top_n: int = 5) -> pd.DataFrame:
        """Generate a flat table of recommendations for a list of product IDs."""
        frames = []
        for pid in product_ids:
            if pid not in self.similarity_matrix.index:
                continue
            recs = self.recommend(pid, top_n=top_n)
            src_name = (
                str(self.product_metadata.loc[pid, "name"])
                if pid in self.product_metadata.index
                else f"Product {pid}"
            )
            recs.insert(0, "product_name", src_name)
            recs.insert(0, "product_id", int(pid))
            frames.append(recs)
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
