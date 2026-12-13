"""Sparse item-to-item collaborative filtering product recommender using cosine similarity."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.metrics.pairwise import cosine_similarity


class ProductRecommender:
    """Computes top-K product-to-product similarity from sparse customer co-purchase behavior.

    Uses SciPy CSR sparse matrices and top-K neighbor pruning so memory grows as O(P * K)
    instead of O(P * C + P^2) on large retail catalogs.
    """

    def __init__(
        self,
        neighbors: dict[int, list[tuple[int, float, int]]],
        product_metadata: pd.DataFrame,
        *,
        top_k_per_item: int = 50,
    ) -> None:
        self._neighbors = neighbors
        self.top_k_per_item = top_k_per_item
        self.product_metadata = product_metadata.set_index("id")

    @classmethod
    def fit(
        cls,
        orders: pd.DataFrame,
        order_items: pd.DataFrame,
        product_variants: pd.DataFrame,
        products: pd.DataFrame,
        categories: pd.DataFrame | None = None,
        *,
        top_k_per_item: int = 50,
    ) -> ProductRecommender:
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

        grouped = (
            interactions.groupby(["product_id", "customer_id"], as_index=False)["quantity"].sum()
        )
        prod_codes, prod_uniques = pd.factorize(grouped["product_id"], sort=True)
        cust_codes, _cust_uniques = pd.factorize(grouped["customer_id"], sort=False)

        n_products = len(prod_uniques)
        n_customers = int(cust_codes.max()) + 1 if len(cust_codes) else 0

        prod_cust_csr = csr_matrix(
            (grouped["quantity"].to_numpy(dtype=np.float64), (prod_codes, cust_codes)),
            shape=(n_products, n_customers),
        )

        # Sparse cosine similarity & sparse shared-customer co-purchase counts
        sim_csr = cosine_similarity(prod_cust_csr, dense_output=False).tocsr()
        binary_csr = prod_cust_csr.copy()
        binary_csr.data = np.ones_like(binary_csr.data, dtype=np.int32)
        co_counts_csr = (binary_csr @ binary_csr.T).tocsr()

        prod_ids = [int(pid) for pid in prod_uniques]
        neighbors: dict[int, list[tuple[int, float, int]]] = {}
        k_limit = max(1, int(top_k_per_item))

        for row_idx, pid in enumerate(prod_ids):
            start, end = sim_csr.indptr[row_idx], sim_csr.indptr[row_idx + 1]
            col_indices = sim_csr.indices[start:end]
            sim_vals = sim_csr.data[start:end]

            # Map co-purchase counts for this row in O(nnz_row)
            c_start, c_end = co_counts_csr.indptr[row_idx], co_counts_csr.indptr[row_idx + 1]
            row_co = dict(
                zip(
                    co_counts_csr.indices[c_start:c_end].tolist(),
                    co_counts_csr.data[c_start:c_end].tolist(),
                    strict=False,
                )
            )

            # Exclude self and keep only top-K non-zero neighbors
            mask = col_indices != row_idx
            cand_cols = col_indices[mask]
            cand_sims = sim_vals[mask]

            if len(cand_sims) > k_limit:
                top_idx = np.argpartition(cand_sims, -k_limit)[-k_limit:]
                cand_cols = cand_cols[top_idx]
                cand_sims = cand_sims[top_idx]

            order = np.argsort(-cand_sims)
            ranked = [
                (
                    prod_ids[int(cand_cols[i])],
                    float(cand_sims[i]),
                    int(row_co.get(int(cand_cols[i]), 0)),
                )
                for i in order
            ]
            neighbors[pid] = ranked

        meta = products[["id", "name", "category_id"]].copy()
        if categories is not None and {"id", "name"}.issubset(categories.columns):
            meta = meta.merge(
                categories[["id", "name"]].rename(
                    columns={"id": "category_id", "name": "category"}
                ),
                on="category_id",
                how="left",
            )
        else:
            meta["category"] = "Unknown"

        return cls(neighbors=neighbors, product_metadata=meta, top_k_per_item=k_limit)

    @property
    def product_count(self) -> int:
        return len(self._neighbors)

    @property
    def stored_edges(self) -> int:
        """Total number of pruned similarity edges retained in memory."""
        return sum(len(items) for items in self._neighbors.values())

    def recommend(self, product_id: int, top_n: int = 5) -> pd.DataFrame:
        """Return the top-N most similar products excluding the query product itself."""
        if product_id not in self._neighbors:
            raise KeyError(f"Product ID {product_id} not found in interaction matrix.")

        ranked = list(self._neighbors[product_id][:top_n])

        # Backfill with zero-similarity catalog items if fewer than top_n co-purchased neighbors exist
        if len(ranked) < top_n:
            seen = {product_id, *(sim_id for sim_id, _, _ in ranked)}
            for candidate_id in self._neighbors:
                if candidate_id not in seen:
                    ranked.append((candidate_id, 0.0, 0))
                    if len(ranked) >= top_n:
                        break

        rows = []
        for rank, (sim_id, score, shared) in enumerate(ranked, start=1):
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
            rows.append(
                {
                    "rank": rank,
                    "similar_product_id": int(sim_id),
                    "similar_product": name,
                    "category": category,
                    "similarity": round(float(score), 4),
                    "shared_customers": int(shared),
                }
            )
        return pd.DataFrame(rows)

    def export_batch(self, product_ids: list[int], top_n: int = 5) -> pd.DataFrame:
        """Generate a flat table of recommendations for a list of product IDs."""
        frames = []
        for pid in product_ids:
            if pid not in self._neighbors:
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
