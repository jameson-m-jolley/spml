import kagglehub
import pandas as pd
import numpy as np


# Define states for readability (per plan.md)
states = ["falling", "increasing", "same"]
n_states = len(states)
state_to_idx = {s: i for i, s in enumerate(states)}


class markov:
    def __init__(self):
        self.df = None
        self.p_hash = {}  # category -> region -> transition matrix

    def load_and_clean_data(self):
        path = kagglehub.dataset_download("anirudhchauhan/retail-store-inventory-forecasting-dataset")
        file_path = path + "/retail_store_inventory.csv"
        df = pd.read_csv(file_path)
        print(list(df.columns))

        # Parse dates and sort
        df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
        df = df.dropna(subset=["Date"]).sort_values("Date").reset_index(drop=True)

        # Aggregate daily total units ordered per category + region
        daily = (
            df.groupby(["Date", "Category", "Region"])["Units Ordered"]
            .sum()
            .reset_index()
        )

        self.df = daily
        return daily

    def populate_matrixes(self):
        if self.df is None:
            self.load_and_clean_data()

        self.p_hash = {}
        for (cat, reg), grp in self.df.groupby(["Category", "Region"]):
            grp = grp.sort_values("Date")
            units = grp["Units Ordered"].values.astype(float)

            # Label each step as falling / increasing / same
            diffs = np.diff(units)
            seq = []
            for d in diffs:
                if d > 0:
                    seq.append("increasing")
                elif d < 0:
                    seq.append("falling")
                else:
                    seq.append("same")

            # Count state transitions
            mat = np.zeros((n_states, n_states))
            for i in range(len(seq) - 1):
                a = state_to_idx[seq[i]]
                b = state_to_idx[seq[i + 1]]
                mat[a, b] += 1

            # Normalize rows to probabilities; uniform fallback for empty rows
            row_sums = mat.sum(axis=1, keepdims=True)
            mat = np.divide(
                mat,
                row_sums,
                out=np.full_like(mat, 1.0 / n_states),
                where=row_sums > 0,
            )

            if cat not in self.p_hash:
                self.p_hash[cat] = {}
            self.p_hash[cat][reg] = mat

        return self.p_hash

    def make_pred(self, category, region, vector=np.array([1, 1, 1])):
        if category not in self.p_hash or region not in self.p_hash[category]:
            raise ValueError(f"No matrix for category={category}, region={region}")

        mat = self.p_hash[category][region]

        v = np.asarray(vector, dtype=float)
        v_norm = np.linalg.norm(v)
        normalized_vector = v / v_norm if v_norm > 0 else v

        # next state distribution = current vector @ transition matrix
        next_dist = normalized_vector @ mat
        next_state = states[int(np.argmax(next_dist))]

        return next_state, next_dist
