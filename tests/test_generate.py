import unittest
from collections import deque

import pandas as pd
from pandas.testing import assert_frame_equal

from src.generate import EXPECTED_COLUMNS, generate_transactions

FRAUD_ARCHETYPES = {
    "drain",
    "velocity",
    "impossible_travel",
    "card_testing",
    "new_account",
    "subtle",
}


class TestGenerateTransactions(unittest.TestCase):
    def test_schema_exact_columns_no_nan_valid_values(self):
        df = generate_transactions(n_rows=1500, fraud_rate=0.05, seed=7)

        self.assertEqual(list(df.columns), EXPECTED_COLUMNS)
        self.assertEqual(len(df), 1500)
        self.assertFalse(df[EXPECTED_COLUMNS].isna().any().any())
        self.assertTrue(pd.api.types.is_datetime64_any_dtype(df["timestamp"]))
        self.assertTrue((df["amount"] > 0).all())
        self.assertTrue(set(df["fraud_label"].unique()) <= {0, 1})
        self.assertTrue((df["available_balance_before"] > 0).all())
        self.assertTrue((df["failed_attempts_last_24h"] >= 0).all())
        self.assertTrue((df["account_age_days"] >= 0).all())

    def test_reproducible_same_seed_and_differs_other_seed(self):
        a = generate_transactions(n_rows=800, fraud_rate=0.05, seed=3)
        b = generate_transactions(n_rows=800, fraud_rate=0.05, seed=3)
        c = generate_transactions(n_rows=800, fraud_rate=0.05, seed=4)

        assert_frame_equal(a, b)
        self.assertFalse(a.equals(c))

    def test_fraud_proportion_approx_target(self):
        df = generate_transactions(n_rows=4000, fraud_rate=0.05, seed=11)
        rate = df["fraud_label"].mean()
        self.assertGreaterEqual(rate, 0.035)
        self.assertLessEqual(rate, 0.065)

    def test_chronological_unique_ids(self):
        df = generate_transactions(n_rows=1500, fraud_rate=0.05, seed=5)
        self.assertTrue(df["timestamp"].is_monotonic_increasing)
        self.assertEqual(df["transaction_id"].nunique(), len(df))

    def test_causal_trailing_fields_match_recomputation(self):
        df = generate_transactions(n_rows=2500, fraud_rate=0.05, seed=13)
        df = df.sort_values(["timestamp", "transaction_id"]).reset_index(drop=True)

        mismatches_1h = 0
        mismatches_avg = 0
        checked_avg = 0
        for _, group in df.groupby("customer_id", sort=False):
            times = list(group["timestamp"])
            amounts = list(group["amount"])
            recent_1h = deque()
            recent_30d = deque()  # (timestamp, amount)
            for idx, (ts, amount) in enumerate(zip(times, amounts)):
                while recent_1h and (ts - recent_1h[0]).total_seconds() >= 3600:
                    recent_1h.popleft()
                if int(group["transactions_last_1h"].iloc[idx]) != len(recent_1h):
                    mismatches_1h += 1

                while recent_30d and (ts - recent_30d[0][0]).days >= 30:
                    recent_30d.popleft()
                if recent_30d:
                    expected_avg = sum(a for _, a in recent_30d) / len(recent_30d)
                    checked_avg += 1
                    if abs(float(group["avg_amount_30d"].iloc[idx]) - expected_avg) > 1e-6:
                        mismatches_avg += 1

                recent_1h.append(ts)
                recent_30d.append((ts, float(amount)))

        self.assertEqual(mismatches_1h, 0)
        self.assertGreater(checked_avg, 0)
        self.assertEqual(mismatches_avg, 0)

    def test_successful_amount_never_exceeds_available_balance(self):
        df = generate_transactions(n_rows=2000, fraud_rate=0.05, seed=17)
        self.assertTrue((df["amount"] <= df["available_balance_before"] * 1.000001).all())

    def test_internal_archetypes_all_present(self):
        df = generate_transactions(
            n_rows=4000, fraud_rate=0.05, seed=19, include_archetypes=True
        )
        fraud = df[df["fraud_label"] == 1]
        present = set(fraud["archetype"].unique())
        self.assertTrue(FRAUD_ARCHETYPES <= present, present)
        self.assertEqual(set(df[df["fraud_label"] == 0]["archetype"].unique()), {"legit"})
        for archetype in FRAUD_ARCHETYPES:
            self.assertGreaterEqual(int((fraud["archetype"] == archetype).sum()), 5, archetype)
        # La mezcla se controla por fila: velocity no puede dominar por emitir ráfagas.
        shares = fraud["archetype"].value_counts(normalize=True)
        self.assertLessEqual(float(shares.get("velocity", 0.0)), 0.35)
        self.assertGreaterEqual(float(shares.get("subtle", 0.0)), 0.08)


if __name__ == "__main__":
    unittest.main()
