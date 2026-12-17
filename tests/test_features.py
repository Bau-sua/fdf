import unittest

import pandas as pd

from src.features import compute_causal_features


def _sample() -> pd.DataFrame:
    ts = pd.to_datetime(
        [
            "2025-01-01 09:00:00",
            "2025-01-01 11:00:00",
            "2025-01-01 12:30:00",
            "2025-01-02 09:00:00",
        ]
    )
    return pd.DataFrame(
        {
            "transaction_id": ["TX0000001", "TX0000002", "TX0000003", "TX0000004"],
            "customer_id": ["C1", "C1", "C1", "C1"],
            "timestamp": ts,
            "amount": [100.0, 50.0, 300.0, 10.0],
            "merchant_id": ["M1", "M1", "M2", "M1"],
            "merchant_category": ["retail", "retail", "travel", "retail"],
            "payment_method": ["card", "card", "card", "card"],
            "country": ["AR", "AR", "BR", "AR"],
            "device_id": ["D1", "D1", "D2", "D1"],
            "ip_address": ["AR-01", "AR-01", "BR-03", "AR-01"],
            "account_age_days": [400, 400, 400, 401],
            "transactions_last_1h": [0, 0, 0, 0],
            "avg_amount_30d": [100.0, 100.0, 100.0, 100.0],
            "customer_home_country": ["AR", "AR", "AR", "AR"],
            "channel": ["in-store", "online", "online", "in-store"],
            "failed_attempts_last_24h": [0, 0, 1, 0],
            "available_balance_before": [1000.0, 900.0, 850.0, 550.0],
            "fraud_label": [0, 0, 1, 0],
        }
    )


class TestCausalFeatures(unittest.TestCase):
    def test_known_feature_values(self):
        out = compute_causal_features(_sample())

        self.assertEqual(out["device_is_new"].tolist(), [True, False, True, False])
        self.assertEqual(out["category_is_new"].tolist(), [True, False, True, False])
        self.assertEqual(out["merchant_is_new"].tolist(), [True, False, True, False])
        self.assertEqual(out["is_foreign"].tolist(), [False, False, True, False])
        self.assertEqual(out["amount_to_avg30d"].tolist(), [1.0, 0.5, 3.0, 0.1])
        self.assertAlmostEqual(float(out.loc[1, "hours_since_prev_txn"]), 2.0)
        self.assertAlmostEqual(float(out.loc[2, "hours_since_prev_txn"]), 1.5)
        self.assertTrue(pd.isna(out.loc[0, "hours_since_prev_txn"]))

    def test_future_rows_do_not_change_past_features(self):
        base = compute_causal_features(_sample())

        mutated_input = _sample()
        mutated_input.loc[3, "amount"] = 99999.0
        mutated_input.loc[3, "device_id"] = "D_BRAND_NEW"
        mutated_input.loc[3, "merchant_category"] = "electronics"
        mutated = compute_causal_features(mutated_input)

        feature_cols = [
            "device_is_new",
            "category_is_new",
            "merchant_is_new",
            "amount_to_avg30d",
            "amount_to_balance",
            "hours_since_prev_txn",
            "customer_past_avg_amount",
            "country_changed",
        ]
        pd.testing.assert_frame_equal(
            base.iloc[:3][feature_cols].reset_index(drop=True),
            mutated.iloc[:3][feature_cols].reset_index(drop=True),
        )


if __name__ == "__main__":
    unittest.main()
