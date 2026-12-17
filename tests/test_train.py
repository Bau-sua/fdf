import unittest

import numpy as np

from src.generate import generate_transactions
from src.train import build_models, prepare_features, train_models


class TestPrepareFeatures(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df = generate_transactions(n_rows=1200, fraud_rate=0.05, seed=23)

    def test_feature_matrix_shape_and_no_raw_strings_or_ids(self):
        X, y = prepare_features(self.df)
        self.assertEqual(len(X), len(self.df))
        self.assertEqual(int(y.sum()), int(self.df["fraud_label"].sum()))
        for col in [
            "transaction_id",
            "customer_id",
            "timestamp",
            "merchant_id",
            "device_id",
            "ip_address",
            "merchant_category",
            "country",
            "channel",
            "fraud_label",
        ]:
            self.assertNotIn(col, X.columns)
        for col in ["device_is_new", "amount_to_avg30d", "is_foreign"]:
            self.assertIn(col, X.columns)
        # one-hot de categóricas con vocabulario fijo
        self.assertTrue(any(c.startswith("merchant_category_") for c in X.columns))
        self.assertTrue(any(c.startswith("channel_") for c in X.columns))
        self.assertTrue(all(np.isfinite(X.select_dtypes("number").to_numpy()[~np.isnan(X.select_dtypes("number").to_numpy())])))

    def test_build_models_keys(self):
        models = build_models()
        self.assertEqual(
            set(models), {"logistic_regression", "random_forest", "xgboost"}
        )


class TestTrainModelsSmoke(unittest.TestCase):
    def test_logistic_smoke_scores_in_range(self):
        df = generate_transactions(n_rows=1500, fraud_rate=0.10, seed=29)
        X, y = prepare_features(df)
        split = 1000
        dummy_val = X.iloc[split:]
        models, scores = train_models(
            X.iloc[:split],
            y.iloc[:split],
            dummy_val,
            y.iloc[split:],
            model_names=("logistic_regression",),
            include_isolation=False,
        )
        self.assertIn("logistic_regression", models)
        s = scores["logistic_regression"]
        self.assertEqual(len(s), len(dummy_val))
        self.assertTrue(((s >= 0.0) & (s <= 1.0)).all())


if __name__ == "__main__":
    unittest.main()
