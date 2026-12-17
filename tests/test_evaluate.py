import unittest

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from src.evaluate import (
    evaluate_scores,
    recall_at_precision,
    temporal_split,
    walk_forward_folds,
)
from src.train import rule_zero_scores


class TestEvaluateScores(unittest.TestCase):
    def test_known_metrics_at_operating_threshold(self):
        y = np.array([0, 0, 1, 1])
        scores = np.array([0.1, 0.4, 0.35, 0.9])
        amounts = np.array([10.0, 20.0, 30.0, 40.0])

        m = evaluate_scores(y, scores, amounts=amounts, threshold=0.5)

        self.assertAlmostEqual(m["pr_auc"], float(average_precision_score(y, scores)))
        self.assertAlmostEqual(m["precision"], 1.0)
        self.assertAlmostEqual(m["recall"], 0.5)
        self.assertAlmostEqual(m["f1"], 2 / 3)
        self.assertAlmostEqual(m["fp_per_1000"], 0.0)
        self.assertAlmostEqual(m["fraud_money_detected"], 40.0)
        self.assertAlmostEqual(m["legit_money_blocked"], 0.0)

    def test_perfect_scores(self):
        y = np.array([0, 0, 1, 1])
        scores = np.array([0.1, 0.2, 0.8, 0.9])
        m = evaluate_scores(y, scores, threshold=0.5)
        self.assertAlmostEqual(m["pr_auc"], 1.0)
        self.assertAlmostEqual(m["precision"], 1.0)
        self.assertAlmostEqual(m["recall"], 1.0)
        self.assertAlmostEqual(recall_at_precision(y, scores, 0.9), 1.0)

    def test_recall_at_precision_impossible_returns_zero(self):
        y = np.array([0, 1])
        scores = np.array([0.9, 0.1])  # el positivo nunca rankea primero
        self.assertEqual(recall_at_precision(y, scores, 0.99), 0.0)


class TestTemporalSplitAndWalkForward(unittest.TestCase):
    def _df(self, n: int = 1000) -> pd.DataFrame:
        ts = pd.Timestamp("2025-01-01") + pd.to_timedelta(np.arange(n) * 1.0, unit="h")
        return pd.DataFrame(
            {
                "transaction_id": [f"TX{i:07d}" for i in range(n)],
                "timestamp": ts,
                "amount": np.full(n, 10.0),
                "fraud_label": (np.arange(n) % 100 == 0).astype(int),
            }
        )

    def test_temporal_split_sizes_and_order(self):
        df = self._df().sample(frac=1.0, random_state=1)  # desordenado a propósito
        train, val, test = temporal_split(df)
        self.assertEqual((len(train), len(val), len(test)), (700, 150, 150))
        self.assertLess(train["timestamp"].max(), val["timestamp"].min())
        self.assertLess(val["timestamp"].max(), test["timestamp"].min())

    def test_walk_forward_expanding_no_future_in_train(self):
        df = self._df(1000)
        folds = walk_forward_folds(df, initial_train_frac=0.5, n_folds=5)
        self.assertEqual(len(folds), 5)
        sizes = [len(tr) for tr, _ in folds]
        self.assertEqual(sizes, sorted(sizes))  # expansiva: train nunca achica
        for train, test in folds:
            self.assertLess(train["timestamp"].max(), test["timestamp"].min())
            self.assertEqual(len(test), 100)

    def test_rule_zero_score_is_amount_ratio(self):
        df = pd.DataFrame(
            {"amount": [100.0, 50.0], "avg_amount_30d": [25.0, 50.0]}
        )
        self.assertEqual(rule_zero_scores(df).tolist(), [4.0, 1.0])


if __name__ == "__main__":
    unittest.main()
