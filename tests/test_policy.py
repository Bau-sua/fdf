import unittest

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from src.evaluate import threshold_curve
from src.policy import (
    CostModel,
    DecisionPolicy,
    apply_policy,
    choose_zones,
    fit_calibrator,
    simulate,
)


def _frame(n=200, seed=0):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.1).astype(int)
    scores = np.where(y == 1, rng.uniform(0.6, 1.0, n), rng.uniform(0.0, 0.4, n))
    amounts = rng.uniform(50, 150, n)
    return y, scores, amounts


class TestThresholdCurve(unittest.TestCase):
    def test_curve_columns_and_monotonic_recall(self):
        y, scores, amounts = _frame()
        curve = threshold_curve(y, scores, amounts, CostModel(), thresholds=[0.1, 0.5, 0.9])
        self.assertEqual(len(curve), 3)
        for col in ["threshold", "precision", "recall", "total_cost", "review_share"]:
            self.assertIn(col, curve.columns)
        recalls = curve["recall"].tolist()
        self.assertEqual(recalls, sorted(recalls, reverse=True))


class TestZonesAndCosts(unittest.TestCase):
    def test_choose_zones_respects_capacity_and_order(self):
        y, scores, amounts = _frame(2000, seed=1)
        policy, cost = choose_zones(
            y, scores, amounts, CostModel(review_cost=2.0), review_capacity=0.03
        )
        self.assertLess(policy.t_low, policy.t_high)
        decisions = apply_policy(
            pd.DataFrame(
                {
                    "amount": amounts,
                    "available_balance_before": amounts * 10,
                    "transactions_last_1h": np.zeros(len(y), dtype=int),
                    "failed_attempts_last_24h": np.zeros(len(y), dtype=int),
                }
            ),
            scores,
            policy,
        )
        self.assertLessEqual(float((decisions == "review").mean()), 0.03 + 1e-9)
        self.assertGreaterEqual(cost, 0)

    def test_hard_rules_override_zones(self):
        policy = DecisionPolicy(t_low=0.05, t_high=0.8, costs=CostModel())
        df = pd.DataFrame(
            {
                "amount": [90.0, 100.0, 100.0, 10.0],
                "available_balance_before": [100.0, 1000.0, 1000.0, 1000.0],
                "transactions_last_1h": [0, 0, 0, 0],
                "failed_attempts_last_24h": [0, 6, 0, 0],
            }
        )
        scores = np.array([0.01, 0.01, 0.9, 0.5])
        decisions = apply_policy(df, scores, policy)
        # ratio alto solo NO bloquea: en pick precision 3% (regla rechazada con evidencia)
        self.assertEqual(decisions[0], "approve")
        # intentos fallidos ≥5 escala aprobar -> revisar (precision 64% en pick)
        self.assertEqual(decisions[1], "review")
        # score alto ya bloquea; la regla no degrada
        self.assertEqual(decisions[2], "block")
        # zona media sin reglas -> revisar
        self.assertEqual(decisions[3], "review")


class TestCalibrationAndSimulation(unittest.TestCase):
    def test_fit_calibrator_returns_valid_probabilities(self):
        rng = np.random.default_rng(2)
        X = rng.normal(size=(600, 3))
        y = (X[:, 0] + rng.normal(size=600) > 0).astype(int)
        base = LogisticRegression(max_iter=200).fit(X[:300], y[:300])
        calibrated, method = fit_calibrator(base, X[300:450], y[300:450], X[450:], y[450:])
        self.assertIn(method, {"sigmoid", "isotonic"})
        probs = calibrated.predict_proba(X[450:])[:, 1]
        self.assertTrue(((probs >= 0.0) & (probs <= 1.0)).all())

    def test_simulate_counts_and_savings_vs_approve_all(self):
        y, scores, amounts = _frame(500, seed=3)
        df = pd.DataFrame(
            {
                "amount": amounts,
                "fraud_label": y,
                "available_balance_before": amounts * 10,
                "transactions_last_1h": np.zeros(len(y), dtype=int),
                "failed_attempts_last_24h": np.zeros(len(y), dtype=int),
            }
        )
        policy, _ = choose_zones(y, scores, amounts, CostModel(), review_capacity=0.05)
        result = simulate(df, scores, policy)
        self.assertEqual(result["n"], 500)
        self.assertGreaterEqual(result["fraud_money_detected"], 0.0)
        # El universo separable: el costo con politica debe ser menor que aprobar todo.
        self.assertLess(result["total_cost"], result["approve_all_cost"])
        shares = result["approve"] + result["review"] + result["block"]
        self.assertEqual(shares, 500)


if __name__ == "__main__":
    unittest.main()
