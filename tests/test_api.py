import json
import tempfile
import unittest
from pathlib import Path

import joblib
import pandas as pd
from fastapi.testclient import TestClient
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

from src.api import create_app
from src.generate import generate_transactions
from src.policy import fit_calibrator
from src.train import prepare_features


class TestApi(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        root = Path(cls._tmp.name)
        df = generate_transactions(n_rows=2500, fraud_rate=0.10, seed=31)
        X, y = prepare_features(df)
        n = len(df)
        base = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=500)),
            ]
        ).fit(X.iloc[: int(n * 0.6)], y.iloc[: int(n * 0.6)])
        calibrated, _ = fit_calibrator(
            base,
            X.iloc[int(n * 0.6) : int(n * 0.75)],
            y.iloc[int(n * 0.6) : int(n * 0.75)],
            X.iloc[int(n * 0.75) : int(n * 0.85)],
            y.iloc[int(n * 0.75) : int(n * 0.85)],
        )
        cls.model_path = root / "model.joblib"
        cls.policy_path = root / "policy.json"
        joblib.dump(calibrated, cls.model_path)
        cls.policy_path.write_text(
            json.dumps({"t_low": 0.05, "t_high": 0.8}), encoding="utf-8"
        )
        cls.row = df.iloc[100].to_dict()
        cls.row["timestamp"] = pd.Timestamp(cls.row["timestamp"]).isoformat()
        cls.row.pop("fraud_label")

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def _client(self) -> TestClient:
        app = create_app(model_path=self.model_path, policy_path=self.policy_path)
        return TestClient(app)

    def test_health_ok(self):
        client = self._client()
        resp = client.get("/health")
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(body["status"], "ok")
        self.assertIn("model_version", body)

    def test_score_contract_exact_fields(self):
        client = self._client()
        resp = client.post("/score", json=dict(self.row))
        self.assertEqual(resp.status_code, 200, resp.text)
        body = resp.json()
        self.assertEqual(set(body), {"score", "decision", "model_version"})
        self.assertGreaterEqual(body["score"], 0.0)
        self.assertLessEqual(body["score"], 1.0)
        self.assertIn(body["decision"], {"approve", "review", "block"})

    def test_history_state_grows_per_customer(self):
        app = create_app(model_path=self.model_path, policy_path=self.policy_path)
        client = TestClient(app)
        payload = dict(self.row)
        self.assertEqual(client.post("/score", json=payload).status_code, 200)
        self.assertEqual(client.post("/score", json=payload).status_code, 200)
        history = app.state.history[payload["customer_id"]]
        self.assertEqual(len(history), 2)
        health = client.get("/health").json()
        self.assertGreaterEqual(health["requests_scored"], 2)
        self.assertIn("latency_p95_ms", health)

    def test_validation_rejects_negative_amount_and_label(self):
        client = self._client()
        bad = dict(self.row)
        bad["amount"] = -5
        self.assertEqual(client.post("/score", json=bad).status_code, 422)

        bad2 = dict(self.row)
        bad2["fraud_label"] = 1
        self.assertEqual(client.post("/score", json=bad2).status_code, 422)

    def test_unknown_category_is_accepted(self):
        client = self._client()
        payload = dict(self.row)
        payload["merchant_category"] = "categoria_nueva_xyz"
        resp = client.post("/score", json=payload)
        self.assertEqual(resp.status_code, 200, resp.text)


if __name__ == "__main__":
    unittest.main()
