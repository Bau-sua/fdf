import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import dashboard as dash
from src.generate import generate_transactions
from src.train import prepare_features


class TestI18n(unittest.TestCase):
    def test_default_is_english_and_spanish_switch_complete(self):
        en = dash.get_texts("en")
        es = dash.get_texts("es")
        self.assertEqual(set(en), set(es))
        self.assertIn("how_to_read", en)
        self.assertIn("how_to_read", es)
        self.assertNotEqual(en["how_to_read"], es["how_to_read"])
        self.assertIn("READ", en["how_to_read"].upper())
        self.assertIn("LEER", es["how_to_read"].upper())

    def test_unknown_language_falls_back_to_english(self):
        self.assertEqual(dash.get_texts("fr"), dash.get_texts("en"))


class TestDashboardLogic(unittest.TestCase):
    def _df(self) -> pd.DataFrame:
        ts = pd.to_datetime(
            ["2025-01-01 09:00", "2025-01-01 10:00", "2025-01-02 09:00", "2025-01-02 11:00"]
        )
        return pd.DataFrame(
            {
                "timestamp": ts,
                "amount": [100.0, 100.0, 100.0, 100.0],
                "fraud_label": [0, 1, 0, 1],
                "available_balance_before": [1000.0] * 4,
                "transactions_last_1h": [0, 0, 0, 0],
                "failed_attempts_last_24h": [0, 0, 0, 0],
            }
        )

    def test_daily_summary_counts_decisions_per_day(self):
        df = self._df()
        decisions = np.array(["approve", "block", "review", "approve"])
        out = dash.daily_summary(df, decisions)
        self.assertEqual(len(out), 2)
        self.assertEqual(int(out.loc["2025-01-01", "block"]), 1)
        self.assertEqual(int(out.loc["2025-01-02", "review"]), 1)

    def test_kpi_summary_uses_policy_simulation(self):
        df = self._df()
        scores = np.array([0.01, 0.9, 0.5, 0.01])
        kpi = dash.kpi_summary(df, scores, t_low=0.05, t_high=0.8)
        self.assertEqual(kpi["block"], 1)
        self.assertEqual(kpi["review"], 1)
        self.assertEqual(kpi["approve"], 2)
        # solo el fraude con score 0,9 (bloqueado) se detecta; el de 0,01 se aprueba
        self.assertAlmostEqual(kpi["fraud_money_detected"], 100.0)


class TestPrepareScored(unittest.TestCase):
    def test_scores_only_test_segment(self):
        train_df = generate_transactions(n_rows=2000, fraud_rate=0.1, seed=41)
        X, y = prepare_features(train_df)
        model = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=300)),
            ]
        ).fit(X, y)

        scored = dash.prepare_scored(
            train_df.iloc[:1000].copy(), model, test_start_frac=0.8
        )
        self.assertEqual(len(scored), 200)
        self.assertTrue(((scored["score"] >= 0.0) & (scored["score"] <= 1.0)).all())


class TestLoadScoredData(unittest.TestCase):
    def test_prefers_versioned_asset_over_generated_files(self):
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            asset = Path(tmp) / "demo_scores.csv"
            pd.DataFrame(
                {
                    "timestamp": ["2025-06-01 09:00:00"],
                    "amount": [100.0],
                    "fraud_label": [0],
                    "available_balance_before": [1000.0],
                    "transactions_last_1h": [0],
                    "failed_attempts_last_24h": [0],
                    "score": [0.42],
                }
            ).to_csv(asset, index=False)
            out = dash.load_scored_data(
                asset_path=asset,
                data_path=Path(tmp) / "nope.csv",
                model_path=Path(tmp) / "nope.joblib",
            )
        self.assertEqual(len(out), 1)
        self.assertAlmostEqual(float(out.iloc[0]["score"]), 0.42)


class TestDarkThemeConfig(unittest.TestCase):
    def test_streamlit_config_defaults_to_dark(self):
        config = Path(".streamlit/config.toml")
        self.assertTrue(config.exists())
        self.assertIn('base = "dark"', config.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
