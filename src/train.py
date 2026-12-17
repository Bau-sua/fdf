"""Entrenamiento y comparación de modelos (Fase 2).

Mismo split temporal y mismas features para todos los modelos. Ver
`aprendizaje/03-modelos.md` (modelos) y
`aprendizaje/04-evaluacion-costos-y-batch.md` (walk-forward).

Uso:
    py -m src.train --data data/transactions.csv
    py -m src.train --data data/transactions.csv --limit-rows 20000 --no-walk-forward
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from src.evaluate import evaluate_scores, temporal_split, walk_forward_folds
from src.features import compute_causal_features
from src.generate import CATEGORY_NAMES, COUNTRIES

NUMERIC_FEATURES = [
    "amount",
    "account_age_days",
    "transactions_last_1h",
    "avg_amount_30d",
    "failed_attempts_last_24h",
    "available_balance_before",
    "amount_log",
    "amount_to_avg30d",
    "amount_to_balance",
    "hour",
    "dayofweek",
    "customer_past_avg_amount",
    "hours_since_prev_txn",
    "customer_txn_index",
    "hours_from_typical",
]

BOOL_FEATURES = [
    "is_foreign",
    "device_is_new",
    "merchant_is_new",
    "category_is_new",
    "country_changed",
    "outside_typical_hours",
]

CATEGORICAL_FEATURES: dict[str, list[str]] = {
    "merchant_category": CATEGORY_NAMES,
    "payment_method": ["card", "debit", "transfer", "wallet"],
    "country": COUNTRIES,
    "customer_home_country": COUNTRIES,
    "channel": ["online", "in-store", "atm", "mpos"],
}

SUPERVISED = ("logistic_regression", "random_forest", "xgboost")
OPERATING_THRESHOLDS = {
    "rule_zero": 3.0,
    "logistic_regression": 0.5,
    "random_forest": 0.5,
    "xgboost": 0.5,
    "isolation_forest": 0.0,
}


def prepare_features(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Features causales + one-hot de vocabulario fijo. Sin IDs ni label."""
    feats = compute_causal_features(df)
    X = pd.DataFrame(index=feats.index)
    for col in NUMERIC_FEATURES:
        X[col] = feats[col].astype(float)
    for col in BOOL_FEATURES:
        X[col] = feats[col].astype(float)
    for col, vocab in CATEGORICAL_FEATURES.items():
        values = feats[col].to_numpy()
        for level in vocab:
            X[f"{col}_{level}"] = (values == level).astype(float)
    y = feats["fraud_label"].astype(int).reset_index(drop=True)
    X = X.reset_index(drop=True)
    return X, y


def rule_zero_scores(df: pd.DataFrame) -> np.ndarray:
    """Modelo cero: ratio monto / promedio habitual del cliente."""
    avg = df["avg_amount_30d"].astype(float)
    ratio = df["amount"].astype(float) / avg.where(avg > 0)
    return ratio.fillna(0.0).to_numpy(dtype=float)


def _imputer() -> SimpleImputer:
    return SimpleImputer(strategy="median")


def build_models(random_state: int = 42) -> dict:
    """Estimadores supervisados sin ajustar (el ratio de clases va en train)."""
    logistic = Pipeline(
        [
            ("imputer", _imputer()),
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    max_iter=1000, class_weight="balanced", random_state=random_state
                ),
            ),
        ]
    )
    forest = Pipeline(
        [
            ("imputer", _imputer()),
            (
                "clf",
                RandomForestClassifier(
                    n_estimators=160,
                    min_samples_leaf=2,
                    class_weight="balanced_subsample",
                    n_jobs=-1,
                    random_state=random_state,
                ),
            ),
        ]
    )
    xgboost = Pipeline(
        [
            # Sin imputer: XGBoost maneja NaN nativamente y el Pipeline
            # rompería los nombres de feature del eval_set de parada temprana.
            (
                "xgboost",
                XGBClassifier(
                    n_estimators=600,
                    learning_rate=0.05,
                    max_depth=6,
                    subsample=0.85,
                    colsample_bytree=0.85,
                    reg_lambda=1.0,
                    tree_method="hist",
                    eval_metric="aucpr",
                    early_stopping_rounds=50,
                    n_jobs=-1,
                    random_state=random_state,
                ),
            ),
        ]
    )
    return {
        "logistic_regression": logistic,
        "random_forest": forest,
        "xgboost": xgboost,
    }


def _isolation_model(contamination: float, random_state: int = 42) -> Pipeline:
    return Pipeline(
        [
            ("imputer", _imputer()),
            (
                "iso",
                IsolationForest(
                    n_estimators=200,
                    contamination=contamination,
                    n_jobs=-1,
                    random_state=random_state,
                ),
            ),
        ]
    )


def predict_scores(model_name: str, model, X: pd.DataFrame) -> np.ndarray:
    if model_name == "isolation_forest":
        return -model.decision_function(X)
    return model.predict_proba(X)[:, 1]


def train_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    model_names: tuple[str, ...] | None = None,
    include_isolation: bool = True,
    random_state: int = 42,
) -> tuple[dict, dict[str, np.ndarray]]:
    """Ajusta los modelos y devuelve (modelos, scores en X_val).

    XGBoost usa X_val solo para parada temprana. Isolation Forest no
    consume etiquetas: se ajusta sobre X_train sin y.
    """
    wanted = list(model_names) if model_names else list(SUPERVISED)
    candidates = build_models(random_state=random_state)
    models: dict = {}
    scores: dict[str, np.ndarray] = {}

    pos = int((y_train == 1).sum())
    neg = int((y_train == 0).sum())
    scale_pos_weight = neg / pos if pos else 1.0

    for name in wanted:
        model = candidates[name]
        if name == "xgboost":
            model.set_params(xgboost__scale_pos_weight=scale_pos_weight)
            model.fit(
                X_train,
                y_train,
                xgboost__eval_set=[(X_val, y_val)],
                xgboost__verbose=False,
            )
        else:
            model.fit(X_train, y_train)
        models[name] = model
        scores[name] = predict_scores(name, model, X_val)

    if include_isolation:
        contamination = float(np.clip(y_train.mean(), 0.0005, 0.2))
        iso = _isolation_model(contamination, random_state=random_state)
        iso.fit(X_train)
        models["isolation_forest"] = iso
        scores["isolation_forest"] = predict_scores(
            "isolation_forest", iso, X_val
        )

    return models, scores


def _latency_ms_per_1000(model_name: str, model, X_sample: pd.DataFrame) -> float:
    if len(X_sample) == 0:
        return float("nan")
    reps = 3
    start = time.perf_counter()
    for _ in range(reps):
        predict_scores(model_name, model, X_sample)
    elapsed = time.perf_counter() - start
    return elapsed / reps / len(X_sample) * 1000 * 1000.0


def _rows_for_split(
    split_name: str,
    models: dict,
    scores: dict[str, np.ndarray],
    y: pd.Series,
    amounts: np.ndarray,
    raw_for_rule: pd.DataFrame,
    X_for_latency: pd.DataFrame,
) -> list[dict]:
    rows = []
    all_scores = dict(scores)
    all_scores["rule_zero"] = rule_zero_scores(raw_for_rule)
    for name, s in all_scores.items():
        metrics = evaluate_scores(
            np.asarray(y),
            np.asarray(s),
            amounts=amounts,
            threshold=OPERATING_THRESHOLDS[name],
        )
        row = {"split": split_name, "model": name, **metrics}
        if name in models:
            row["latency_ms_per_1000"] = _latency_ms_per_1000(
                name, models[name], X_for_latency
            )
        else:
            row["latency_ms_per_1000"] = 0.0
        rows.append(row)
    return rows


def run_comparison(
    df: pd.DataFrame,
    results_dir: Path = Path("data/results"),
    models_dir: Path = Path("models"),
    n_walk_forward: int = 4,
    random_state: int = 42,
) -> dict:
    """Comparación Fase 2 completa. Devuelve el metadata del ganador."""
    df = df.sort_values(["timestamp", "transaction_id"]).reset_index(drop=True)
    X, y = prepare_features(df)
    amounts = df["amount"].to_numpy(dtype=float)

    train_df, val_df, test_df = temporal_split(df)
    tr_idx = train_df.index.to_numpy()
    va_idx = val_df.index.to_numpy()
    te_idx = test_df.index.to_numpy()

    print(f"split temporal: train={len(tr_idx)} val={len(va_idx)} test={len(te_idx)}")
    models, val_scores = train_models(
        X.iloc[tr_idx], y.iloc[tr_idx], X.iloc[va_idx], y.iloc[va_idx],
        random_state=random_state,
    )
    test_scores = {
        name: predict_scores(name, model, X.iloc[te_idx])
        for name, model in models.items()
    }

    sample = X.iloc[va_idx[:5000]]
    val_rows = _rows_for_split(
        "validation", models, val_scores, y.iloc[va_idx],
        amounts[va_idx], df.iloc[va_idx], sample,
    )
    test_rows = _rows_for_split(
        "test", models, test_scores, y.iloc[te_idx],
        amounts[te_idx], df.iloc[te_idx], sample,
    )
    val_table = pd.DataFrame(val_rows)
    test_table = pd.DataFrame(test_rows)

    wf_rows: list[dict] = []
    if n_walk_forward > 0:
        folds = walk_forward_folds(df, initial_train_frac=0.55, n_folds=n_walk_forward)
        for fold_no, (fold_train, fold_test) in enumerate(folds, start=1):
            f_tr = fold_train.index.to_numpy()
            f_te = fold_test.index.to_numpy()
            inner_cut = int(len(f_tr) * 0.85)
            inner_tr, inner_val = f_tr[:inner_cut], f_tr[inner_cut:]
            fold_models, _ = train_models(
                X.iloc[inner_tr], y.iloc[inner_tr],
                X.iloc[inner_val], y.iloc[inner_val],
                random_state=random_state,
            )
            fold_scores = {
                name: predict_scores(name, model, X.iloc[f_te])
                for name, model in fold_models.items()
            }
            fold_scores["rule_zero"] = rule_zero_scores(df.iloc[f_te])
            for name, s in fold_scores.items():
                metrics = evaluate_scores(
                    np.asarray(y.iloc[f_te]), np.asarray(s),
                    amounts=amounts[f_te],
                    threshold=OPERATING_THRESHOLDS[name],
                )
                wf_rows.append({"fold": fold_no, "model": name, **metrics})
            print(f"walk-forward fold {fold_no}/{n_walk_forward} ok")
    wf_table = pd.DataFrame(wf_rows)

    supervised_val = val_table[val_table["model"].isin(SUPERVISED)]
    winner = str(supervised_val.loc[supervised_val["pr_auc"].idxmax(), "model"])

    results_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)
    val_table.to_csv(results_dir / "model_comparison_validation.csv", index=False)
    test_table.to_csv(results_dir / "model_comparison_test.csv", index=False)
    if not wf_table.empty:
        wf_table.to_csv(results_dir / "walk_forward.csv", index=False)

    for name, model in models.items():
        joblib.dump(model, models_dir / f"{name}.joblib")

    metadata = {
        "chosen_model": winner,
        "selection_metric": "pr_auc en validación temporal",
        "operating_thresholds": OPERATING_THRESHOLDS,
        "feature_columns": list(X.columns),
        "validation_pr_auc": {
            str(r.model): float(r.pr_auc) for r in val_table.itertuples()
        },
        "test_pr_auc": {
            str(r.model): float(r.pr_auc) for r in test_table.itertuples()
        },
    }
    with open(models_dir / "metadata.json", "w", encoding="utf-8") as fh:
        json.dump(metadata, fh, indent=2, ensure_ascii=False)

    print("\n== validación temporal (selección) ==")
    print(val_table.sort_values("pr_auc", ascending=False).to_string(index=False))
    print("\n== test final (una sola vez, sin tunear) ==")
    print(test_table.sort_values("pr_auc", ascending=False).to_string(index=False))
    if not wf_table.empty:
        print("\n== walk-forward: PR-AUC medio ± desvío ==")
        agg = wf_table.groupby("model")["pr_auc"].agg(["mean", "std", "count"])
        print(agg.sort_values("mean", ascending=False).round(4).to_string())
    print(f"\nganador por PR-AUC en validación: {winner}")
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="Comparación de modelos (Fase 2)")
    parser.add_argument("--data", type=Path, default=Path("data/transactions.csv"))
    parser.add_argument("--results-dir", type=Path, default=Path("data/results"))
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    parser.add_argument("--walk-forward-folds", type=int, default=4)
    parser.add_argument("--no-walk-forward", action="store_true")
    parser.add_argument("--limit-rows", type=int, default=0)
    args = parser.parse_args()

    df = pd.read_csv(args.data, parse_dates=["timestamp"])
    if args.limit_rows:
        df = df.head(args.limit_rows).copy()
    run_comparison(
        df,
        results_dir=args.results_dir,
        models_dir=args.models_dir,
        n_walk_forward=0 if args.no_walk_forward else args.walk_forward_folds,
    )


if __name__ == "__main__":
    main()
