"""Métricas y cortes temporales honestos (Fase 2; costos en Fase 3).

Sin accuracy como métrica principal: PR-AUC manda (ver
`aprendizaje/01-fundamentos-problema-y-metricas.md`).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve


def recall_at_precision(y_true, scores, target_precision: float) -> float:
    """Mayor recall alcanzable manteniendo precision >= target."""
    y = np.asarray(y_true)
    s = np.asarray(scores, dtype=float)
    if len(np.unique(y)) < 2:
        return float("nan")
    precision, recall, _ = precision_recall_curve(y, s)
    ok = precision >= target_precision
    return float(recall[ok].max()) if ok.any() else 0.0


def evaluate_scores(
    y_true,
    scores,
    amounts=None,
    threshold: float = 0.5,
) -> dict:
    """Métricas estadísticas y de negocio a un threshold operativo dado."""
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(scores, dtype=float)
    if len(y) != len(s):
        raise ValueError("y_true y scores deben tener la misma longitud")

    pred = s >= threshold
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall)
        else 0.0
    )

    result = {
        "threshold": float(threshold),
        "pr_auc": float(average_precision_score(y, s))
        if len(np.unique(y)) > 1
        else float("nan"),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "fp_per_1000": float(fp / len(y) * 1000) if len(y) else float("nan"),
        "recall_at_precision_80": recall_at_precision(y, s, 0.80),
        "recall_at_precision_90": recall_at_precision(y, s, 0.90),
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }

    if amounts is not None:
        amt = np.asarray(amounts, dtype=float)
        result["fraud_money_detected"] = float(amt[(pred == 1) & (y == 1)].sum())
        result["legit_money_blocked"] = float(amt[(pred == 1) & (y == 0)].sum())
        result["fraud_money_missed"] = float(amt[(pred == 0) & (y == 1)].sum())
    return result


def threshold_curve(
    y_true,
    scores,
    amounts=None,
    costs=None,
    thresholds=None,
) -> pd.DataFrame:
    """Curva binaria costo-vs-threshold (sin zona de revisión).

    `costs` es duck-typed: se leen fraud_missed_frac, chargeback_fee y
    fp_blocked_frac si existen (ver CostModel en src.policy).
    """
    fraud_frac = float(getattr(costs, "fraud_missed_frac", 1.0))
    fee = float(getattr(costs, "chargeback_fee", 15.0))
    fp_frac = float(getattr(costs, "fp_blocked_frac", 0.10))
    if thresholds is None:
        thresholds = np.round(np.arange(0.01, 1.0, 0.01), 2)

    y = np.asarray(y_true, dtype=int)
    s = np.asarray(scores, dtype=float)
    amt = np.asarray(amounts, dtype=float) if amounts is not None else np.ones(len(y))

    rows = []
    for t in thresholds:
        metrics = evaluate_scores(y, s, amounts=amt, threshold=float(t))
        total_cost = (
            metrics["fraud_money_missed"] * fraud_frac
            + metrics["fn"] * fee
            + metrics["legit_money_blocked"] * fp_frac
        )
        rows.append(
            {
                "threshold": float(t),
                "precision": metrics["precision"],
                "recall": metrics["recall"],
                "f1": metrics["f1"],
                "fp_per_1000": metrics["fp_per_1000"],
                "fraud_money_detected": metrics["fraud_money_detected"],
                "legit_money_blocked": metrics["legit_money_blocked"],
                "fraud_money_missed": metrics["fraud_money_missed"],
                "total_cost": float(total_cost),
                "review_share": 0.0,
            }
        )
    return pd.DataFrame(rows)


def _sorted_reset(df: pd.DataFrame) -> pd.DataFrame:
    sort_cols = ["timestamp"]
    if "transaction_id" in df.columns:
        sort_cols.append("transaction_id")
    return df.sort_values(sort_cols, kind="mergesort").reset_index(drop=True)


def temporal_split(
    df: pd.DataFrame, train_frac: float = 0.70, val_frac: float = 0.15
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Corte temporal 70/15/15 por posición (el índice preserva la posición)."""
    if train_frac + val_frac >= 1.0:
        raise ValueError("train_frac + val_frac debe ser < 1")
    ordered = _sorted_reset(df)
    n = len(ordered)
    n_train = int(n * train_frac)
    n_val = int(n * val_frac)
    return (
        ordered.iloc[:n_train],
        ordered.iloc[n_train : n_train + n_val],
        ordered.iloc[n_train + n_val :],
    )


def walk_forward_folds(
    df: pd.DataFrame, initial_train_frac: float = 0.55, n_folds: int = 5
) -> list[tuple[pd.DataFrame, pd.DataFrame]]:
    """Ventana expansiva: train crece, test es siempre el período siguiente."""
    if not 0.0 < initial_train_frac < 1.0:
        raise ValueError("initial_train_frac debe estar en (0, 1)")
    ordered = _sorted_reset(df)
    n = len(ordered)
    start = int(n * initial_train_frac)
    remaining = n - start
    if remaining < n_folds:
        raise ValueError("no hay filas suficientes para los folds pedidos")
    chunk = remaining // n_folds

    folds = []
    for i in range(n_folds):
        train_end = start + i * chunk
        test_end = n if i == n_folds - 1 else train_end + chunk
        folds.append((ordered.iloc[:train_end], ordered.iloc[train_end:test_end]))
    return folds
