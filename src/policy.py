"""Política de decisión de negocio (Fase 3).

Calibración temporal del score, curva de costo, zonas
aprobar/revisar/bloquear con tope de capacidad, reglas duras y
simulación. Ver `aprendizaje/04-evaluacion-costos-y-batch.md`.

Uso:
    py -m src.policy --data data/transactions.csv
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from sklearn.metrics import log_loss

from src.evaluate import threshold_curve
from src.train import prepare_features, train_models


@dataclass(frozen=True)
class CostModel:
    """Costos en unidades monetarias abstractas (decisión rev. 2)."""

    fraud_missed_frac: float = 1.0  # perder el 100% del monto (+ fee)
    chargeback_fee: float = 15.0  # fee fijo por fraude no detectado
    fp_blocked_frac: float = 0.10  # bloquear un legítimo cuesta 10% del monto
    review_cost: float = 2.0  # costo fijo por caso revisado


@dataclass(frozen=True)
class DecisionPolicy:
    t_low: float
    t_high: float
    costs: CostModel = CostModel()
    review_capacity: float = 0.03
    use_hard_rules: bool = True

    def __post_init__(self) -> None:
        if not 0.0 <= self.t_low < self.t_high <= 1.0:
            raise ValueError("se requiere 0 <= t_low < t_high <= 1")


def zone_total_cost(y, scores, amounts, policy: DecisionPolicy) -> float:
    """Costo total esperado de una política de zonas (sin reglas duras)."""
    yv = np.asarray(y, dtype=int)
    p = np.asarray(scores, dtype=float)
    amt = np.asarray(amounts, dtype=float)
    approve = p < policy.t_low
    block = p >= policy.t_high
    review = ~(approve | block)
    c = policy.costs
    missed = amt[approve & (yv == 1)].sum() * c.fraud_missed_frac
    missed += float(((yv == 1) & approve).sum()) * c.chargeback_fee
    blocked_legit = amt[(yv == 0) & block].sum() * c.fp_blocked_frac
    return float(missed + blocked_legit + review.sum() * c.review_cost)


def choose_zones(
    y,
    scores,
    amounts,
    costs: CostModel | None = None,
    review_capacity: float = 0.03,
) -> tuple[DecisionPolicy, float]:
    """Busca (t_low, t_high) de mínimo costo respetando el tope de revisión."""
    costs = costs or CostModel()
    yv = np.asarray(y, dtype=int)
    p = np.asarray(scores, dtype=float)
    amt = np.asarray(amounts, dtype=float)

    fixed = [0.01, 0.02, 0.03, 0.05, 0.08, 0.10, 0.15, 0.20, 0.30,
             0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 0.95]
    quantiles = np.quantile(p, np.linspace(0.50, 0.999, 40)).tolist()
    candidates = sorted({round(float(min(max(x, 0.001), 0.999)), 6)
                         for x in fixed + quantiles})

    best: tuple[float, DecisionPolicy] | None = None
    fallback: tuple[float, float, DecisionPolicy] | None = None
    for t_low in candidates:
        for t_high in candidates:
            if t_high <= t_low:
                continue
            policy = DecisionPolicy(t_low, t_high, costs, review_capacity)
            review_share = float(((p >= t_low) & (p < t_high)).mean())
            cost = zone_total_cost(yv, p, amt, policy)
            if fallback is None or (review_share, cost) < (fallback[0], fallback[1]):
                fallback = (review_share, cost, policy)
            if review_share <= review_capacity and (best is None or cost < best[0]):
                best = (cost, policy)

    if best is not None:
        return best[1], best[0]
    assert fallback is not None
    return fallback[2], fallback[1]


def _col(df: pd.DataFrame, name: str, default: float = 0.0) -> np.ndarray:
    if name in df.columns:
        return pd.to_numeric(df[name], errors="coerce").fillna(default).to_numpy(dtype=float)
    return np.full(len(df), default)


def apply_policy(
    df: pd.DataFrame, scores, policy: DecisionPolicy
) -> np.ndarray:
    """Decision por zonas + capa de reglas duras (a pedido de la Fase 3)."""
    p = np.asarray(scores, dtype=float)
    decisions = np.full(len(p), "review", dtype=object)
    decisions[p < policy.t_low] = "approve"
    decisions[p >= policy.t_high] = "block"

    if policy.use_hard_rules:
        # Nota (Fase 3, evidencia en segmento pick): bloquear por ratio
        # monto/saldo >= 0.8 dio precision 3% (muchos legitimos gastan gran
        # parte del saldo); la regla dura de bloqueo fue rechazada. Solo se
        # escala a revision ante velocity / intentos fallidos extremos.
        escalate = (_col(df, "transactions_last_1h") >= 5) | (
            _col(df, "failed_attempts_last_24h") >= 5
        )
        decisions[escalate & (decisions == "approve")] = "review"
    return decisions


def simulate(df: pd.DataFrame, scores, policy: DecisionPolicy) -> dict:
    """Corrida completa de la política; la revisión se asume resolutiva."""
    y = df["fraud_label"].to_numpy(dtype=int)
    amt = df["amount"].to_numpy(dtype=float)
    decisions = apply_policy(df, scores, policy)
    c = policy.costs

    approve = decisions == "approve"
    review = decisions == "review"
    block = decisions == "block"
    fraud = y == 1
    legit = y == 0

    missed_cost = (
        amt[approve & fraud].sum() * c.fraud_missed_frac
        + float((approve & fraud).sum()) * c.chargeback_fee
    )
    fp_cost = amt[block & legit].sum() * c.fp_blocked_frac
    review_cost_total = float(review.sum()) * c.review_cost
    total_cost = float(missed_cost + fp_cost + review_cost_total)

    approve_all_cost = float(amt[fraud].sum() * c.fraud_missed_frac
                             + fraud.sum() * c.chargeback_fee)

    return {
        "n": int(len(y)),
        "approve": int(approve.sum()),
        "review": int(review.sum()),
        "block": int(block.sum()),
        "review_share": float(review.mean()) if len(y) else 0.0,
        "fraud_detected_blocked": float(amt[block & fraud].sum()),
        "fraud_detected_review": float(amt[review & fraud].sum()),
        "fraud_money_detected": float(amt[(block | review) & fraud].sum()),
        "fraud_money_missed": float(amt[approve & fraud].sum()),
        "legit_money_blocked": float(amt[block & legit].sum()),
        "legit_money_reviewed": float(amt[review & legit].sum()),
        "fp_blocked_per_1000": float((block & legit).sum() / len(y) * 1000)
        if len(y) else 0.0,
        "total_cost": total_cost,
        "approve_all_cost": approve_all_cost,
        "savings_vs_approve_all": float(approve_all_cost - total_cost),
    }


def fit_calibrator(base_model, X_cal, y_cal, X_pick, y_pick):
    """Elige sigmoid vs isotonic por log-loss en el tramo pick (temporal)."""
    best = None
    for method in ("sigmoid", "isotonic"):
        calibrated = CalibratedClassifierCV(
            FrozenEstimator(base_model), method=method
        )
        calibrated.fit(X_cal, y_cal)
        try:
            probs = calibrated.predict_proba(X_pick)[:, 1]
            score = float(log_loss(np.asarray(y_pick), probs, labels=[0, 1]))
        except Exception:
            score = float("inf")
        if best is None or score < best[0]:
            best = (score, calibrated, method)
    assert best is not None
    return best[1], best[2]


def _segment_bounds(n: int) -> dict[str, slice]:
    train_end = int(n * 0.70)
    cal_end = int(n * 0.775)
    pick_end = int(n * 0.85)
    return {
        "train_stop": slice(0, train_end),
        "calibration": slice(train_end, cal_end),
        "pick": slice(cal_end, pick_end),
        "test": slice(pick_end, n),
    }


def run_phase3(
    df: pd.DataFrame,
    results_dir: Path = Path("data/results"),
    models_dir: Path = Path("models"),
    random_state: int = 42,
) -> dict:
    """Calibración + zonas por costo + sensibilidad + simulación en test."""
    df = df.sort_values(["timestamp", "transaction_id"]).reset_index(drop=True)
    X, y = prepare_features(df)
    amounts = df["amount"].to_numpy(dtype=float)
    seg = _segment_bounds(len(df))

    # XGBoost fresco: early stopping dentro del segmento train (85/15 interno).
    train_slice = seg["train_stop"]
    inner_cut = int(len(df.iloc[train_slice]) * 0.85)
    idx = np.arange(len(df))
    inner_tr = idx[train_slice][:inner_cut]
    inner_stop = idx[train_slice][inner_cut:]
    models, _ = train_models(
        X.iloc[inner_tr], y.iloc[inner_tr],
        X.iloc[inner_stop], y.iloc[inner_stop],
        model_names=("xgboost",), include_isolation=False,
        random_state=random_state,
    )
    base_model = models["xgboost"]

    cal_idx = idx[seg["calibration"]]
    pick_idx = idx[seg["pick"]]
    test_idx = idx[seg["test"]]

    calibrated, method = fit_calibrator(
        base_model, X.iloc[cal_idx], y.iloc[cal_idx],
        X.iloc[pick_idx], y.iloc[pick_idx],
    )
    probs_pick = calibrated.predict_proba(X.iloc[pick_idx])[:, 1]
    probs_test = calibrated.predict_proba(X.iloc[test_idx])[:, 1]

    costs = CostModel()
    policy, zonal_cost = choose_zones(
        y.iloc[pick_idx], probs_pick, amounts[pick_idx], costs,
        review_capacity=0.03,
    )

    sensitivity_rows = []
    for fp_frac in (0.05, 0.10, 0.25):
        s_costs = replace(costs, fp_blocked_frac=fp_frac)
        s_policy, s_cost = choose_zones(
            y.iloc[pick_idx], probs_pick, amounts[pick_idx], s_costs,
            review_capacity=0.03,
        )
        review_share = float(
            ((probs_pick >= s_policy.t_low) & (probs_pick < s_policy.t_high)).mean()
        )
        sensitivity_rows.append(
            {
                "fp_blocked_frac": fp_frac,
                "t_low": s_policy.t_low,
                "t_high": s_policy.t_high,
                "total_cost_pick": s_cost,
                "review_share_pick": review_share,
            }
        )

    curve = threshold_curve(y.iloc[pick_idx], probs_pick, amounts[pick_idx], costs)
    sim_with_rules = simulate(df.iloc[test_idx], probs_test, policy)
    sim_without_rules = simulate(
        df.iloc[test_idx], probs_test, replace(policy, use_hard_rules=False)
    )

    results_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)
    curve.to_csv(results_dir / "threshold_curve.csv", index=False)
    pd.DataFrame(sensitivity_rows).to_csv(
        results_dir / "zone_sensitivity.csv", index=False
    )
    pd.DataFrame(
        [
            {"variant": "with_hard_rules", **sim_with_rules},
            {"variant": "without_hard_rules", **sim_without_rules},
        ]
    ).to_csv(results_dir / "simulation_test.csv", index=False)

    joblib.dump(calibrated, models_dir / "xgboost_calibrated.joblib")
    payload = {
        "calibration_method": method,
        "t_low": policy.t_low,
        "t_high": policy.t_high,
        "review_capacity": policy.review_capacity,
        "costs": asdict(costs),
        "pick_zone_cost": zonal_cost,
        "sensitivity": sensitivity_rows,
        "simulation_test_with_rules": sim_with_rules,
        "simulation_test_without_rules": sim_without_rules,
    }
    with open(models_dir / "policy.json", "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False)

    print(f"calibración elegida: {method}")
    print(f"zonas (pick): aprobar < {policy.t_low:.4f} | "
          f"revisar [{policy.t_low:.4f}, {policy.t_high:.4f}) | "
          f"bloquear >= {policy.t_high:.4f}")
    print("sensibilidad FP:")
    for row in sensitivity_rows:
        print(f"  FP={row['fp_blocked_frac']:.2f} -> t_low={row['t_low']:.4f} "
              f"t_high={row['t_high']:.4f} costo={row['total_cost_pick']:,.0f} "
              f"rev={row['review_share_pick']:.2%}")
    print("\nsimulación en test (con reglas duras):")
    for key, value in sim_with_rules.items():
        print(f"  {key}: {value}")
    print("\nsimulación en test (sin reglas duras):")
    for key, value in sim_without_rules.items():
        print(f"  {key}: {value}")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Política de negocio (Fase 3)")
    parser.add_argument("--data", type=Path, default=Path("data/transactions.csv"))
    parser.add_argument("--results-dir", type=Path, default=Path("data/results"))
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    args = parser.parse_args()

    df = pd.read_csv(args.data, parse_dates=["timestamp"])
    run_phase3(df, results_dir=args.results_dir, models_dir=args.models_dir)


if __name__ == "__main__":
    main()
