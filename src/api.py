"""API de scoring en tiempo real (Fase 4).

Contrato:
    POST /score   -> {"score": float, "decision": str, "model_version": str}
    GET  /health  -> estado, versión y latencia p95 registrada

La API sirve un artefacto ya entrenado y calibrado (Fase 3); no entrena.
Las features causales del cliente (dispositivo nuevo, hora típica,
tiempo desde la operación anterior...) se calculan desde el estado en
memoria de requests previas del mismo cliente. En un sistema real ese
estado lo provee la plataforma/feature store (ver
`aprendizaje/05-api-tiempo-real.md`); acá es un MVP en memoria, acotado
a las últimas 500 operaciones por cliente y que se pierde al reiniciar.
"""

from __future__ import annotations

import argparse
import json
import time
import uuid
from dataclasses import fields
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field

from src.features import compute_causal_features
from src.policy import CostModel, DecisionPolicy, apply_policy
from src.train import prepare_features

MODEL_VERSION = "xgb-1.0.0"
_MAX_HISTORY_PER_CUSTOMER = 500


class ScoreRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    transaction_id: str | None = None
    customer_id: str = Field(min_length=1)
    timestamp: datetime
    amount: float = Field(gt=0)
    merchant_id: str = Field(min_length=1)
    merchant_category: str = Field(min_length=1)
    payment_method: str = Field(min_length=1)
    country: str = Field(min_length=1)
    device_id: str = Field(min_length=1)
    ip_address: str = Field(min_length=1)
    account_age_days: int = Field(ge=0)
    transactions_last_1h: int = Field(ge=0)
    avg_amount_30d: float = Field(ge=0)
    customer_home_country: str = Field(min_length=1)
    channel: str = Field(min_length=1)
    failed_attempts_last_24h: int = Field(ge=0)
    available_balance_before: float = Field(ge=0)


class ScoreResponse(BaseModel):
    score: float
    decision: str
    model_version: str


def _feature_row(records: list[dict], current_id: str) -> pd.DataFrame:
    """Fila de features de la operación actual usando solo pasado + actual."""
    frame = pd.DataFrame(records)
    feats = compute_causal_features(frame)
    X, _ = prepare_features(frame)
    positions = feats["transaction_id"].tolist()
    pos = positions.index(current_id)
    return X.iloc[[pos]]


def _dummy_record(record_id: str) -> dict:
    return {
        "transaction_id": record_id,
        "customer_id": "__dummy__",
        "timestamp": pd.Timestamp("2025-01-01T00:00:00"),
        "amount": 1.0,
        "merchant_id": "__dummy__",
        "merchant_category": "__dummy__",
        "payment_method": "__dummy__",
        "country": "__dummy__",
        "device_id": "__dummy__",
        "ip_address": "__dummy__",
        "account_age_days": 1,
        "transactions_last_1h": 0,
        "avg_amount_30d": 1.0,
        "customer_home_country": "__dummy__",
        "channel": "__dummy__",
        "failed_attempts_last_24h": 0,
        "available_balance_before": 10.0,
        "fraud_label": 0,
    }


def create_app(
    model_path: Path = Path("models/xgboost_calibrated.joblib"),
    policy_path: Path = Path("models/policy.json"),
) -> FastAPI:
    if not Path(model_path).exists():
        raise FileNotFoundError(f"modelo no encontrado: {model_path}")
    if not Path(policy_path).exists():
        raise FileNotFoundError(f"política no encontrada: {policy_path}")

    model = joblib.load(model_path)
    with open(policy_path, encoding="utf-8") as fh:
        policy_data = json.load(fh)

    cost_fields = {f.name for f in fields(CostModel)}
    costs = CostModel(
        **{k: v for k, v in policy_data.get("costs", {}).items() if k in cost_fields}
    )
    policy = DecisionPolicy(
        t_low=float(policy_data["t_low"]),
        t_high=float(policy_data["t_high"]),
        costs=costs,
        review_capacity=float(policy_data.get("review_capacity", 0.03)),
        use_hard_rules=True,
    )
    model_version = str(policy_data.get("model_version", MODEL_VERSION))

    dummy_id = "__feature_schema__"
    feature_columns = list(_feature_row([_dummy_record(dummy_id)], dummy_id).columns)

    app = FastAPI(title="fdf fraud scoring")
    app.state.model = model
    app.state.policy = policy
    app.state.model_version = model_version
    app.state.feature_columns = feature_columns
    app.state.history: dict[str, list[dict]] = {}
    app.state.latencies_ms: list[float] = []
    app.state._seq = 0

    @app.get("/health")
    def health() -> dict:
        latencies = app.state.latencies_ms
        return {
            "status": "ok",
            "model_version": model_version,
            "requests_scored": len(latencies),
            "latency_p95_ms": float(np.percentile(latencies, 95))
            if latencies
            else None,
        }

    @app.get("/")
    def root() -> dict:
        return {"service": "fdf-fraud-scoring", "model_version": model_version}

    @app.post("/score", response_model=ScoreResponse)
    def score(request: ScoreRequest) -> ScoreResponse:
        started = time.perf_counter()
        current_id = f"__api_{uuid.uuid4().hex}"
        record = request.model_dump()
        record["transaction_id"] = current_id
        record["fraud_label"] = 0

        history = app.state.history.setdefault(request.customer_id, [])
        records = history + [record]
        X_row = _feature_row(records, current_id).reindex(
            columns=feature_columns, fill_value=0.0
        )
        prob = float(model.predict_proba(X_row)[0, 1])
        decision = str(
            apply_policy(pd.DataFrame([record]), np.array([prob]), policy)[0]
        )

        # Guardar en el estado causal para las próximas operaciones.
        app.state._seq += 1
        stored = dict(record)
        stored["transaction_id"] = (
            request.transaction_id or f"API-{app.state._seq:07d}"
        )
        history.append(stored)
        if len(history) > _MAX_HISTORY_PER_CUSTOMER:
            del history[: len(history) - _MAX_HISTORY_PER_CUSTOMER]

        elapsed_ms = (time.perf_counter() - started) * 1000.0
        app.state.latencies_ms.append(elapsed_ms)
        return ScoreResponse(
            score=prob, decision=decision, model_version=model_version
        )

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="API de scoring (Fase 4)")
    parser.add_argument("--model", type=Path, default=Path("models/xgboost_calibrated.joblib"))
    parser.add_argument("--policy", type=Path, default=Path("models/policy.json"))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    import uvicorn

    app = create_app(model_path=args.model, policy_path=args.policy)
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
