"""Feature engineering causal sobre el dataset crudo.

Toda feature se calcula solo con el pasado del cliente: nada de lo que
ocurra en una fila puede afectar a las filas anteriores. Ver
`aprendizaje/02-datos-sinteticos-features.md`, §5 y §7.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def compute_causal_features(transactions: pd.DataFrame) -> pd.DataFrame:
    """Devuelve una copia con features causales agregadas.

    Las filas se ordenan por (timestamp, transaction_id). Las columnas
    nuevas son: amount_log, amount_to_avg30d, amount_to_balance, hour,
    dayofweek, is_foreign, device_is_new, merchant_is_new,
    category_is_new, country_changed, hours_since_prev_txn,
    customer_past_avg_amount, customer_txn_index,
    hours_from_typical, outside_typical_hours.
    """
    df = transactions.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values(["timestamp", "transaction_id"]).reset_index(drop=True)

    out = df.copy()
    grouped = df.groupby("customer_id", sort=False)

    out["amount_log"] = np.log1p(df["amount"].clip(lower=0))
    out["amount_to_avg30d"] = np.where(
        df["avg_amount_30d"] > 0, df["amount"] / df["avg_amount_30d"], np.nan
    )
    out["amount_to_balance"] = np.where(
        df["available_balance_before"] > 0,
        df["amount"] / df["available_balance_before"],
        np.nan,
    )
    out["hour"] = df["timestamp"].dt.hour
    _dt = df["timestamp"].dt
    out["dayofweek"] = _dt.day_of_week if hasattr(_dt, "day_of_week") else _dt.dayofweek
    out["is_foreign"] = df["country"] != df["customer_home_country"]

    out["device_is_new"] = ~df.duplicated(
        subset=["customer_id", "device_id"], keep="first"
    )
    out["merchant_is_new"] = ~df.duplicated(
        subset=["customer_id", "merchant_id"], keep="first"
    )
    out["category_is_new"] = ~df.duplicated(
        subset=["customer_id", "merchant_category"], keep="first"
    )

    prev_country = grouped["country"].shift(1)
    out["country_changed"] = (df["country"] != prev_country).fillna(False)

    seconds_since_prev = grouped["timestamp"].diff().dt.total_seconds()
    out["hours_since_prev_txn"] = seconds_since_prev / 3600.0

    cum_amount = grouped["amount"].cumsum()
    txn_index = grouped.cumcount()
    out["customer_txn_index"] = txn_index
    out["customer_past_avg_amount"] = np.where(
        txn_index > 0, (cum_amount - df["amount"]) / txn_index, np.nan
    )

    # Hora típica expanding (solo pasado), vía media angular.
    angles = 2.0 * np.pi * df["timestamp"].dt.hour.to_numpy() / 24.0
    sin_series = pd.Series(np.sin(angles), index=df.index)
    cos_series = pd.Series(np.cos(angles), index=df.index)
    past_sin = sin_series.groupby(df["customer_id"], sort=False).cumsum() - sin_series
    past_cos = cos_series.groupby(df["customer_id"], sort=False).cumsum() - cos_series
    past_count = txn_index.to_numpy(dtype=float)
    with np.errstate(invalid="ignore", divide="ignore"):
        typical_angle = np.arctan2(past_sin / past_count, past_cos / past_count)
        current_angle = angles
        diff_hours = np.abs(
            (current_angle - typical_angle + np.pi) % (2 * np.pi) - np.pi
        ) * 24.0 / (2.0 * np.pi)
    enough_history = past_count >= 5
    out["hours_from_typical"] = np.where(enough_history, diff_hours, np.nan)
    out["outside_typical_hours"] = enough_history & (diff_hours > 3.0)

    return out
