"""Dashboard de decisión (Fase 5). Por defecto: tema oscuro e inglés.

Correr con:  py -m streamlit run dashboard.py
Ver `aprendizaje/06-dashboard-y-produccion.md`.
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from src.policy import CostModel, DecisionPolicy, apply_policy, simulate
from src.train import prepare_features

DATA_PATH = Path("data/transactions.csv")
MODEL_PATH = Path("models/xgboost_calibrated.joblib")
POLICY_PATH = Path("models/policy.json")
# Segmento de test ya puntuado por el modelo calibrado (Fase 3), versionado
# para que el dashboard sea autónomo en servicios de deploy donde los
# artefactos generados (data/, models/) no existen.
ASSET_PATH = Path("assets/demo_scores.csv")

TEXTS: dict[str, dict[str, str]] = {
    "en": {
        "title": "Transaction Fraud Dashboard",
        "subtitle": "Offline simulation on the final test segment (last 15%). "
        "Dark theme is the default; use the switch to read it in Spanish.",
        "language_switch": "Español",
        "how_to_read": "How to read this dashboard",
        "how_to_read_body": (
            "**1 · Operation** shows volume over time and how decisions split "
            "each day. **2 · Business impact** translates the current thresholds "
            "into money: fraud stopped, legitimate money blocked, review load "
            "and total expected cost. **3 · Threshold explorer** (sidebar sliders) "
            "recomputes everything live: move the thresholds and watch the KPIs.\n\n"
            "**Zones:** low score → *approve*; middle score → *review* (an analyst "
            "resolves it in this simulation); high score → *block*. Watch the "
            "review share against the 3% capacity cap: above it, the queue is "
            "not operable. Costs assume: missed fraud loses 100% of the amount "
            "(+ fee), blocking a legitimate transaction costs 10% of its amount, "
            "and each review costs a fixed amount. Amounts are abstract units."
        ),
        "operation": "1 · Operation",
        "operation_help": "Daily volume and decision mix on the test segment.",
        "impact": "2 · Business impact (current thresholds)",
        "total_cost": "Total expected cost",
        "savings": "Savings vs approve-all",
        "fraud_detected": "Fraud money detected (blocked + reviewed)",
        "legit_blocked": "Legitimate transactions blocked",
        "legit_blocked_money": "Legitimate money blocked",
        "review_share": "Review share",
        "explorer": "3 · Threshold explorer",
        "explorer_help": "Sidebar sliders: approve below t_low, block from t_high.",
        "t_low": "Approve below (t_low)",
        "t_high": "Block from (t_high)",
        "capacity": "Review capacity cap: 3% of operations",
        "capacity_exceeded": "Review share exceeds capacity!",
        "curve_title": "Binary threshold cost curve (reference, test segment)",
        "curve_help": "Total cost if a single threshold decided everything (no review zone).",
        "label_approve": "approve",
        "label_review": "review",
        "label_block": "block",
        "loading": "Loading scored test segment…",
        "assumptions": "Simulation assumption: every reviewed transaction is resolved correctly.",
    },
    "es": {
        "title": "Panel de detección de fraude transaccional",
        "subtitle": "Simulación offline sobre el segmento final de prueba (último 15%). "
        "El tema oscuro es el valor por defecto; use el interruptor para verlo en inglés.",
        "language_switch": "Español",
        "how_to_read": "Cómo leer este dashboard",
        "how_to_read_body": (
            "**1 · Operación** muestra el volumen en el tiempo y cómo se reparten "
            "las decisiones cada día. **2 · Impacto de negocio** traduce los "
            "thresholds actuales a dinero: fraude detenido, dinero legítimo "
            "bloqueado, carga de revisión y costo total esperado. **3 · Explorador "
            "de thresholds** (deslizadores del panel lateral) recalcula todo en "
            "vivo: mueva los thresholds y observe los indicadores.\n\n"
            "**Zonas:** puntaje bajo → *aprobar*; puntaje medio → *revisar* (un "
            "analista lo resuelve en esta simulación); puntaje alto → *bloquear*. "
            "Vigile la proporción de revisiones frente al tope de capacidad del "
            "3%: por encima de ese valor, la cola no es operable. Los costos "
            "asumen: el fraude no detectado pierde el 100% del monto (+ fee), "
            "bloquear una operación legítima cuesta el 10% de su monto y cada "
            "revisión tiene un costo fijo. Los montos son unidades abstractas."
        ),
        "operation": "1 · Operación",
        "operation_help": "Volumen diario y mezcla de decisiones en el segmento de prueba.",
        "impact": "2 · Impacto de negocio (thresholds actuales)",
        "total_cost": "Costo total esperado",
        "savings": "Ahorro vs aprobar todo",
        "fraud_detected": "Dinero fraudulento detectado (bloqueado + revisado)",
        "legit_blocked": "Operaciones legítimas bloqueadas",
        "legit_blocked_money": "Dinero legítimo bloqueado",
        "review_share": "Proporción de revisiones",
        "explorer": "3 · Explorador de thresholds",
        "explorer_help": "Deslizadores laterales: aprobar por debajo de t_low, bloquear desde t_high.",
        "t_low": "Aprobar por debajo de (t_low)",
        "t_high": "Bloquear desde (t_high)",
        "capacity": "Tope de capacidad de revisión: 3% de las operaciones",
        "capacity_exceeded": "¡La proporción de revisiones supera la capacidad!",
        "curve_title": "Curva de costo por threshold binario (referencia, segmento de prueba)",
        "curve_help": "Costo total si un único threshold decidiera todo (sin zona de revisión).",
        "label_approve": "aprobar",
        "label_review": "revisar",
        "label_block": "bloquear",
        "loading": "Cargando segmento de prueba puntuado…",
        "assumptions": "Supuesto de la simulación: toda operación revisada se resuelve correctamente.",
    },
}


def get_texts(lang: str = "en") -> dict[str, str]:
    return TEXTS.get(lang, TEXTS["en"])


def prepare_scored(
    df: pd.DataFrame, model, test_start_frac: float = 0.85
) -> pd.DataFrame:
    """Puntúa solo el segmento final (test) con el modelo calibrado."""
    ordered = df.sort_values(["timestamp", "transaction_id"]).reset_index(drop=True)
    X, _ = prepare_features(ordered)
    start = int(len(ordered) * test_start_frac)
    segment = ordered.iloc[start:].copy().reset_index(drop=True)
    segment["score"] = model.predict_proba(X.iloc[start:])[:, 1]
    return segment


def daily_summary(df: pd.DataFrame, decisions) -> pd.DataFrame:
    tmp = pd.DataFrame(
        {
            "date": pd.to_datetime(df["timestamp"]).dt.date.astype(str).to_numpy(),
            "decision": np.asarray(decisions),
        }
    )
    out = (
        tmp.groupby(["date", "decision"])
        .size()
        .unstack(fill_value=0)
        .reindex(columns=["approve", "review", "block"], fill_value=0)
    )
    out.index.name = "date"
    return out


def kpi_summary(
    df: pd.DataFrame,
    scores,
    t_low: float,
    t_high: float,
    costs: CostModel | None = None,
) -> dict:
    policy = DecisionPolicy(
        t_low=t_low,
        t_high=t_high,
        costs=costs or CostModel(),
        review_capacity=0.03,
        use_hard_rules=True,
    )
    return simulate(df, scores, policy)


def load_scored_data(
    asset_path: Path = ASSET_PATH,
    data_path: Path = DATA_PATH,
    model_path: Path = MODEL_PATH,
) -> pd.DataFrame:
    """Usa el activo versionado si existe; si no, puntúa con el pipeline local."""
    if Path(asset_path).exists():
        return pd.read_csv(asset_path, parse_dates=["timestamp"])
    if Path(data_path).exists() and Path(model_path).exists():
        df = pd.read_csv(data_path, parse_dates=["timestamp"])
        model = joblib.load(model_path)
        return prepare_scored(df, model, test_start_frac=0.85)
    raise FileNotFoundError(
        f"missing scored asset ({asset_path}) and local data/model "
        f"({data_path}, {model_path})"
    )


@st.cache_data(show_spinner=False)
def _load_scored() -> pd.DataFrame:
    return load_scored_data()


def _load_policy_defaults() -> tuple[float, float]:
    if POLICY_PATH.exists():
        data = json.loads(POLICY_PATH.read_text(encoding="utf-8"))
        return float(data.get("t_low", 0.001)), float(data.get("t_high", 0.7913))
    return 0.001, 0.7913


def _fmt(value: float) -> str:
    return f"{value:,.0f}"


def main() -> None:
    st.set_page_config(page_title="fdf · Fraud Dashboard", layout="wide")

    spanish = st.sidebar.toggle("🌐 Español", value=False)
    texts = get_texts("es" if spanish else "en")
    default_low, default_high = _load_policy_defaults()

    t_low = st.sidebar.slider(
        texts["t_low"], min_value=0.0, max_value=0.5,
        value=default_low, step=0.001, format="%.3f",
    )
    t_high = st.sidebar.slider(
        texts["t_high"], min_value=0.05, max_value=1.0,
        value=default_high, step=0.001, format="%.3f",
    )
    if t_high <= t_low:
        t_high = min(1.0, t_low + 0.01)
    st.sidebar.caption(texts["explorer_help"])
    st.sidebar.caption(texts["capacity"])

    st.title(texts["title"])
    st.caption(texts["subtitle"])

    with st.container(border=True):
        st.header(texts["how_to_read"])
        st.markdown(texts["how_to_read_body"])

    with st.spinner(texts["loading"]):
        scored = _load_scored()
    scores = scored["score"].to_numpy(dtype=float)
    policy = DecisionPolicy(
        t_low=float(t_low), t_high=float(t_high),
        costs=CostModel(), review_capacity=0.03, use_hard_rules=True,
    )
    decisions = apply_policy(scored, scores, policy)
    kpi = simulate(scored, scores, policy)

    st.header(texts["impact"])
    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric(texts["total_cost"], _fmt(kpi["total_cost"]))
    col2.metric(texts["savings"], _fmt(kpi["savings_vs_approve_all"]))
    col3.metric(texts["fraud_detected"], _fmt(kpi["fraud_money_detected"]))
    legit_blocked_count = int(
        ((decisions == "block") & (scored["fraud_label"].to_numpy() == 0)).sum()
    )
    col4.metric(texts["legit_blocked"], legit_blocked_count,
                delta=_fmt(kpi["legit_money_blocked"]), delta_color="off")
    col5.metric(texts["review_share"], f"{kpi['review_share']:.2%}")
    st.progress(min(kpi["review_share"] / 0.03, 1.0))
    if kpi["review_share"] > 0.03:
        st.warning(texts["capacity_exceeded"])
    st.caption(texts["assumptions"])

    st.header(texts["operation"])
    st.caption(texts["operation_help"])
    daily = daily_summary(scored, decisions)
    rename = {
        "approve": texts["label_approve"],
        "review": texts["label_review"],
        "block": texts["label_block"],
    }
    chart_daily = daily.rename(columns=rename)
    st.bar_chart(chart_daily)
    st.line_chart(chart_daily.sum(axis=1).rename(texts["operation"]))

    st.header(texts["explorer"])
    from src.evaluate import threshold_curve

    curve = threshold_curve(
        scored["fraud_label"].to_numpy(), scores,
        scored["amount"].to_numpy(dtype=float), CostModel(),
    )
    st.caption(texts["curve_help"])
    st.line_chart(curve.set_index("threshold")["total_cost"].rename(texts["total_cost"]))


if __name__ == "__main__":
    main()
