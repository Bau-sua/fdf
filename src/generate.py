"""Generador sintético causal de transacciones (Fase 1).

Ver `aprendizaje/02-datos-sinteticos-features.md` para el diseño completo:
entidades con estado rodante, arquetipos de fraude mecanísticos y
agregadas trailing calculadas solo con el pasado de cada cliente.
"""

from __future__ import annotations

import argparse
import bisect
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

EXPECTED_COLUMNS = [
    "transaction_id",
    "customer_id",
    "timestamp",
    "amount",
    "merchant_id",
    "merchant_category",
    "payment_method",
    "country",
    "device_id",
    "ip_address",
    "account_age_days",
    "transactions_last_1h",
    "avg_amount_30d",
    "customer_home_country",
    "channel",
    "failed_attempts_last_24h",
    "available_balance_before",
    "fraud_label",
]

COUNTRIES = ["AR", "MX", "ES", "CL", "CO", "UY", "US"]
COUNTRY_WEIGHTS = np.array([0.34, 0.20, 0.14, 0.12, 0.10, 0.05, 0.05])

# (nombre, ticket típico, probabilidad de canal online)
CATEGORIES = [
    ("groceries", 35.0, 0.20),
    ("transport", 12.0, 0.10),
    ("dining", 45.0, 0.25),
    ("fuel", 55.0, 0.05),
    ("retail", 120.0, 0.45),
    ("travel", 450.0, 0.85),
    ("subscriptions", 15.0, 0.95),
    ("health", 70.0, 0.30),
    ("electronics", 300.0, 0.55),
    ("entertainment", 40.0, 0.60),
]
CATEGORY_NAMES = [c[0] for c in CATEGORIES]
CATEGORY_MEDIAN = np.array([c[1] for c in CATEGORIES], dtype=float)
CATEGORY_ONLINE_P = np.array([c[2] for c in CATEGORIES], dtype=float)
CATEGORY_WEIGHTS = np.array([0.16, 0.10, 0.13, 0.09, 0.15, 0.06, 0.08, 0.07, 0.08, 0.08])
_CUMCAT = np.cumsum(CATEGORY_WEIGHTS).tolist()

ARCHETYPE_WEIGHTS = [
    ("drain", 0.17),
    ("velocity", 0.16),
    ("impossible_travel", 0.16),
    ("card_testing", 0.16),
    ("new_account", 0.13),
    ("subtle", 0.22),
]
_ARCH_CUM = np.cumsum([w for _, w in ARCHETYPE_WEIGHTS]).tolist()

HIGH_VALUE_CATS = [4, 5, 8]  # retail, travel, electronics


@dataclass(frozen=True)
class GenerateConfig:
    n_rows: int = 500_000
    fraud_rate: float = 0.005
    seed: int = 42
    days: int = 180
    start: str = "2025-01-01"


class _Generator:
    def __init__(self, config: GenerateConfig) -> None:
        self.cfg = config
        self.rng = np.random.default_rng(config.seed)
        self.t = 0.0  # horas desde el inicio
        self.mean_dt = config.days * 24.0 / max(config.n_rows, 1)
        self._init_customers()
        self._init_merchants()
        self.rows: list[tuple] = []
        self.archetypes: list[str] = []
        # Cuota de filas por arquetipo: la mezcla se controla por fila,
        # no por despacho (velocity emite ráfagas de varias filas).
        target_fraud = int(round(config.n_rows * config.fraud_rate))
        counts = {
            name: int(round(target_fraud * w)) for name, w in ARCHETYPE_WEIGHTS
        }
        counts[ARCHETYPE_WEIGHTS[0][0]] += target_fraud - sum(counts.values())
        self._archetype_remaining = counts

    # ── entidades ────────────────────────────────────────────────────
    def _init_customers(self) -> None:
        rng = self.rng
        n = int(np.clip(self.cfg.n_rows // 200, 500, 20_000))
        self.n_customers = n

        self.home_country = rng.choice(len(COUNTRIES), size=n, p=COUNTRY_WEIGHTS)
        self.baseline_ticket = np.clip(
            rng.lognormal(mean=np.log(75.0), sigma=0.55, size=n), 8.0, 600.0
        )
        # 60% preexistentes; 40% creados durante la ventana temporal.
        pre_days = rng.uniform(60, 1500, size=n)
        during_days = rng.uniform(0, self.cfg.days, size=n)
        is_pre = rng.random(n) < 0.60
        created_days = np.where(is_pre, -pre_days, during_days)
        self.created_t = created_days * 24.0

        self.center_hour = rng.uniform(0, 24, size=n)
        self.half_width = rng.uniform(2.5, 5.0, size=n)
        self.flexible = rng.random(n) < 0.15

        self.balance = np.clip(
            rng.lognormal(mean=np.log(1400.0), sigma=0.7, size=n), 100.0, 20_000.0
        )
        self.pref_cats = np.array(
            [rng.choice(len(CATEGORIES), size=3, replace=False) for _ in range(n)]
        )
        self.owned_devices: list[list[str]] = []
        for i in range(n):
            devices = [f"D{i:06d}A"]
            if rng.random() < 0.40:
                devices.append(f"D{i:06d}B")
            self.owned_devices.append(devices)

        # elegibles por hora del día (para la actividad habitual)
        self.by_hour: list[np.ndarray] = []
        hours = np.arange(24)
        for h in hours:
            diff = np.abs(self.center_hour - h)
            diff = np.minimum(diff, 24 - diff)
            eligible = np.flatnonzero((diff <= self.half_width) | self.flexible)
            self.by_hour.append(eligible)

        order = np.argsort(self.created_t)
        self._created_sorted_idx = order
        self._created_sorted_t = self.created_t[order]

        # estado rodante por cliente
        self.q_1h: list[deque] = [deque() for _ in range(n)]
        self.q_30d: list[deque] = [deque() for _ in range(n)]
        self.sum_30d = np.zeros(n)
        self.q_fail: list[deque] = [deque() for _ in range(n)]
        self.last_t = np.full(n, -1e18)
        self.last_country = np.full(n, -1, dtype=int)
        self.travel_until = np.full(n, -1.0)
        self.travel_country = np.full(n, -1, dtype=int)
        self.tx_count = np.zeros(n, dtype=int)
        self._new_device_counter = 0

    def _init_merchants(self) -> None:
        rng = self.rng
        m = int(np.clip(self.n_customers // 4, 200, 5_000))
        self.merchant_category = rng.choice(
            len(CATEGORIES), size=m, p=CATEGORY_WEIGHTS
        )
        self.merchant_country = rng.choice(
            len(COUNTRIES), size=m, p=COUNTRY_WEIGHTS
        )
        self.merchants_by_cat = [
            np.flatnonzero(self.merchant_category == c)
            for c in range(len(CATEGORIES))
        ]
        self.merchants_by_cat_country = {
            (c, k): np.flatnonzero(
                (self.merchant_category == c) & (self.merchant_country == k)
            )
            for c in range(len(CATEGORIES))
            for k in range(len(COUNTRIES))
        }

    # ── helpers de estado ────────────────────────────────────────────
    def _purge(self, c: int, t: float) -> None:
        q = self.q_1h[c]
        while q and t - q[0] >= 1.0:
            q.popleft()
        qd = self.q_30d[c]
        while qd and t - qd[0][0] >= 720.0:
            self.sum_30d[c] -= qd.popleft()[1]
        qf = self.q_fail[c]
        while qf and t - qf[0] >= 24.0:
            qf.popleft()

    def _avg30(self, c: int) -> float:
        qd = self.q_30d[c]
        if qd:
            return float(self.sum_30d[c] / len(qd))
        return float(self.baseline_ticket[c])

    def _add_failures(self, c: int, times: list[float]) -> None:
        for ft in times:
            self.q_fail[c].append(ft)
        self.q_fail[c] = deque(sorted(self.q_fail[c]))

    def _ensure_balance(self, c: int, needed: float) -> None:
        guard = 0
        while self.balance[c] < needed and guard < 25:
            self.balance[c] += float(
                self.rng.lognormal(mean=np.log(900.0), sigma=0.6)
            )
            guard += 1

    def _new_device(self, c: int) -> str:
        self._new_device_counter += 1
        return f"D{c:06d}X{self._new_device_counter:06d}"

    def _age_days(self, c: int, t: float) -> float:
        return (t - self.created_t[c]) / 24.0

    def _pick_existing(self, t: float) -> int:
        count = int(np.searchsorted(self._created_sorted_t, t, side="right"))
        if count <= 0:
            count = 1
        return int(self._created_sorted_idx[self.rng.integers(count)])

    def _pick_for_hour(self, t: float) -> int:
        hour = int(t // 24) % 24
        candidates = self.by_hour[hour]
        for _ in range(10):
            c = int(candidates[self.rng.integers(len(candidates))])
            if self.created_t[c] <= t:
                return c
        return self._pick_existing(t)

    def _pick_merchant(self, cat: int, country: int | None) -> int:
        pool = None
        if country is not None:
            pool = self.merchants_by_cat_country.get((cat, country))
        if pool is None or len(pool) == 0:
            pool = self.merchants_by_cat[cat]
        return int(pool[self.rng.integers(len(pool))])

    def _weighted_cat(self) -> int:
        return int(bisect.bisect_left(_CUMCAT, self.rng.random()))

    def _pick_category(self, c: int, prefer: bool = True) -> int:
        if prefer and self.rng.random() < 0.70:
            return int(self.pref_cats[c][self.rng.integers(3)])
        return self._weighted_cat()

    def _location(self, c: int, t: float) -> int:
        if t < self.travel_until[c]:
            return int(self.travel_country[c])
        return int(self.home_country[c])

    def _payment(self, channel: str) -> str:
        r = self.rng.random()
        if channel == "online":
            if r < 0.55:
                return "card"
            return "wallet" if r < 0.80 else "transfer"
        return "card" if r < 0.65 else "debit"

    # ── emisión de un evento ─────────────────────────────────────────
    def _emit(
        self,
        c: int,
        t: float,
        *,
        amount: float,
        cat: int,
        merchant: int,
        country: int,
        device: str,
        channel: str,
        archetype: str,
    ) -> None:
        amount = round(float(amount), 2)
        if amount < 0.01:
            amount = 0.01
        if amount > self.balance[c]:
            amount = round(float(self.balance[c] * 0.99), 2) if self.balance[c] > 0 else 0.01

        self._purge(c, t)
        balance_before = float(self.balance[c])
        country_code = COUNTRIES[country]
        self.rows.append(
            (
                f"TX{len(self.rows) + 1:07d}",
                f"C{c:06d}",
                float(t),
                amount,
                f"M{merchant:05d}",
                CATEGORY_NAMES[cat],
                self._payment(channel),
                country_code,
                device,
                f"{country_code}-{int(self.rng.integers(1, 21)):02d}",
                int(self._age_days(c, t)),
                len(self.q_1h[c]),
                self._avg30(c),
                COUNTRIES[int(self.home_country[c])],
                channel,
                len(self.q_fail[c]),
                balance_before,
                0 if archetype == "legit" else 1,
            )
        )
        self.archetypes.append(archetype)

        # actualizar estado (solo después de registrar el evento)
        self.balance[c] -= amount
        self.q_1h[c].append(t)
        self.q_30d[c].append((t, amount))
        self.sum_30d[c] += amount
        self.last_t[c] = t
        self.last_country[c] = country
        self.tx_count[c] += 1

    # ── eventos legítimos ────────────────────────────────────────────
    def _legit_event(self, t: float) -> None:
        rng = self.rng
        c = self._pick_for_hour(t)

        if t >= self.travel_until[c] and rng.random() < 0.01:
            others = [k for k in range(len(COUNTRIES)) if k != self.home_country[c]]
            self.travel_country[c] = others[int(rng.integers(len(others)))]
            self.travel_until[c] = t + rng.uniform(48, 240)
        location = self._location(c, t)

        devices = self.owned_devices[c]
        if len(devices) > 1 and rng.random() < 0.15:
            device = devices[1]
        else:
            device = devices[0]

        cat = self._pick_category(c)
        channel = "online" if rng.random() < CATEGORY_ONLINE_P[cat] else "in-store"
        merchant = self._pick_merchant(cat, location if channel == "in-store" else None)

        factor = CATEGORY_MEDIAN[cat] / 75.0
        amount = float(self.baseline_ticket[c] * factor * rng.lognormal(0.0, 0.45))
        if rng.random() < 0.02:  # compra grande ocasional pero legítima
            amount *= rng.uniform(2.0, 4.0)

        if rng.random() < 0.05:  # intento fallido previo ocasional
            self._add_failures(c, [t - rng.uniform(0.0, 2.0)])

        self._ensure_balance(c, amount)
        self._emit(
            c, t, amount=amount, cat=cat, merchant=merchant,
            country=location, device=device, channel=channel, archetype="legit",
        )

    # ── eventos fraudulentos ─────────────────────────────────────────
    def _fraud_customer_random(self, t: float) -> int:
        return self._pick_existing(t)

    def _fraud_event(self, t: float, max_rows: int) -> tuple[str, int]:
        rng = self.rng
        choices = [
            (name, self._archetype_remaining.get(name, 0))
            for name, _ in ARCHETYPE_WEIGHTS
        ]
        choices = [(name, left) for name, left in choices if left > 0]
        if not choices:
            choices = list(ARCHETYPE_WEIGHTS)
        total = sum(left for _, left in choices)
        cumulative = np.cumsum([left for _, left in choices]).tolist()
        idx = bisect.bisect_left(cumulative, rng.random() * total)
        archetype = choices[min(idx, len(choices) - 1)][0]

        if archetype == "velocity":
            return archetype, self._velocity(t, max_rows)
        if archetype == "card_testing":
            return archetype, self._card_testing(t, max_rows)

        if archetype == "drain":
            c = self._pick_drain_customer(t)
            cat = int(HIGH_VALUE_CATS[rng.integers(len(HIGH_VALUE_CATS))])
            channel = "online" if rng.random() < 0.8 else "in-store"
            country = int(self.home_country[c])
            if rng.random() < 0.2:
                country = self._other_country(country)
            device = self._device_for(c, new_p=0.2)
            merchant = self._pick_merchant(cat, country if channel == "in-store" else None)
            amount = float(self.balance[c] * rng.uniform(0.82, 0.99))
            self._maybe_failures(c, t, 0.3)
            self._emit(c, t, amount=amount, cat=cat, merchant=merchant,
                       country=country, device=device, channel=channel,
                       archetype=archetype)
            return archetype, 1

        if archetype == "impossible_travel":
            c = self._pick_recent_customer(t)
            exclude = {int(self.last_country[c]), int(self.home_country[c])}
            choices = [k for k in range(len(COUNTRIES)) if k not in exclude] or [0]
            country = choices[int(rng.integers(len(choices)))]
            cat = self._weighted_cat()
            channel = "online" if rng.random() < 0.6 else "in-store"
            merchant = self._pick_merchant(cat, None)
            self._purge(c, t)
            amount = float(self._avg30(c) * rng.uniform(1.8, 5.0))
            self._ensure_balance_soft(c, amount)
            device = self._device_for(c, new_p=0.6)
            self._emit(c, t, amount=amount, cat=cat, merchant=merchant,
                       country=country, device=device, channel=channel,
                       archetype=archetype)
            return archetype, 1

        if archetype == "new_account":
            c = self._pick_young_customer(t)
            cat = int(HIGH_VALUE_CATS[rng.integers(len(HIGH_VALUE_CATS))])
            channel = "online" if rng.random() < 0.75 else "in-store"
            country = int(self.home_country[c])
            if rng.random() < 0.4:
                country = self._other_country(country)
            merchant = self._pick_merchant(cat, country if channel == "in-store" else None)
            amount = float(self.baseline_ticket[c] * rng.uniform(3.0, 10.0))
            self._ensure_balance(c, amount * rng.uniform(1.2, 2.0))
            device = self._device_for(c, new_p=0.85)
            self._emit(c, t, amount=amount, cat=cat, merchant=merchant,
                       country=country, device=device, channel=channel,
                       archetype=archetype)
            return archetype, 1

        # subtle: señales leves combinadas, nada escandaloso por separado
        c = self._pick_offset_customer(t)
        prefs = set(int(x) for x in self.pref_cats[c])
        non_pref = [k for k in range(len(CATEGORIES)) if k not in prefs]
        cat = non_pref[int(rng.integers(len(non_pref)))] if rng.random() < 0.85 else self._weighted_cat()
        channel = "online" if rng.random() < 0.75 else "in-store"
        merchant = self._pick_merchant(cat, None)
        self._purge(c, t)
        amount = float(self._avg30(c) * rng.uniform(0.8, 2.0))
        self._ensure_balance_soft(c, amount)
        country = self._location(c, t)
        device = self._device_for(c, new_p=0.7)
        self._maybe_failures(c, t, 0.3)
        self._emit(c, t, amount=amount, cat=cat, merchant=merchant,
                   country=country, device=device, channel=channel,
                   archetype=archetype)
        return archetype, 1

    def _velocity(self, t: float, max_rows: int) -> int:
        rng = self.rng
        c = self._fraud_customer_random(t)
        burst = int(min(rng.integers(4, 8), max_rows))
        device = self._device_for(c, new_p=0.7)
        country = self._location(c, t)
        self._maybe_failures(c, t, 0.4)
        current = t
        for i in range(burst):
            if i > 0:
                current += rng.uniform(0.01, 0.25)
                self.t = current
            cat = self._weighted_cat()
            channel = "online" if rng.random() < CATEGORY_ONLINE_P[cat] else "in-store"
            merchant = self._pick_merchant(cat, None)
            amount = float(self.baseline_ticket[c] * rng.uniform(1.5, 4.0))
            self._ensure_balance_soft(c, amount)
            self._emit(c, current, amount=amount, cat=cat, merchant=merchant,
                       country=country, device=device, channel=channel,
                       archetype="velocity")
        return burst

    def _card_testing(self, t: float, max_rows: int) -> int:
        rng = self.rng
        c = self._fraud_customer_random(t)
        n_fail = int(rng.integers(3, 10))
        self._add_failures(
            c, sorted(t - float(x) for x in rng.uniform(0.0, 6.0, size=n_fail))
        )
        device = self._device_for(c, new_p=0.5)
        country = self._location(c, t)
        n_test = int(min(rng.integers(1, 3), max_rows))
        current = t
        emitted = 0
        for i in range(n_test):
            if i > 0:
                current += rng.uniform(0.02, 0.2)
                self.t = current
            cat = int(rng.choice([6, 0, 9]))  # subscriptions, groceries, entertainment
            merchant = self._pick_merchant(cat, None)
            amount = float(rng.uniform(0.5, 3.0))
            self._ensure_balance_soft(c, amount)
            self._emit(c, current, amount=amount, cat=cat, merchant=merchant,
                       country=country, device=device, channel="online",
                       archetype="card_testing")
            emitted += 1
        if emitted < max_rows:
            current += rng.uniform(0.05, 0.5)
            self.t = current
            cat = int(HIGH_VALUE_CATS[rng.integers(len(HIGH_VALUE_CATS))])
            merchant = self._pick_merchant(cat, None)
            self._purge(c, current)
            amount = float(self._avg30(c) * rng.uniform(3.0, 8.0))
            self._ensure_balance_soft(c, amount)
            self._emit(c, current, amount=amount, cat=cat, merchant=merchant,
                       country=country, device=device, channel="online",
                       archetype="card_testing")
            emitted += 1
        return emitted

    # ── selección de clientes para cada arquetipo ────────────────────
    def _other_country(self, current: int) -> int:
        choices = [k for k in range(len(COUNTRIES)) if k != current]
        return choices[int(self.rng.integers(len(choices)))]

    def _device_for(self, c: int, new_p: float) -> str:
        if self.rng.random() < new_p:
            return self._new_device(c)
        devices = self.owned_devices[c]
        return devices[int(self.rng.integers(len(devices)))]

    def _maybe_failures(self, c: int, t: float, p: float) -> None:
        if self.rng.random() < p:
            self._add_failures(c, [t - self.rng.uniform(0.0, 12.0)])

    def _ensure_balance_soft(self, c: int, needed: float) -> None:
        # El fraude no recibe sueldo: si no alcanza, el monto se recorta en _emit.
        if self.balance[c] < needed * 0.5:
            self.balance[c] += float(self.rng.lognormal(mean=np.log(900.0), sigma=0.6))

    def _pick_drain_customer(self, t: float) -> int:
        for _ in range(25):
            c = int(self.rng.integers(self.n_customers))
            if (
                self.created_t[c] <= t
                and self.balance[c] > 500
                and self._age_days(c, t) > 60
                and self.tx_count[c] > 3
            ):
                return c
        c = self._pick_existing(t)
        self._ensure_balance(c, 1000.0)
        return c

    def _pick_recent_customer(self, t: float) -> int:
        for _ in range(40):
            c = int(self.rng.integers(self.n_customers))
            if (
                self.created_t[c] <= t
                and self.last_country[c] >= 0
                and 0 <= t - self.last_t[c] <= 6.0
            ):
                return c
        return self._pick_existing(t)

    def _pick_young_customer(self, t: float) -> int:
        lo = int(np.searchsorted(self._created_sorted_t, t - 45 * 24, side="left"))
        hi = int(np.searchsorted(self._created_sorted_t, t, side="right"))
        if hi > lo:
            return int(self._created_sorted_idx[lo + self.rng.integers(hi - lo)])
        return self._pick_existing(t)

    def _pick_offset_customer(self, t: float) -> int:
        hour = (t // 24) % 24
        for _ in range(25):
            c = self._pick_existing(t)
            diff = abs(self.center_hour[c] - hour)
            diff = min(diff, 24 - diff)
            if 2.5 <= diff <= 6.0:
                return c
        return self._pick_existing(t)

    # ── loop principal ───────────────────────────────────────────────
    def run(self) -> tuple[pd.DataFrame, list[str]]:
        cfg = self.cfg
        target_fraud = int(round(cfg.n_rows * cfg.fraud_rate))
        fraud_emitted = 0

        while len(self.rows) < cfg.n_rows:
            self.t += float(self.rng.exponential(self.mean_dt))
            remaining_rows = cfg.n_rows - len(self.rows)
            remaining_fraud = target_fraud - fraud_emitted
            if remaining_fraud > 0 and remaining_rows > 0:
                p_fraud = remaining_fraud / remaining_rows
            else:
                p_fraud = 0.0

            if self.rng.random() < p_fraud:
                max_rows = int(min(remaining_rows, remaining_fraud))
                if max_rows < 1:
                    max_rows = 1
                archetype_name, emitted = self._fraud_event(
                    self.t, max_rows=max_rows
                )
                self._archetype_remaining[archetype_name] = max(
                    0, self._archetype_remaining.get(archetype_name, 0) - emitted
                )
                fraud_emitted += emitted
            else:
                self._legit_event(self.t)

        start = pd.Timestamp(cfg.start)
        timestamps = start + pd.to_timedelta([r[2] for r in self.rows], unit="h")
        data = {
            col: [r[i] for r in self.rows] for i, col in enumerate(EXPECTED_COLUMNS)
        }
        data["timestamp"] = timestamps
        df = pd.DataFrame(data, columns=EXPECTED_COLUMNS)
        return df, self.archetypes


def generate_transactions(
    n_rows: int = 500_000,
    fraud_rate: float = 0.005,
    seed: int = 42,
    days: int = 180,
    start: str = "2025-01-01",
    include_archetypes: bool = False,
) -> pd.DataFrame:
    """Genera el dataset sintético completo (18 columnas de EXPECTED_COLUMNS).

    Con `include_archetypes=True` agrega una columna interna `archetype`
    (legit / drain / velocity / ...) útil para auditoría y tests; nunca
    forma parte del export público.
    """
    if n_rows <= 0:
        raise ValueError("n_rows debe ser > 0")
    if not 0.0 <= fraud_rate < 1.0:
        raise ValueError("fraud_rate debe estar en [0, 1)")

    config = GenerateConfig(
        n_rows=n_rows, fraud_rate=fraud_rate, seed=seed, days=days, start=start
    )
    df, archetypes = _Generator(config).run()
    if include_archetypes:
        df["archetype"] = archetypes
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Dataset sintético antifraude (Fase 1)")
    parser.add_argument("--rows", type=int, default=500_000)
    parser.add_argument("--fraud-rate", type=float, default=0.005)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--days", type=int, default=180)
    parser.add_argument("--output", type=Path, default=Path("data/transactions.csv"))
    args = parser.parse_args()

    df = generate_transactions(
        n_rows=args.rows, fraud_rate=args.fraud_rate, seed=args.seed, days=args.days
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output, index=False)
    print(
        f"rows={len(df)} fraud_rate={df['fraud_label'].mean():.4f} "
        f"output={args.output}"
    )


if __name__ == "__main__":
    main()
