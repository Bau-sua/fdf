# fdf — Real-Time Transaction Fraud Detection

**English** | [Español](README.es.md)

A payment platform must decide, at the moment of each transaction, whether to
**approve**, **review**, or **block** it. Approving fraud loses money; blocking
legitimate customers loses sales and trust. This project builds the full stack
that answers one business question:

> Can we detect fraudulent transactions at the moment of the operation,
> minimizing losses without unnecessarily blocking legitimate customers?

It is an end-to-end, reproducible prototype trained on **synthetic data**
generated causally by customer/merchant entities (no real payment data).

## Highlights

- **Decision-first design.** Models *rank* risk; a separate cost policy decides.
  Thresholds come from a cost curve (missed fraud = 100% of the amount + fee,
  blocking a legitimate transaction = 10% of the amount, each manual review =
  fixed cost), not from the default 0.5.
- **Temporal honesty.** Temporal train/validation/test split plus expanding
  **walk-forward** evaluation — never a shuffled split, never future leakage.
- **Calibrated scores.** The winning model is calibrated (sigmoid) on a
  temporal segment before any cost logic touches its probabilities.
- **Measured results** (test segment, simulated policy): 0 legitimate
  transactions blocked, 96.9% of fraudulent money detected (blocked or caught
  in review), 2.3% of operations sent to review, and ~94% lower expected cost
  than approve-everything under the stated cost assumptions.

## Results at a glance

Model comparison by PR-AUC (primary metric; accuracy is meaningless at 0.5%
fraud prevalence):

| Model | Validation PR-AUC | Test PR-AUC | Walk-forward (mean) |
| --- | --- | --- | --- |
| **XGBoost** | **0.855** | **0.874** | **0.859 ± 0.022** |
| Random Forest | 0.845 | 0.861 | 0.853 ± 0.014 |
| Logistic Regression | 0.519 | 0.551 | 0.545 ± 0.021 |
| Isolation Forest (unsupervised check) | 0.078 | 0.121 | 0.095 ± 0.023 |
| Business rule (amount > 3× average) | 0.035 | 0.062 | 0.049 ± 0.017 |

Chosen policy (from the cost curve, review capacity capped at 3%):
approve below 0.001 · review in [0.001, 0.7913) · block from 0.7913
(calibrated probabilities). The sensitivity of the zones to the
false-positive cost (5% / 10% / 25%) was flat — the conclusion does not hinge
on that assumption. A hard "drain" rule (block whoever spends ≥80% of their
balance) was evaluated and **rejected** with data (3.4% precision); the
surviving hard rules only escalate suspicious operations to review.

API latency (real server, single-row scoring): p95 ≈ 31 ms internal.

## Quick start

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/). From the repository root:

```bash
uv sync --extra ml --extra api --extra dashboard --extra dev
```

This creates an isolated `.venv` (lockfile: `uv.lock`) with every dependency
inside it — nothing touches your global Python. Prefix the commands below
with `uv run`.

### 1. Generate the synthetic dataset (~20 s for 500k rows)

```bash
uv run python -m src.generate --rows 500000 --fraud-rate 0.005 --seed 42 --output data/transactions.csv
```

### 2. Train and compare models (several minutes incl. walk-forward)

```bash
uv run python -m src.train --data data/transactions.csv --walk-forward-folds 4
```

### 3. Calibrate and choose the decision zones

```bash
uv run python -m src.policy --data data/transactions.csv
```

### 4. Run the scoring API

```bash
uv run python -m src.api --port 8000
curl http://127.0.0.1:8000/health
curl -X POST http://127.0.0.1:8000/score -H "Content-Type: application/json" -d '{...}'
```

`POST /score` returns exactly `{"score", "decision", "model_version"}`.

### 5. Run the dashboard (dark theme, English by default, switch to Spanish)

```bash
uv run streamlit run dashboard.py
```

### Tests

```bash
uv run python -m unittest discover -s tests
# or
uv run pytest -q
```

## How it works, phase by phase

| Phase | What | Key idea |
| --- | --- | --- |
| 1 · Data | `src/generate.py` | Sequential generator by entities with rolling state; causal trailing features only; six fraud archetypes including a deliberately subtle one |
| 2 · Models | `src/train.py`, `src/evaluate.py` | XGBoost vs. Random Forest vs. Logistic Regression vs. rule baseline vs. Isolation Forest, same temporal split and features for all |
| 3 · Business | `src/policy.py` | Temporal calibration, cost curve, approve/review/block zones under a review-capacity cap, hard rules evaluated (not assumed), test simulation |
| 4 · API | `src/api.py` | FastAPI serving the calibrated artifact + versioned policy; strict payload validation; per-customer causal state in memory (MVP) |
| 5 · Dashboard | `dashboard.py` | Operation, business impact and a live threshold explorer over the offline simulation; includes a "how to read" guide |

## Repository layout

```
src/
  generate.py   causal synthetic data generator
  features.py   causal feature engineering (past-only)
  train.py      model comparison (temporal + walk-forward)
  evaluate.py   PR-AUC and business metrics, temporal cuts
  policy.py     calibration, cost zones, hard rules, simulation
  api.py        FastAPI scoring service
dashboard.py    Streamlit decision dashboard (dark, EN/ES)
.streamlit/     dashboard theme config (dark by default)
tests/          unit/integration tests for every phase
data/  models/  generated at runtime (git-ignored)
```

## Limitations (declared, not hidden)

- Data is synthetic: the **method** transfers, the exact numbers do not.
  Labels are perfect and instant here; real fraud labels arrive late and
  noisy (the design simulates the delay via maturation windows).
- Reviews are assumed to resolve correctly in simulation.
- Costs are explicit assumptions in abstract monetary units; the threshold
  explorer shows how conclusions move when they change.
- The API keeps per-customer history in memory (MVP). Production would use
  an online feature store.

## Reproducibility

Fixed seeds everywhere: the dataset, splits and metrics regenerate
identically with the commands above.
