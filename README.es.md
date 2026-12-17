# fdf — Detección de fraude transaccional en tiempo real

[English](README.md) | **Español**

Una plataforma de pagos debe decidir, en el momento de cada transacción, si
**aprobarla**, **revisarla** o **bloquearla**. Aprobar el fraude pierde dinero;
bloquear clientes legítimos pierde ventas y confianza. Este proyecto construye
toda la pila que responde una pregunta de negocio:

> ¿Podemos detectar transacciones fraudulentas en el momento de la operación,
> minimizando las pérdidas sin bloquear innecesariamente clientes legítimos?

Es un prototipo integral y reproducible entrenado con **datos sintéticos**
generados causalmente por entidades cliente/comercio (sin datos reales de
pagos).

## Aspectos destacados

- **Diseño centrado en la decisión.** Los modelos *ordenan* el riesgo; una
  política de costos separada decide. Los thresholds salen de una curva de
  costo (fraude no detectado = 100% del monto + fee, bloquear una operación
  legítima = 10% del monto, cada revisión manual = costo fijo), no del
  default 0,5.
- **Honestidad temporal.** División temporal train/validación/test más
  evaluación **walk-forward** expansiva — nunca una división aleatoria,
  nunca fuga del futuro.
- **Puntajes calibrados.** El modelo ganador se calibra (sigmoid) sobre un
  segmento temporal antes de que cualquier lógica de costos toque sus
  probabilidades.
- **Resultados medidos** (segmento de test, política simulada): 0 operaciones
  legítimas bloqueadas, 96,9% del dinero fraudulento detectado (bloqueado o
  atrapado en revisión), 2,3% de las operaciones enviadas a revisión y ~94%
  menos costo esperado que aprobar todo, bajo los supuestos de costo
  declarados.

## Resultados en síntesis

Comparación de modelos por PR-AUC (métrica principal; la accuracy no dice
nada con prevalencia de fraude de 0,5%):

| Modelo | PR-AUC en validación | PR-AUC en test | Walk-forward (media) |
| --- | --- | --- | --- |
| **XGBoost** | **0,855** | **0,874** | **0,859 ± 0,022** |
| Random Forest | 0,845 | 0,861 | 0,853 ± 0,014 |
| Logistic Regression | 0,519 | 0,551 | 0,545 ± 0,021 |
| Isolation Forest (chequeo no supervisado) | 0,078 | 0,121 | 0,095 ± 0,023 |
| Regla de negocio (monto > 3× el promedio) | 0,035 | 0,062 | 0,049 ± 0,017 |

Política elegida (desde la curva de costo, con la capacidad de revisión
topeada en 3%): aprobar por debajo de 0,001 · revisar en [0,001; 0,7913) ·
bloquear desde 0,7913 (probabilidades calibradas). La sensibilidad de las
zonas al costo del falso positivo (5% / 10% / 25%) fue plana: la conclusión
no depende de ese supuesto. Una regla dura de vaciamiento (bloquear a quien
gasta ≥80% de su saldo disponible) fue evaluada y **rechazada** con datos
(precision de 3,4%); las reglas duras sobrevivientes solo escalan operaciones
sospechosas a revisión.

Latencia de la API (servidor real, scoring fila por fila): p95 ≈ 31 ms
interno.

## Inicio rápido

Requiere Python 3.11+ y [uv](https://docs.astral.sh/uv/). Desde la raíz del repositorio:

```bash
uv sync --extra ml --extra api --extra dashboard --extra dev
```

Esto crea un entorno aislado `.venv` (lockfile: `uv.lock`) con todas las
dependencias adentro: nada toca tu Python global. Antepone `uv run` a los
comandos siguientes.

### 1. Generar el dataset sintético (~20 s para 500.000 filas)

```bash
uv run python -m src.generate --rows 500000 --fraud-rate 0.005 --seed 42 --output data/transactions.csv
```

### 2. Entrenar y comparar modelos (varios minutos, incluye walk-forward)

```bash
uv run python -m src.train --data data/transactions.csv --walk-forward-folds 4
```

### 3. Calibrar y elegir las zonas de decisión

```bash
uv run python -m src.policy --data data/transactions.csv
```

### 4. Levantar la API de scoring

```bash
uv run python -m src.api --port 8000
curl http://127.0.0.1:8000/health
curl -X POST http://127.0.0.1:8000/score -H "Content-Type: application/json" -d '{...}'
```

`POST /score` devuelve exactamente `{"score", "decision", "model_version"}`.

### 5. Levantar el dashboard (tema oscuro, inglés por defecto, switch a español)

```bash
uv run streamlit run dashboard.py
```

### Tests

```bash
uv run python -m unittest discover -s tests
# o bien
uv run pytest -q
```

## Cómo funciona, fase por fase

| Fase | Qué | Idea clave |
| --- | --- | --- |
| 1 · Datos | `src/generate.py` | Generador secuencial por entidades con estado rodante; solo agregadas causales (trailing); seis arquetipos de fraude, incluido uno deliberadamente sutil |
| 2 · Modelos | `src/train.py`, `src/evaluate.py` | XGBoost vs. Random Forest vs. Logistic Regression vs. regla baseline vs. Isolation Forest, con el mismo split temporal y las mismas features para todos |
| 3 · Negocio | `src/policy.py` | Calibración temporal, curva de costo, zonas aprobar/revisar/bloquear bajo tope de capacidad de revisión, reglas duras evaluadas (no asumidas), simulación en test |
| 4 · API | `src/api.py` | FastAPI sirviendo el artefacto calibrado + política versionada; validación estricta del payload; estado causal por cliente en memoria (MVP) |
| 5 · Dashboard | `dashboard.py` | Operación, impacto de negocio y explorador interactivo de thresholds sobre la simulación offline; incluye guía de cómo leerlo |

## Estructura del repositorio

```
src/
  generate.py   generador sintético causal de datos
  features.py   feature engineering causal (solo pasado)
  train.py      comparación de modelos (temporal + walk-forward)
  evaluate.py   métricas PR-AUC y de negocio, cortes temporales
  policy.py     calibración, zonas por costo, reglas duras, simulación
  api.py        servicio de scoring con FastAPI
dashboard.py    dashboard de decisión en Streamlit (dark, EN/ES)
.streamlit/     configuración de tema del dashboard (oscuro por defecto)
tests/          tests unitarios/de integración de cada fase
data/  models/  generados en ejecución (ignorados por git)
```

## Limitaciones (declaradas, no escondidas)

- Los datos son sintéticos: el **método** transfiere, los números exactos no.
  Acá las etiquetas son perfectas e instantáneas; en la realidad las
  etiquetas de fraude llegan tarde y con ruido (el diseño simula ese delay
  con ventanas de maduración).
- Se asume que las revisiones se resuelven correctamente en la simulación.
- Los costos son supuestos explícitos en unidades monetarias abstractas; el
  explorador de thresholds muestra cómo se mueven las conclusiones cuando
  cambian.
- La API mantiene el historial por cliente en memoria (MVP). En producción
  provendría de un feature store en línea.

## Reproducibilidad

Semillas fijas en todo el pipeline: el dataset, las divisiones y las
métricas se regeneran idénticos con los comandos de arriba.
