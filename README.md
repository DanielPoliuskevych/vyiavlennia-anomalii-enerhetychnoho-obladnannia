# ⚡ Energy Anomaly Detection MVP

> Інтелектуальний метод виявлення аномалій у роботі енергетичного об'єкта за даними моніторингу
>
> Магістерська робота — MVP-система на FastAPI + SQLite + Quantile GBR

---

## Архітектура

```
┌──────────────────────────────────────────────────────────┐
│                  HTTP Clients                             │
│          Browser Dashboard   /   Swagger /docs            │
└─────────────────────┬────────────────────────────────────┘
                      │
┌─────────────────────▼────────────────────────────────────┐
│                FastAPI (main.py)                          │
│                                                          │
│  /ingest  →  fetch_carbon_intensity()  (chunked)         │
│  /stats   →  gap analysis, null counts                   │
│  /train   →  GBR q05 / q50 / q95  →  ./models/          │
│  /score   →  predict → anomaly_score → events            │
│  /events  →  list anomaly events                         │
│  /series  →  scored time series for charts               │
│  /        →  static dashboard (static/index.html)        │
└──────────┬────────────────────┬─────────────────────────┘
           │                    │
   ┌───────▼───────┐   ┌───────▼──────────────────────┐
   │  SQLite DB    │   │  ./models/                    │
   │               │   │  gbr_q05.joblib               │
   │  raw_points   │   │  gbr_q50.joblib               │
   │  scored_pts   │   │  gbr_q95.joblib               │
   │  events       │   │  meta.json                    │
   └───────────────┘   └──────────────────────────────┘
           │
   ┌───────▼────────────────────────────────┐
   │  api.carbonintensity.org.uk            │
   │  (GB National Grid, 30-min intervals)  │
   └────────────────────────────────────────┘
```

## Структура файлів

```
energy_anomaly/
├── main.py                  ← Весь FastAPI-додаток
├── requirements.txt
├── README.md
├── energy_anomaly.db        ← SQLite (авто-створюється)
├── models/
│   ├── gbr_q05.joblib       ← Quantile q=0.05
│   ├── gbr_q50.joblib       ← Quantile q=0.50 (медіана)
│   ├── gbr_q95.joblib       ← Quantile q=0.95
│   └── meta.json            ← Імена features, гіперпараметри
└── static/
    └── index.html           ← Дашборд (Chart.js)
```

---

## Швидкий старт

```bash
pip install -r requirements.txt
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

- Дашборд:  http://localhost:8000
- Swagger:  http://localhost:8000/docs
- ReDoc:    http://localhost:8000/redoc

---

## Покроковий воркфлоу

### Крок 1 — Завантаження даних

```
POST /ingest?from_dt=2022-01-01T00:00Z&to_dt=2024-01-01T00:00Z
```

- Джерело: **UK Carbon Intensity API** (`api.carbonintensity.org.uk`)
- Метрика: вуглецева інтенсивність електромережі (gCO₂eq/kWh), інтервал 30 хв
- API-ліміт 30 днів → автоматичне розбиття на чанки
- Дедуплікація по `ts_from`

### Крок 2 — Статистика якості даних

```
GET /stats
```

Повертає: кількість точок, діапазон, null-значення, часові розриви.

### Крок 3 — Навчання моделі

```
POST /train?n_estimators=300&learning_rate=0.05&max_depth=4
```

або з вікном:
```
POST /train?from_dt=2022-01-01T00:00Z&to_dt=2023-06-01T00:00Z&n_estimators=500
```

Навчаються **3 окремі Quantile GBR**:
| Модель | alpha | Роль |
|--------|-------|------|
| q05 | 0.05 | Нижня межа PI (5-й перцентиль) |
| q50 | 0.50 | Медіанний прогноз |
| q95 | 0.95 | Верхня межа PI (95-й перцентиль) |

### Крок 4 — Детекція аномалій

```
POST /score?from_dt=2024-01-01T00:00Z&to_dt=2024-03-01T00:00Z&min_event_len=2
```

### Крок 5 — Перегляд результатів

```
GET /events          # список подій, відсортованих за severity
GET /series?from_dt=2024-01-01T00:00Z&to_dt=2024-02-01T00:00Z
```

---

## ML-метод: Quantile Regression + Anomaly Scoring

### Чому Quantile GBR?

`GradientBoostingRegressor(loss='quantile', alpha=α)` мінімізує **pinball loss**:

```
L_α(y, ŷ) = α·max(y−ŷ, 0) + (1−α)·max(ŷ−y, 0)
```

Це дає **калібровані** прогностичні інтервали: в нормі ~90% реальних значень
лежать між q05 та q95.

### Feature Engineering (30-хвилинний ряд)

| Feature | Опис |
|---------|------|
| hour, dow, month | Часові ознаки |
| hour_sin, hour_cos, dow_sin | Циклічне кодування |
| lag_1 | 30 хв тому |
| lag_2 | 1 год тому |
| lag_48 | 24 год тому |
| lag_96 | 48 год тому |
| roll_mean_48, roll_std_48 | Ковзне середнє/ст.відх. за 24 год |
| roll_mean_96 | Ковзне середнє за 48 год |

Всі лаги та роллінги зсунуті (`.shift(1)`) — **витоку даних немає**.

### Формула аномальності

```
excess_above = max(y_actual − q95, 0)
excess_below = max(q05 − y_actual, 0)
width        = max(q95 − q05, ε)
score        = (excess_above + excess_below) / width
```

- **score = 0** → спостереження всередині PI (норма)
- **score > 0** → спостереження за межею PI; значення = кількість "ширин інтервалу" відхилення
- **score > 1** → дуже сильна аномалія

### Групування у події

Послідовні точки з `score > threshold` (за замовчуванням 0) та довжиною ≥ `min_event_len`
об'єднуються в **Event** з:
- `severity` = сума score по всій події
- `max_score` = максимальний score
- `duration_min` = кількість точок × 30 хв

---

## Приклади для Swagger

| Параметр | Навчання (1 рік) | Скорінг |
|----------|-----------------|---------|
| from_dt | `2022-01-01T00:00Z` | `2024-01-01T00:00Z` |
| to_dt | `2023-12-31T23:30Z` | `2024-03-31T23:30Z` |

**Мінімум для навчання**: ~2 тижні (потрібно 500 рядків після feature prep).
**Рекомендовано**: 6-12 місяців history для хороших інтервалів.

---

## База даних (SQLite)

### raw_points
| Поле | Тип | Опис |
|------|-----|------|
| ts_from | DateTime | Початок 30-хв інтервалу (UTC, unique) |
| ts_to | DateTime | Кінець інтервалу |
| y_actual | Float | Фактична вуглецева інтенсивність |
| y_forecast_external | Float | Прогноз API |
| y_index | String | Категорія (low/moderate/high/very high) |

### scored_points
| Поле | Тип | Опис |
|------|-----|------|
| ts | DateTime | Часова мітка |
| y | Float | Факт |
| yhat | Float | Прогноз моделі (q50) |
| q05, q95 | Float | Межі PI |
| score | Float | Anomaly score |
| is_anomaly | Integer | 0/1 прапор |

### events
| Поле | Тип | Опис |
|------|-----|------|
| start_ts, end_ts | DateTime | Межі події |
| points | Integer | Кількість точок |
| severity | Float | Сумарний score |
| max_score | Float | Пік відхилення |
