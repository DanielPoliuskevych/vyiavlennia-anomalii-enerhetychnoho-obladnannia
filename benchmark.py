from __future__ import annotations

import os, io, json
from datetime import datetime, timezone, timedelta
from typing import Optional, List, Dict, Any

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query, UploadFile, File
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from sqlalchemy import create_engine, String, Integer, Float, DateTime, select, delete, func
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker
from sklearn.ensemble import GradientBoostingRegressor, IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPRegressor
import joblib


DB_URL = os.getenv('DB_URL', 'sqlite:///./skab_anomaly.db')
MODEL_DIR = os.getenv('MODEL_DIR', './models')
os.makedirs(MODEL_DIR, exist_ok=True)

_HERE = os.path.dirname(os.path.abspath(__file__))
_STATIC = os.path.join(_HERE, 'static')

SENSORS = [
    ('Accelerometer1RMS', 'acc1'),
    ('Accelerometer2RMS', 'acc2'),
    ('Current', 'current'),
    ('Pressure', 'pressure'),
    ('Temperature', 'temp'),
    ('Thermocouple', 'thermo'),
    ('Voltage', 'voltage'),
    ('Volume Flow RateRMS', 'flowrate'),
]
SENSOR_NAMES = [s[0] for s in SENSORS]
SENSOR_COLS = [s[1] for s in SENSORS]
PRIMARY = 'acc1'

# Fallback when training metadata is unavailable.
SENSOR_WEIGHTS_DEFAULT = {
    'acc1': 1.5, 'acc2': 1.5, 'current': 1.0, 'pressure': 1.3,
    'temp': 0.8, 'thermo': 0.8, 'voltage': 0.8, 'flowrate': 1.3,
}


def load_sensor_weights() -> dict:
    meta_p = os.path.join(MODEL_DIR, 'meta.json')
    if os.path.exists(meta_p):
        meta = json.load(open(meta_p, 'r'))
        if 'sensor_weights' in meta:
            return meta['sensor_weights']
    return SENSOR_WEIGHTS_DEFAULT


ENGINE = create_engine(DB_URL, future=True, connect_args={'check_same_thread': False})
SessionLocal = sessionmaker(bind=ENGINE, autoflush=False, autocommit=False, future=True)

SHORT_LAGS = [1, 2, 5, 10, 20]
SHORT_WINDOW = 20
LONG_WINDOW = 120
TREND_WINDOW = 60


class Base(DeclarativeBase):
    pass


class RawPoint(Base):
    __tablename__ = 'raw_points'

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    ts_from: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True, unique=True)
    ts_to: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    source_file: Mapped[Optional[str]] = mapped_column(String(128), nullable=True)
    acc1: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    acc2: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    current: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    pressure: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    temp: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    thermo: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    voltage: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    flowrate: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    label: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    y_index: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)


class ScoredPoint(Base):
    __tablename__ = 'scored_points'

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    ts: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)
    source_file: Mapped[Optional[str]] = mapped_column(String(128), nullable=True)
    y: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    yhat: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    q05: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    q95: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    score: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    is_anomaly: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    label: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)


class Event(Base):
    __tablename__ = 'events'

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    start_ts: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)
    end_ts: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)
    points: Mapped[int] = mapped_column(Integer)
    severity: Mapped[float] = mapped_column(Float)
    max_score: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    source_file: Mapped[Optional[str]] = mapped_column(String(128), nullable=True)
    anomaly_type: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)


Base.metadata.create_all(ENGINE)


def _slope(arr):
    n = len(arr)
    if n < 3:
        return 0.0
    x = np.arange(n, dtype=float) - n / 2
    d = float((x * x).sum())
    return float((x * arr).sum() / d) if d > 0 else 0.0


def make_features(df, col):
    s = df[col].copy()
    n = len(s)
    p = col
    feats = {}

    for lag in SHORT_LAGS:
        feats[f'{p}_lag{lag}'] = s.shift(lag).values

    roll_s = s.rolling(SHORT_WINDOW, min_periods=3)
    rm_s = roll_s.mean().shift(1)
    rs_s = roll_s.std(ddof=0).shift(1)
    feats[f'{p}_rmean{SHORT_WINDOW}'] = rm_s.values
    feats[f'{p}_rstd{SHORT_WINDOW}'] = rs_s.values
    feats[f'{p}_rmax{SHORT_WINDOW}'] = roll_s.max().shift(1).values
    feats[f'{p}_rmin{SHORT_WINDOW}'] = roll_s.min().shift(1).values

    with np.errstate(divide='ignore', invalid='ignore'):
        feats[f'{p}_z{SHORT_WINDOW}'] = np.where(
            rs_s.values > 1e-09, (s.values - rm_s.values) / rs_s.values, 0.0
        )

    roll_l = s.rolling(LONG_WINDOW, min_periods=10)
    rm_l = roll_l.mean().shift(1)
    rs_l = roll_l.std(ddof=0).shift(1)
    feats[f'{p}_rmean{LONG_WINDOW}'] = rm_l.values
    feats[f'{p}_rstd{LONG_WINDOW}'] = rs_l.values

    with np.errstate(divide='ignore', invalid='ignore'):
        feats[f'{p}_z{LONG_WINDOW}'] = np.where(
            rs_l.values > 1e-09, (s.values - rm_l.values) / rs_l.values, 0.0
        )

    slopes = np.zeros(n)
    arr = s.values
    for i in range(TREND_WINDOW, n):
        slopes[i] = _slope(arr[i - TREND_WINDOW:i])
    slopes = np.roll(slopes, 1)
    slopes[0] = 0.0
    feats[f'{p}_slope{TREND_WINDOW}'] = slopes

    dev = s.values - rm_l.values
    cusum = np.zeros(n)
    for i in range(1, n):
        v = dev[i] if np.isfinite(dev[i]) else 0.0
        cusum[i] = max(0.0, cusum[i - 1] + v)
    cusum = np.roll(cusum, 1)
    cusum[0] = 0.0
    feats[f'{p}_cusum'] = cusum

    return pd.DataFrame(feats, index=df.index)


def model_path(col, alpha):
    return os.path.join(MODEL_DIR, f'gbr_{col}_q{int(alpha * 100):02d}.joblib')


def save_model(m, col, alpha):
    joblib.dump(m, model_path(col, alpha))


def load_model(col, alpha):
    p = model_path(col, alpha)
    if not os.path.exists(p):
        raise HTTPException(400, f'Model {col} not found. POST /train first.')
    return joblib.load(p)


def models_ready():
    return all(
        os.path.exists(model_path(c, a))
        for c in SENSOR_COLS for a in [0.05, 0.5, 0.95]
    )


def compute_metrics(labels, preds):
    tp = int(np.sum((preds == 1) & (labels == 1)))
    fp = int(np.sum((preds == 1) & (labels == 0)))
    fn = int(np.sum((preds == 0) & (labels == 1)))
    pr = tp / (tp + fp) if tp + fp > 0 else 0.0
    rc = tp / (tp + fn) if tp + fn > 0 else 0.0
    f1 = 2 * pr * rc / (pr + rc) if pr + rc > 0 else 0.0
    return {
        'tp': tp, 'fp': fp, 'fn': fn,
        'precision': round(pr, 4), 'recall': round(rc, 4), 'f1': round(f1, 4),
    }


def fmt_ts(dt):
    if dt is None:
        return None
    return dt.astimezone(timezone.utc).replace(microsecond=0).isoformat().replace('+00:00', 'Z')


def _naive_utc(dt):
    if dt.tzinfo is not None:
        dt = dt.astimezone(timezone.utc).replace(tzinfo=None)
    return dt.replace(microsecond=0)


def _f(row, col):
    v = row.get(col) if isinstance(row, dict) else getattr(row, col, None)
    return float(v) if v is not None and pd.notna(v) else None


def parse_skab_csv(content, filename):
    text = content.decode('utf-8', errors='replace')
    df = pd.read_csv(io.StringIO(text), sep=';', parse_dates=['datetime'])
    df.columns = [c.strip() for c in df.columns]

    if 'datetime' not in df.columns:
        raise HTTPException(400, f'{filename}: no datetime column')

    label = pd.Series(np.zeros(len(df), dtype=int))
    if 'anomaly' in df.columns:
        label = df['anomaly'].fillna(0).astype(int)
    if 'changepoint' in df.columns:
        label = np.maximum(label, df['changepoint'].fillna(0).astype(int))

    col_map = {
        'Accelerometer1RMS': 'acc1', 'Accelerometer2RMS': 'acc2',
        'Current': 'current', 'Pressure': 'pressure', 'Temperature': 'temp',
        'Thermocouple': 'thermo', 'Voltage': 'voltage', 'Volume Flow RateRMS': 'flowrate',
    }
    out = pd.DataFrame()
    out['ts'] = pd.to_datetime(df['datetime'], utc=True)
    for src, dst in col_map.items():
        out[dst] = pd.to_numeric(df.get(src, pd.Series(dtype=float)), errors='coerce')
    out['label'] = label.values
    out['source_file'] = filename
    return out.sort_values('ts').reset_index(drop=True)


def diagnose_event(
    event_sensor_scores: np.ndarray, score_arr_event: np.ndarray,
    grp: pd.DataFrame, start_i: int, end_i: int,
) -> dict:
    """Estimate the fault type from sensor contributions and event shape."""
    n_event = end_i - start_i + 1
    mean_scores = event_sensor_scores[start_i:end_i + 1].mean(axis=0)
    total = mean_scores.sum()
    if total < 1e-09:
        return {'fault_type': 'unknown', 'top_sensors': [], 'confidence': 0.0}

    contrib = {col: float(mean_scores[si]) / total for si, col in enumerate(SENSOR_COLS)}
    top = sorted(contrib.items(), key=lambda x: x[1], reverse=True)[:3]
    top_sensors = [
        {'sensor': SENSORS[SENSOR_COLS.index(k)][0], 'contribution': round(v, 3)}
        for k, v in top if v > 0.05
    ]

    SENSOR_WEIGHTS = load_sensor_weights()
    acc_contrib = contrib.get('acc1', 0) + contrib.get('acc2', 0)
    press_contrib = contrib.get('pressure', 0)
    flow_contrib = contrib.get('flowrate', 0)
    hydro_contrib = press_contrib + flow_contrib
    file_len = len(grp)
    duration_ratio = n_event / max(file_len, 1)

    acc_vals = grp['acc1'].iloc[start_i:end_i + 1].values.astype(float)
    acc_valid = acc_vals[np.isfinite(acc_vals)]
    if len(acc_valid) > 5:
        x = np.arange(len(acc_valid), dtype=float) - len(acc_valid) / 2
        denom = float((x * x).sum())
        acc_slope = abs(float((x * acc_valid).sum() / denom)) if denom > 0 else 0.0
        acc_std = float(np.std(acc_valid))
        norm_slope = acc_slope / max(acc_std, 1e-09)
    else:
        norm_slope = 0.0

    event_scores = score_arr_event[start_i:end_i + 1]
    peak_to_mean = float(np.max(event_scores)) / max(float(np.mean(event_scores)), 1e-09)
    acc_balance = 1.0 - abs(contrib.get('acc1', 0) - contrib.get('acc2', 0))
    both_acc_dominant = acc_contrib > 0.85 and acc_balance > 0.8
    mean_score_level = float(np.mean(event_scores))

    # Rule-based diagnosis; confidence is not a calibrated probability.
    is_sharp = (
        peak_to_mean > 1.8 or both_acc_dominant or mean_score_level > 3.0
        or (norm_slope > 0.15 and duration_ratio < 0.75)
    )
    if acc_contrib > 0.55:
        if is_sharp:
            fault_type = 'rotor_imbalance_sharp'
            confidence = min(1.0, acc_contrib * 1.2)
        else:
            fault_type = 'rotor_imbalance_linear'
            confidence = min(1.0, acc_contrib * 1.1)
    elif acc_contrib > 0.35 and hydro_contrib > 0.25:
        fault_type = 'cavitation'
        confidence = min(1.0, (acc_contrib + hydro_contrib) * 0.9)
    elif hydro_contrib > 0.45:
        fault_type = 'valve_or_leak'
        confidence = min(1.0, hydro_contrib * 1.1)
    else:
        fault_type = 'unknown'
        confidence = 0.3

    return {
        'fault_type': fault_type,
        'top_sensors': top_sensors,
        'confidence': round(confidence, 3),
    }


def _get_all_data_df(source_file=None):
    """Read observations, optionally filtered by source file."""
    with SessionLocal() as session:
        q = select(RawPoint).order_by(RawPoint.ts_from.asc())
        if source_file:
            q = q.where(RawPoint.y_index == source_file)
        rows = session.scalars(q).all()
    if not rows:
        return None

    data = {col: [getattr(r, col) for r in rows] for col in SENSOR_COLS}
    data['ts'] = [r.ts_from for r in rows]
    data['label'] = [r.label for r in rows]
    data['file'] = [r.y_index for r in rows]
    df = pd.DataFrame(data)
    df['ts'] = pd.to_datetime(df['ts'], utc=True)
    return df.sort_values('ts').reset_index(drop=True)


def _build_flat_features(df: pd.DataFrame) -> np.ndarray:
    """Combine sensor features and fill missing values with column medians."""
    parts = []
    for col in SENSOR_COLS:
        feat_df = make_features(df, col)
        parts.append(feat_df.values)
    X = np.hstack(parts)
    col_medians = np.nanmedian(X, axis=0)
    nan_mask = np.isnan(X)
    X[nan_mask] = np.take(col_medians, np.where(nan_mask)[1])
    return X


def _run_proposed_adaptive(
    df_train: pd.DataFrame, df_eval: pd.DataFrame,
    score_threshold: float = 0.1,
) -> Dict[str, Any]:
    """Evaluate saved quantile models with loss-based sensor weights."""
    all_parts = []
    for fname, grp in df_eval.groupby('file', sort=False):
        grp = grp.sort_values('ts').reset_index(drop=True).copy()
        n = len(grp)
        sensor_scores = np.zeros((n, len(SENSOR_COLS)))
        sw = load_sensor_weights()

        for si, col in enumerate(SENSOR_COLS):
            col_data = grp[col]
            if col_data.isna().all():
                continue
            try:
                m05 = load_model(col, 0.05)
                m50 = load_model(col, 0.5)
                m95 = load_model(col, 0.95)
            except HTTPException:
                continue

            X_df = make_features(grp, col)
            feat_ok = X_df.notna().all(axis=1) & col_data.notna()
            idx = np.where(feat_ok.values)[0]
            if len(idx) == 0:
                continue

            X = X_df.values
            q0a = np.full(n, np.nan)
            q9a = np.full(n, np.nan)
            q0a[idx] = m05.predict(X[idx])
            q9a[idx] = m95.predict(X[idx])
            y_true = col_data.values.astype(float)
            sig_scale = max(float(np.nanmean(np.abs(y_true))) * 0.05, 1e-06)
            width = np.maximum(q9a - q0a, sig_scale)
            above = np.maximum(y_true - q9a, 0.0)
            below = np.maximum(q0a - y_true, 0.0)
            sc = np.where(np.isnan(q0a), 0.0, (above + below) / width)
            sensor_scores[:, si] = np.clip(sc, 0.0, 10.0) * sw[col]

        mw = max(load_sensor_weights().values())
        grp['_score'] = sensor_scores.max(axis=1) / mw
        all_parts.append(grp)

    df_s = pd.concat(all_parts, ignore_index=True).sort_values('ts').reset_index(drop=True)
    score_arr = df_s['_score'].values
    is_anomaly = (score_arr > score_threshold).astype(int)
    labels = df_s['label'].fillna(0).astype(int).values
    return compute_metrics(labels, is_anomaly)


def _run_equal_weights(
    df_train: pd.DataFrame, df_eval: pd.DataFrame,
    score_threshold: float = 0.1,
) -> Dict[str, Any]:
    """Evaluate saved quantile models with equal sensor weights."""
    all_parts = []
    for fname, grp in df_eval.groupby('file', sort=False):
        grp = grp.sort_values('ts').reset_index(drop=True).copy()
        n = len(grp)
        sensor_scores = np.zeros((n, len(SENSOR_COLS)))

        for si, col in enumerate(SENSOR_COLS):
            col_data = grp[col]
            if col_data.isna().all():
                continue
            try:
                m05 = load_model(col, 0.05)
                m95 = load_model(col, 0.95)
            except HTTPException:
                continue

            X_df = make_features(grp, col)
            feat_ok = X_df.notna().all(axis=1) & col_data.notna()
            idx = np.where(feat_ok.values)[0]
            if len(idx) == 0:
                continue

            X = X_df.values
            q0a = np.full(n, np.nan)
            q9a = np.full(n, np.nan)
            q0a[idx] = m05.predict(X[idx])
            q9a[idx] = m95.predict(X[idx])
            y_true = col_data.values.astype(float)
            sig_scale = max(float(np.nanmean(np.abs(y_true))) * 0.05, 1e-06)
            width = np.maximum(q9a - q0a, sig_scale)
            above = np.maximum(y_true - q9a, 0.0)
            below = np.maximum(q0a - y_true, 0.0)
            sc = np.where(np.isnan(q0a), 0.0, (above + below) / width)
            sensor_scores[:, si] = np.clip(sc, 0.0, 10.0) * 1.0

        grp['_score'] = sensor_scores.max(axis=1)
        all_parts.append(grp)

    df_s = pd.concat(all_parts, ignore_index=True).sort_values('ts').reset_index(drop=True)
    score_arr = df_s['_score'].values
    is_anomaly = (score_arr > score_threshold).astype(int)
    labels = df_s['label'].fillna(0).astype(int).values
    return compute_metrics(labels, is_anomaly)


def _run_isolation_forest(
    df_train: pd.DataFrame, df_eval: pd.DataFrame,
    contamination: float = 0.1,
) -> Dict[str, Any]:
    """Fit Isolation Forest on normal observations and evaluate it."""
    df_tr_normal = df_train[df_train['label'] == 0].copy()
    X_train = _build_flat_features(df_tr_normal)
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)

    clf = IsolationForest(
        n_estimators=200, contamination=contamination,
        random_state=42, n_jobs=-1,
    )
    clf.fit(X_train)

    X_eval = scaler.transform(_build_flat_features(df_eval))
    preds = (clf.predict(X_eval) == -1).astype(int)
    labels = df_eval['label'].fillna(0).astype(int).values
    return compute_metrics(labels, preds)


def _run_ff_autoencoder(
    df_train: pd.DataFrame, df_eval: pd.DataFrame,
    threshold_quantile: float = 0.95, epochs: int = 30, batch_size: int = 256,
) -> Dict[str, Any]:
    """Fit an MLP autoencoder and threshold its reconstruction error."""
    try:
        from sklearn.neural_network import MLPRegressor
    except ImportError:
        return {'error': 'sklearn not available'}

    df_tr_normal = df_train[df_train['label'] == 0].copy()
    X_train_raw = _build_flat_features(df_tr_normal)
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train_raw)

    ae = MLPRegressor(
        hidden_layer_sizes=(64, 32, 64), activation='relu', solver='adam',
        max_iter=epochs, batch_size=batch_size, random_state=42,
        early_stopping=True, validation_fraction=0.1,
        n_iter_no_change=5, tol=0.0001,
    )
    ae.fit(X_train, X_train)

    recon_train = ae.predict(X_train)
    err_train = np.mean((X_train - recon_train) ** 2, axis=1)
    threshold = float(np.quantile(err_train, threshold_quantile))

    X_eval_raw = _build_flat_features(df_eval)
    X_eval = scaler.transform(X_eval_raw)
    recon_eval = ae.predict(X_eval)
    err_eval = np.mean((X_eval - recon_eval) ** 2, axis=1)
    is_anomaly = (err_eval > threshold).astype(int)
    labels = df_eval['label'].fillna(0).astype(int).values
    return compute_metrics(labels, is_anomaly)


def _run_lstm_autoencoder(
    df_train: pd.DataFrame, df_eval: pd.DataFrame,
    seq_len: int = 30, threshold_quantile: float = 0.95, epochs: int = 20,
) -> Dict[str, Any]:
    """Use an MLP on flattened windows; the legacy name does not denote an LSTM."""
    try:
        from sklearn.neural_network import MLPRegressor
    except ImportError:
        return {'error': 'sklearn not available'}

    def _raw_matrix(df):
        return df[SENSOR_COLS].fillna(method='ffill').fillna(0).values.astype(float)

    df_tr_normal = df_train[df_train['label'] == 0].copy()
    X_tr_raw = _raw_matrix(df_tr_normal)
    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X_tr_raw)
    n_feat = X_tr.shape[1]

    def _make_windows(X, sl):
        if len(X) <= sl:
            return (np.empty((0, sl * n_feat)), np.empty((0, sl * n_feat)))
        inp = np.array([X[i:i + sl].flatten() for i in range(len(X) - sl)])
        tgt = inp.copy()
        return (inp, tgt)

    X_inp, X_tgt = _make_windows(X_tr, seq_len)
    if len(X_inp) < 10:
        return {'error': 'Not enough training windows'}

    ae = MLPRegressor(
        hidden_layer_sizes=(128, 32, 128), activation='relu', solver='adam',
        max_iter=epochs, batch_size=min(256, len(X_inp)), random_state=42,
        early_stopping=True, validation_fraction=0.1,
        n_iter_no_change=5, tol=0.0001,
    )
    ae.fit(X_inp, X_tgt)

    recon_tr = ae.predict(X_inp)
    err_tr = np.mean((X_inp - recon_tr) ** 2, axis=1)
    threshold = float(np.quantile(err_tr, threshold_quantile))

    X_ev_raw = _raw_matrix(df_eval)
    X_ev = scaler.transform(X_ev_raw)
    X_ev_inp, _ = _make_windows(X_ev, seq_len)
    n_total = len(df_eval)
    err_eval = np.full(n_total, 0.0)

    if len(X_ev_inp) > 0:
        recon_ev = ae.predict(X_ev_inp)
        win_err = np.mean((X_ev_inp - recon_ev) ** 2, axis=1)
        for wi, e in enumerate(win_err):
            err_eval[wi + seq_len] = e

    is_anomaly = (err_eval > threshold).astype(int)
    labels = df_eval['label'].fillna(0).astype(int).values
    return compute_metrics(labels, is_anomaly)


app = FastAPI(title='Anomaly Detection SKAB', version='5.0.0')
if os.path.exists(_STATIC):
    app.mount('/static', StaticFiles(directory=_STATIC), name='static')


@app.post('/benchmark', tags=['Comparison'])
def benchmark(
    train_file: str = Query(
        'anomaly-free.csv', description='Source file for training (label=0 rows only)'
    ),
    eval_files: str = Query(
        ...,
        description='Comma-separated list of files to evaluate on, e.g. other5_imbalance_sharp.csv,other6_imbalance_linear.csv',
    ),
    score_threshold: float = Query(
        0.1, ge=0.0, description='Anomaly threshold for quantile-based methods'
    ),
    if_contamination: float = Query(
        0.1, ge=0.01, le=0.5, description='IsolationForest contamination parameter'
    ),
    ae_epochs: int = Query(30, ge=5, le=200, description='Autoencoder training epochs'),
    lstm_epochs: int = Query(20, ge=5, le=200, description='LSTM-AE training epochs'),
    lstm_seq_len: int = Query(30, ge=5, le=200, description='LSTM-AE sequence length'),
):
    """Compare five detectors. Train quantile models via /train first; other models are fitted here."""
    if not models_ready():
        raise HTTPException(
            400, 'Quantile models not found. Run POST /train?source_file=anomaly-free.csv first.'
        )

    eval_file_list = [f.strip() for f in eval_files.split(',') if f.strip()]
    if not eval_file_list:
        raise HTTPException(400, 'eval_files must contain at least one filename.')

    with SessionLocal() as session:
        q = (
            select(RawPoint).where(RawPoint.label == 0)
            .where(RawPoint.y_index == train_file).order_by(RawPoint.ts_from.asc())
        )
        rows_tr = session.scalars(q).all()
    if not rows_tr:
        raise HTTPException(
            400, f"No normal data for train_file='{train_file}'. POST /ingest first."
        )

    data_tr = {col: [getattr(r, col) for r in rows_tr] for col in SENSOR_COLS}
    data_tr['ts'] = [r.ts_from for r in rows_tr]
    data_tr['label'] = [r.label for r in rows_tr]
    data_tr['file'] = [r.y_index for r in rows_tr]
    df_train = pd.DataFrame(data_tr)
    df_train['ts'] = pd.to_datetime(df_train['ts'], utc=True)
    df_train = df_train.sort_values('ts').reset_index(drop=True)
    results_by_file = {}

    for eval_file in eval_file_list:
        with SessionLocal() as session:
            q = (
                select(RawPoint).where(RawPoint.y_index == eval_file)
                .order_by(RawPoint.ts_from.asc())
            )
            rows_ev = session.scalars(q).all()
        if not rows_ev:
            results_by_file[eval_file] = {'error': 'file not found in DB, run /ingest'}
            continue

        data_ev = {col: [getattr(r, col) for r in rows_ev] for col in SENSOR_COLS}
        data_ev['ts'] = [r.ts_from for r in rows_ev]
        data_ev['label'] = [r.label for r in rows_ev]
        data_ev['file'] = [r.y_index for r in rows_ev]
        df_eval = pd.DataFrame(data_ev)
        df_eval['ts'] = pd.to_datetime(df_eval['ts'], utc=True)
        df_eval = df_eval.sort_values('ts').reset_index(drop=True)

        has_gt = int((df_eval['label'].fillna(0) > 0).sum()) > 0
        if not has_gt:
            results_by_file[eval_file] = {'error': 'no ground-truth labels in this file'}
            continue

        file_results = {}
        try:
            file_results['proposed_adaptive'] = _run_proposed_adaptive(
                df_train, df_eval, score_threshold=score_threshold
            )
        except Exception as e:
            file_results['proposed_adaptive'] = {'error': str(e)}

        try:
            file_results['equal_weights'] = _run_equal_weights(
                df_train, df_eval, score_threshold=score_threshold
            )
        except Exception as e:
            file_results['equal_weights'] = {'error': str(e)}

        try:
            file_results['isolation_forest'] = _run_isolation_forest(
                df_train, df_eval, contamination=if_contamination
            )
        except Exception as e:
            file_results['isolation_forest'] = {'error': str(e)}

        try:
            file_results['ff_autoencoder'] = _run_ff_autoencoder(
                df_train, df_eval, epochs=ae_epochs
            )
        except Exception as e:
            file_results['ff_autoencoder'] = {'error': str(e)}

        try:
            file_results['lstm_autoencoder'] = _run_lstm_autoencoder(
                df_train, df_eval, seq_len=lstm_seq_len, epochs=lstm_epochs
            )
        except Exception as e:
            file_results['lstm_autoencoder'] = {'error': str(e)}

        results_by_file[eval_file] = file_results

    summary = []
    methods = [
        'proposed_adaptive', 'equal_weights', 'isolation_forest',
        'ff_autoencoder', 'lstm_autoencoder',
    ]
    for f in eval_file_list:
        if 'error' in results_by_file.get(f, {}):
            continue
        row = {'file': f}
        for m in methods:
            res = results_by_file[f].get(m, {})
            row[m + '_f1'] = res.get('f1', None)
        summary.append(row)

    return {
        'status': 'ok', 'train_file': train_file, 'eval_files': eval_file_list,
        'results_by_file': results_by_file, 'f1_summary': summary,
    }


@app.get('/', include_in_schema=False)
def root():
    idx = os.path.join(_STATIC, 'index.html')
    return FileResponse(idx) if os.path.exists(idx) else {'message': 'SKAB API /docs'}


@app.get('/health', tags=['System'])
def health():
    return {
        'status': 'ok',
        'models_ready': models_ready(),
        'sensors': {
            c: all(os.path.exists(model_path(c, a)) for a in [0.05, 0.5, 0.95])
            for c in SENSOR_COLS
        },
        'primary_signal': PRIMARY,
    }


@app.post('/ingest', tags=['Data'])
async def ingest(files: List[UploadFile] = File(...)):
    total_ins = total_skip = 0
    results = []

    with SessionLocal() as session:
        existing = set(
            _naive_utc(ts) for ts in session.scalars(select(RawPoint.ts_from)).all()
        )
        for upload in files:
            content = await upload.read()
            fname = upload.filename or 'unknown.csv'
            try:
                df = parse_skab_csv(content, fname)
            except HTTPException:
                raise
            except Exception as e:
                raise HTTPException(400, f'Parse error {fname}: {e}')

            ins = skip = 0
            for _, row in df.iterrows():
                ts = row['ts'].to_pydatetime()
                if ts.tzinfo is None:
                    ts = ts.replace(tzinfo=timezone.utc)
                key = _naive_utc(ts)
                if key in existing:
                    skip += 1
                    continue

                session.add(RawPoint(
                    ts_from=ts, ts_to=ts + timedelta(seconds=1), source_file=fname,
                    acc1=_f(row, 'acc1'), acc2=_f(row, 'acc2'),
                    current=_f(row, 'current'), pressure=_f(row, 'pressure'),
                    temp=_f(row, 'temp'), thermo=_f(row, 'thermo'),
                    voltage=_f(row, 'voltage'), flowrate=_f(row, 'flowrate'),
                    label=int(row['label']) if pd.notna(row.get('label')) else 0,
                    y_index=fname,
                ))
                existing.add(key)
                ins += 1

            total_ins += ins
            total_skip += skip
            results.append({'file': fname, 'inserted': ins, 'skipped': skip})
        session.commit()

    return {
        'status': 'ok', 'total_inserted': total_ins,
        'total_skipped': total_skip, 'files': results,
    }


@app.get('/stats', tags=['Data'])
def stats():
    with SessionLocal() as session:
        total = session.scalar(select(func.count()).select_from(RawPoint)) or 0
        min_ts = session.scalar(select(func.min(RawPoint.ts_from)))
        max_ts = session.scalar(select(func.max(RawPoint.ts_from)))
        scored = session.scalar(select(func.count()).select_from(ScoredPoint)) or 0
        events = session.scalar(select(func.count()).select_from(Event)) or 0
        gt = session.scalar(
            select(func.count()).select_from(RawPoint).where(RawPoint.label == 1)
        ) or 0
        from sqlalchemy import text as sat
        files = session.execute(sat(
            'SELECT y_index,COUNT(*) FROM raw_points GROUP BY y_index ORDER BY COUNT(*) DESC'
        )).fetchall()

    return {
        'raw_points': int(total), 'scored_points': int(scored), 'events': int(events),
        'range': {'from': fmt_ts(min_ts), 'to': fmt_ts(max_ts)},
        'ground_truth_anomalies': int(gt),
        'ground_truth_anomaly_pct': round(gt / total * 100, 2) if total else 0,
        'per_file': [{'file': r[0], 'rows': r[1]} for r in files],
        'sensors': SENSOR_NAMES, 'primary_signal': PRIMARY,
    }


@app.post('/train', tags=['ML'])
def train(
    source_file: Optional[str] = Query(
        None, description='Training file (recommended: anomaly-free.csv)'
    ),
    n_estimators: int = Query(300, ge=50, le=2000),
    learning_rate: float = Query(0.05, ge=0.005, le=0.3),
    max_depth: int = Query(4, ge=2, le=7),
    subsample: float = Query(0.8, ge=0.3, le=1.0),
):
    with SessionLocal() as session:
        q = select(RawPoint).where(RawPoint.label == 0).order_by(RawPoint.ts_from.asc())
        if source_file:
            q = q.where(RawPoint.y_index == source_file)
        rows = session.scalars(q).all()
    if not rows:
        raise HTTPException(400, 'No normal data (label=0). POST /ingest first.')

    data = {col: [getattr(r, col) for r in rows] for col in SENSOR_COLS}
    data['ts'] = [r.ts_from for r in rows]
    df = pd.DataFrame(data)
    df['ts'] = pd.to_datetime(df['ts'], utc=True)
    df = df.sort_values('ts').reset_index(drop=True)
    results = {}
    trained = []

    for col in SENSOR_COLS:
        mask = df[col].notna()
        df_s = df[mask].copy().reset_index(drop=True)
        if len(df_s) < 200:
            results[col] = {'skipped': True, 'reason': f'only {len(df_s)} rows'}
            continue

        X_df = make_features(df_s, col)
        valid = X_df.notna().all(axis=1) & df_s[col].notna()
        X = X_df[valid].values
        y = df_s.loc[valid, col].values
        if len(X) < 200:
            results[col] = {'skipped': True, 'reason': f'only {len(X)} after dropna'}
            continue

        sr = {}
        for alpha in [0.05, 0.5, 0.95]:
            m = GradientBoostingRegressor(
                loss='quantile', alpha=alpha, n_estimators=n_estimators,
                learning_rate=learning_rate, max_depth=max_depth, subsample=subsample,
                random_state=42, validation_fraction=0.1,
                n_iter_no_change=30, tol=0.0001,
            )
            m.fit(X, y)
            save_model(m, col, alpha)
            sr[f'q{int(alpha * 100):02d}'] = {
                'n_estimators_used': m.n_estimators_,
                'pinball_loss': round(float(m.train_score_[-1]), 5),
            }
        results[col] = sr
        trained.append(col)

    # Inverse mean quantile loss, normalized to a maximum weight of 1.5.
    sensor_weights = {}
    for col in SENSOR_COLS:
        if col not in results or 'skipped' in results[col]:
            sensor_weights[col] = 0.3
            continue
        losses = [
            results[col][f'q{int(a * 100):02d}']['pinball_loss']
            for a in [0.05, 0.5, 0.95] if f'q{int(a * 100):02d}' in results[col]
        ]
        mean_loss = float(np.mean(losses)) if losses else 1.0
        sensor_weights[col] = 1.0 / max(mean_loss, 1e-09)

    max_w = max(sensor_weights.values())
    sensor_weights = {k: round(v / max_w * 1.5, 4) for k, v in sensor_weights.items()}

    with open(os.path.join(MODEL_DIR, 'meta.json'), 'w') as fh:
        json.dump({
            'trained': trained, 'n_estimators': n_estimators,
            'learning_rate': learning_rate, 'max_depth': max_depth,
            'sensor_weights': sensor_weights,
        }, fh, indent=2)

    return {
        'status': 'trained', 'trained_sensors': trained, 'train_rows': len(df),
        'models': results, 'sensor_weights': sensor_weights,
    }


@app.post('/score', tags=['ML'])
def score(
    source_file: Optional[str] = Query(None, description='File to score. Empty = all files'),
    min_event_len: int = Query(3, ge=1, le=500),
    score_threshold: float = Query(0.1, ge=0.0, description='Anomaly threshold'),
):
    with SessionLocal() as session:
        q = select(RawPoint).order_by(RawPoint.ts_from.asc())
        if source_file:
            q = q.where(RawPoint.y_index == source_file)
        rows = session.scalars(q).all()
    if not rows:
        raise HTTPException(400, 'No data. POST /ingest first.')

    data = {col: [getattr(r, col) for r in rows] for col in SENSOR_COLS}
    data['ts'] = [r.ts_from for r in rows]
    data['label'] = [r.label for r in rows]
    data['file'] = [r.y_index for r in rows]
    df_all = pd.DataFrame(data)
    df_all['ts'] = pd.to_datetime(df_all['ts'], utc=True)
    all_parts = []

    for fname, grp in df_all.groupby('file', sort=False):
        grp = grp.sort_values('ts').reset_index(drop=True).copy()
        n = len(grp)
        sensor_scores = np.zeros((n, len(SENSOR_COLS)))
        SENSOR_WEIGHTS = load_sensor_weights()
        p_yhat = np.full(n, np.nan)
        p_q05 = np.full(n, np.nan)
        p_q95 = np.full(n, np.nan)

        for si, col in enumerate(SENSOR_COLS):
            col_data = grp[col]
            if col_data.isna().all():
                continue
            try:
                m05 = load_model(col, 0.05)
                m50 = load_model(col, 0.5)
                m95 = load_model(col, 0.95)
            except HTTPException:
                continue

            X_df = make_features(grp, col)
            feat_ok = X_df.notna().all(axis=1) & col_data.notna()
            idx = np.where(feat_ok.values)[0]
            if len(idx) == 0:
                continue

            X = X_df.values
            ya = np.full(n, np.nan)
            q0a = np.full(n, np.nan)
            q9a = np.full(n, np.nan)
            ya[idx] = m50.predict(X[idx])
            q0a[idx] = m05.predict(X[idx])
            q9a[idx] = m95.predict(X[idx])
            y_true = col_data.values.astype(float)
            sig_scale = max(float(np.nanmean(np.abs(y_true))) * 0.05, 1e-06)
            width = np.maximum(q9a - q0a, sig_scale)
            above = np.maximum(y_true - q9a, 0.0)
            below = np.maximum(q0a - y_true, 0.0)
            sc = np.where(np.isnan(q0a), 0.0, (above + below) / width)
            sensor_scores[:, si] = np.clip(sc, 0.0, 10.0) * SENSOR_WEIGHTS[col]

            if col == PRIMARY:
                p_yhat = ya.copy()
                p_q05 = q0a.copy()
                p_q95 = q9a.copy()

        mw = max(SENSOR_WEIGHTS.values())
        grp = grp.copy()
        grp['_score'] = sensor_scores.max(axis=1) / mw
        grp['_yhat'] = p_yhat
        grp['_q05'] = p_q05
        grp['_q95'] = p_q95
        for si2, col2 in enumerate(SENSOR_COLS):
            grp[f'_ss_{col2}'] = sensor_scores[:, si2]
        all_parts.append(grp)

    df_s = pd.concat(all_parts, ignore_index=True).sort_values('ts').reset_index(drop=True)
    score_arr = df_s['_score'].values
    is_anomaly = (score_arr > score_threshold).astype(int)
    labels = df_s['label'].fillna(0).astype(int).values
    times = df_s['ts'].dt.to_pydatetime().tolist()
    f_ts = df_s['ts'].iloc[0].to_pydatetime()
    t_ts = df_s['ts'].iloc[-1].to_pydatetime()

    with SessionLocal() as session:
        session.execute(
            delete(ScoredPoint).where(ScoredPoint.ts >= f_ts).where(ScoredPoint.ts <= t_ts)
        )
        session.execute(
            delete(Event).where(Event.start_ts >= f_ts).where(Event.end_ts <= t_ts)
        )
        for i in range(len(df_s)):
            yh = df_s['_yhat'].iloc[i]
            q0 = df_s['_q05'].iloc[i]
            q9 = df_s['_q95'].iloc[i]
            session.add(ScoredPoint(
                ts=times[i], source_file=df_s['file'].iloc[i],
                y=float(df_s[PRIMARY].iloc[i] or 0),
                yhat=float(yh) if np.isfinite(yh) else None,
                q05=float(q0) if np.isfinite(q0) else None,
                q95=float(q9) if np.isfinite(q9) else None,
                score=float(score_arr[i]), is_anomaly=int(is_anomaly[i]),
                label=int(labels[i]),
            ))

        ss_matrix = np.column_stack([df_s[f'_ss_{col}'].values for col in SENSOR_COLS])
        diagnostics = []
        ec = 0
        i = 0
        while i < len(is_anomaly):
            if is_anomaly[i]:
                j = i
                while j < len(is_anomaly) and is_anomaly[j]:
                    j += 1
                length = j - i
                if length >= min_event_len:
                    chunk = score_arr[i:j]
                    diag = diagnose_event(ss_matrix, score_arr, df_s, i, j - 1)
                    session.add(Event(
                        start_ts=times[i], end_ts=times[j - 1], points=length,
                        severity=float(np.sum(chunk)), max_score=float(np.max(chunk)),
                        source_file=df_s['file'].iloc[i], anomaly_type=diag['fault_type'],
                    ))
                    diagnostics.append({
                        'start_ts': fmt_ts(times[i]), 'points': length, **diag,
                    })
                    ec += 1
                i = j
            else:
                i += 1
        session.commit()

    has_gt = int(np.sum(labels > 0)) > 0
    return {
        'status': 'ok',
        'scored_points': len(df_s),
        'anomalous_points': int(is_anomaly.sum()),
        'events_created': ec,
        'score_summary': {
            'max': round(float(np.max(score_arr)), 4),
            'mean': round(float(np.mean(score_arr)), 4),
            'p95': round(float(np.percentile(score_arr, 95)), 4),
            'share_anomalous': round(float(np.mean(score_arr > score_threshold)) * 100, 2),
        },
        'fault_diagnostics': diagnostics,
        'metrics_vs_ground_truth': compute_metrics(labels, is_anomaly) if has_gt else None,
    }


@app.get('/metrics', tags=['ML'])
def metrics():
    with SessionLocal() as session:
        rows = session.scalars(select(ScoredPoint)).all()
    if not rows:
        raise HTTPException(400, 'No scored data.')

    labels = np.array([r.label or 0 for r in rows])
    preds = np.array([r.is_anomaly or 0 for r in rows])
    if not np.any(labels > 0):
        return {'message': 'No ground truth available'}
    return compute_metrics(labels, preds)


@app.get('/events', tags=['Results'])
def list_events(
    limit: int = Query(100, ge=1, le=1000),
    min_severity: float = Query(0.0),
    source_file: Optional[str] = Query(None),
):
    with SessionLocal() as session:
        q = (
            select(Event).where(Event.severity >= min_severity)
            .order_by(Event.severity.desc()).limit(limit)
        )
        if source_file:
            q = q.where(Event.source_file == source_file)
        rows = session.scalars(q).all()

    return [{
        'id': r.id, 'start_ts': fmt_ts(r.start_ts), 'end_ts': fmt_ts(r.end_ts),
        'points': r.points, 'severity': round(r.severity, 4),
        'max_score': round(r.max_score, 4) if r.max_score else None,
        'source_file': r.source_file, 'anomaly_type': r.anomaly_type,
    } for r in rows]


@app.get('/series', tags=['Results'])
def series(
    source_file: Optional[str] = Query(None),
    limit: int = Query(10000, ge=1, le=100000),
):
    with SessionLocal() as session:
        q = select(ScoredPoint).order_by(ScoredPoint.ts.asc()).limit(limit)
        if source_file:
            q = q.where(ScoredPoint.source_file == source_file)
        rows = session.scalars(q).all()

    return [{
        'ts': fmt_ts(r.ts),
        'y': round(r.y, 4) if r.y is not None else None,
        'yhat': round(r.yhat, 4) if r.yhat is not None else None,
        'q05': round(r.q05, 4) if r.q05 is not None else None,
        'q95': round(r.q95, 4) if r.q95 is not None else None,
        'score': round(r.score, 5) if r.score is not None else None,
        'is_anomaly': r.is_anomaly, 'label': r.label,
    } for r in rows]


@app.post('/reset', tags=['System'])
def reset(confirm: bool = Query(False)):
    if not confirm:
        return {'status': 'noop', 'hint': 'Add ?confirm=true'}

    with SessionLocal() as session:
        session.execute(delete(Event))
        session.execute(delete(ScoredPoint))
        session.execute(delete(RawPoint))
        session.commit()

    for col in SENSOR_COLS:
        for a in [0.05, 0.5, 0.95]:
            p = model_path(col, a)
            if os.path.exists(p):
                os.remove(p)

    mp = os.path.join(MODEL_DIR, 'meta.json')
    if os.path.exists(mp):
        os.remove(mp)
    return {'status': 'cleared'}