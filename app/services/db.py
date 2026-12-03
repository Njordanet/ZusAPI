import asyncpg
import math
import numpy as np
from datetime import datetime, timedelta, timezone
from typing import Optional, List, Dict, Any, Tuple, Set
from app.config import settings

SCHEMA_SQL = """
CREATE EXTENSION IF NOT EXISTS postgis;

-- 1. Adaptive "Follow-the-User" Grid Cells
CREATE TABLE IF NOT EXISTS tracked_cells (
    cell_id TEXT PRIMARY KEY,
    city_name TEXT NOT NULL,
    latitude DOUBLE PRECISION NOT NULL,
    longitude DOUBLE PRECISION NOT NULL,
    elevation_m DOUBLE PRECISION DEFAULT 0.0,
    region_mode TEXT NOT NULL DEFAULT 'GLOBAL_ENSEMBLE', -- 'US_HYPERLOCAL' or 'GLOBAL_ENSEMBLE'
    is_coastal BOOLEAN DEFAULT FALSE,
    is_benchmark BOOLEAN NOT NULL DEFAULT FALSE,
    regime_tag TEXT,
    request_count INTEGER DEFAULT 1,
    last_requested_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    geom GEOMETRY(Point, 4326)
);

ALTER TABLE tracked_cells ADD COLUMN IF NOT EXISTS is_benchmark BOOLEAN NOT NULL DEFAULT FALSE;
ALTER TABLE tracked_cells ADD COLUMN IF NOT EXISTS regime_tag TEXT;
CREATE INDEX IF NOT EXISTS idx_tracked_cells_geom ON tracked_cells USING GIST (geom);

-- 2. Personal Weather Stations (CWOP/APRS) & Official METAR/NWS Stations
CREATE TABLE IF NOT EXISTS weather_stations (
    station_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    network TEXT NOT NULL, -- 'CWOP_PWS', 'NWS_METAR', 'GLOBAL_METAR', 'SYNOPTIC'
    latitude DOUBLE PRECISION NOT NULL,
    longitude DOUBLE PRECISION NOT NULL,
    elevation_m DOUBLE PRECISION DEFAULT 0.0,
    reliability_score DOUBLE PRECISION DEFAULT 1.0,
    residual_bias_c DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    residual_mae_c DOUBLE PRECISION NOT NULL DEFAULT 0.6,
    outlier_strikes INTEGER DEFAULT 0,
    last_seen_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    geom GEOMETRY(Point, 4326)
);

ALTER TABLE weather_stations ADD COLUMN IF NOT EXISTS residual_bias_c DOUBLE PRECISION NOT NULL DEFAULT 0.0;
ALTER TABLE weather_stations ADD COLUMN IF NOT EXISTS residual_mae_c DOUBLE PRECISION NOT NULL DEFAULT 0.6;
CREATE INDEX IF NOT EXISTS idx_weather_stations_geom ON weather_stations USING GIST (geom);

-- 3. Ground-Truth Station Observations (Time-Series)
CREATE TABLE IF NOT EXISTS station_observations (
    id BIGSERIAL PRIMARY KEY,
    station_id TEXT NOT NULL REFERENCES weather_stations(station_id) ON DELETE CASCADE,
    observed_at TIMESTAMPTZ NOT NULL,
    temperature_c DOUBLE PRECISION NOT NULL,
    dewpoint_c DOUBLE PRECISION,
    humidity INTEGER,
    wind_speed_kmh DOUBLE PRECISION,
    wind_dir INTEGER,
    pressure_hpa DOUBLE PRECISION,
    precip_rate_mm DOUBLE PRECISION DEFAULT 0.0,
    qc_passed BOOLEAN NOT NULL DEFAULT TRUE,
    qc_zscore DOUBLE PRECISION DEFAULT 0.0,
    spatial_residual_c DOUBLE PRECISION DEFAULT 0.0,
    UNIQUE (station_id, observed_at)
);

ALTER TABLE station_observations ADD COLUMN IF NOT EXISTS spatial_residual_c DOUBLE PRECISION DEFAULT 0.0;
CREATE INDEX IF NOT EXISTS idx_station_obs_time ON station_observations (observed_at DESC);
CREATE INDEX IF NOT EXISTS idx_station_obs_station ON station_observations (station_id, observed_at DESC);

-- 4. Multi-Model Forecast Snapshots (For Multi-Horizon RLS Verification & Bias Grading)
CREATE TABLE IF NOT EXISTS forecast_snapshots (
    id BIGSERIAL PRIMARY KEY,
    cell_id TEXT NOT NULL REFERENCES tracked_cells(cell_id) ON DELETE CASCADE,
    model_name TEXT NOT NULL, -- 'ECMWF', 'HRRR', 'GFS', 'ICON', 'GEM'
    issued_at TIMESTAMPTZ NOT NULL,
    target_hour TIMESTAMPTZ NOT NULL,
    lead_hours INTEGER NOT NULL,
    predicted_temp_c DOUBLE PRECISION NOT NULL,
    predicted_precip_prob INTEGER NOT NULL DEFAULT 0,
    predicted_wind_kmh DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    wmo_code INTEGER NOT NULL DEFAULT 0,
    predicted_dewpoint_c DOUBLE PRECISION,
    predicted_qpf_mm DOUBLE PRECISION,
    predicted_wind_dir INTEGER,
    verified BOOLEAN NOT NULL DEFAULT FALSE,
    actual_temp_c DOUBLE PRECISION,
    abs_error_c DOUBLE PRECISION,
    signed_bias_c DOUBLE PRECISION,
    actual_wind_kmh DOUBLE PRECISION,
    wind_abs_error_kmh DOUBLE PRECISION,
    brier_error DOUBLE PRECISION,
    actual_dewpoint_c DOUBLE PRECISION,
    actual_wind_dir INTEGER,
    UNIQUE (cell_id, model_name, target_hour, lead_hours)
);

ALTER TABLE forecast_snapshots ADD COLUMN IF NOT EXISTS actual_wind_kmh DOUBLE PRECISION;
ALTER TABLE forecast_snapshots ADD COLUMN IF NOT EXISTS wind_abs_error_kmh DOUBLE PRECISION;
ALTER TABLE forecast_snapshots ADD COLUMN IF NOT EXISTS brier_error DOUBLE PRECISION;
ALTER TABLE forecast_snapshots ADD COLUMN IF NOT EXISTS predicted_dewpoint_c DOUBLE PRECISION;
ALTER TABLE forecast_snapshots ADD COLUMN IF NOT EXISTS actual_dewpoint_c DOUBLE PRECISION;
ALTER TABLE forecast_snapshots ADD COLUMN IF NOT EXISTS predicted_qpf_mm DOUBLE PRECISION;
ALTER TABLE forecast_snapshots ADD COLUMN IF NOT EXISTS predicted_wind_dir INTEGER;
ALTER TABLE forecast_snapshots ADD COLUMN IF NOT EXISTS actual_wind_dir INTEGER;
CREATE INDEX IF NOT EXISTS idx_forecast_snapshots_verify
    ON forecast_snapshots (cell_id, verified, target_hour);

-- 5. Dynamic Accuracy Weights, Horizon Buckets & Diurnal Harmonic MOS Bias Ledger
CREATE TABLE IF NOT EXISTS model_accuracy_weights (
    cell_id TEXT NOT NULL REFERENCES tracked_cells(cell_id) ON DELETE CASCADE,
    model_name TEXT NOT NULL,
    mae_temp_c DOUBLE PRECISION NOT NULL DEFAULT 1.2,
    bias_temp_c DOUBLE PRECISION NOT NULL DEFAULT 0.0, -- Mean offset (beta_0)
    bias_sin_c DOUBLE PRECISION NOT NULL DEFAULT 0.0,  -- Diurnal sin(2*pi*h/24) harmonic
    bias_cos_c DOUBLE PRECISION NOT NULL DEFAULT 0.0,  -- Diurnal cos(2*pi*h/24) harmonic
    mae_wind_kmh DOUBLE PRECISION NOT NULL DEFAULT 3.5,
    bias_wind_kmh DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    brier_precip DOUBLE PRECISION NOT NULL DEFAULT 0.12,
    mae_dewpoint_c DOUBLE PRECISION NOT NULL DEFAULT 1.5,
    bias_dewpoint_c DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    rmse_wind_vec_kmh DOUBLE PRECISION NOT NULL DEFAULT 4.0,
    dynamic_weight DOUBLE PRECISION NOT NULL DEFAULT 0.20, -- Composite headline weight
    weight_short DOUBLE PRECISION NOT NULL DEFAULT 0.20,   -- 1-6h RLS weight (nowcast/mesoscale)
    weight_med DOUBLE PRECISION NOT NULL DEFAULT 0.20,     -- 7-24h RLS weight (diurnal)
    weight_ext DOUBLE PRECISION NOT NULL DEFAULT 0.20,     -- 25h+ RLS weight (synoptic)
    accuracy_pct DOUBLE PRECISION NOT NULL DEFAULT 92.0,
    samples_verified INTEGER NOT NULL DEFAULT 1,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (cell_id, model_name)
);

ALTER TABLE model_accuracy_weights ADD COLUMN IF NOT EXISTS bias_sin_c DOUBLE PRECISION NOT NULL DEFAULT 0.0;
ALTER TABLE model_accuracy_weights ADD COLUMN IF NOT EXISTS bias_cos_c DOUBLE PRECISION NOT NULL DEFAULT 0.0;
ALTER TABLE model_accuracy_weights ADD COLUMN IF NOT EXISTS mae_wind_kmh DOUBLE PRECISION NOT NULL DEFAULT 3.5;
ALTER TABLE model_accuracy_weights ADD COLUMN IF NOT EXISTS bias_wind_kmh DOUBLE PRECISION NOT NULL DEFAULT 0.0;
ALTER TABLE model_accuracy_weights ADD COLUMN IF NOT EXISTS mae_dewpoint_c DOUBLE PRECISION NOT NULL DEFAULT 1.5;
ALTER TABLE model_accuracy_weights ADD COLUMN IF NOT EXISTS bias_dewpoint_c DOUBLE PRECISION NOT NULL DEFAULT 0.0;
ALTER TABLE model_accuracy_weights ADD COLUMN IF NOT EXISTS rmse_wind_vec_kmh DOUBLE PRECISION NOT NULL DEFAULT 4.0;
ALTER TABLE model_accuracy_weights ADD COLUMN IF NOT EXISTS weight_short DOUBLE PRECISION NOT NULL DEFAULT 0.20;
ALTER TABLE model_accuracy_weights ADD COLUMN IF NOT EXISTS weight_med DOUBLE PRECISION NOT NULL DEFAULT 0.20;
ALTER TABLE model_accuracy_weights ADD COLUMN IF NOT EXISTS weight_ext DOUBLE PRECISION NOT NULL DEFAULT 0.20;
ALTER TABLE model_accuracy_weights ADD COLUMN IF NOT EXISTS weight_precip DOUBLE PRECISION NOT NULL DEFAULT 0.167;
ALTER TABLE model_accuracy_weights ADD COLUMN IF NOT EXISTS weight_wind DOUBLE PRECISION NOT NULL DEFAULT 0.167;
UPDATE model_accuracy_weights
SET weight_short = dynamic_weight, weight_med = dynamic_weight, weight_ext = dynamic_weight
WHERE weight_short = 0.20 AND weight_med = 0.20 AND weight_ext = 0.20 AND dynamic_weight != 0.20;

-- 6. Cell-Level Constrained Recursive Least Squares (RLS) Covariance & Radar Z-R State
CREATE TABLE IF NOT EXISTS cell_rls_state (
    cell_id TEXT PRIMARY KEY REFERENCES tracked_cells(cell_id) ON DELETE CASCADE,
    model_order TEXT[] NOT NULL,
    cov_short DOUBLE PRECISION[] NOT NULL, -- Flattened KxK inverse covariance P_short
    cov_med DOUBLE PRECISION[] NOT NULL,   -- Flattened KxK inverse covariance P_med
    cov_ext DOUBLE PRECISION[] NOT NULL,   -- Flattened KxK inverse covariance P_ext
    radar_zr_factor DOUBLE PRECISION NOT NULL DEFAULT 1.0, -- Virga / Z-R calibration multiplier
    rls_updates INTEGER NOT NULL DEFAULT 0,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

ALTER TABLE cell_rls_state ADD COLUMN IF NOT EXISTS last_live_graded_hour TIMESTAMPTZ;

-- 7. Züs CONUS 1km Doppler Radar Grid Snapshots Ledger
CREATE TABLE IF NOT EXISTS doppler_grid_frames (
    frame_id TEXT PRIMARY KEY,
    frame_time TIMESTAMPTZ NOT NULL,
    grid_shape TEXT NOT NULL DEFAULT '2700x6100',
    resolution_km DOUBLE PRECISION NOT NULL DEFAULT 1.0,
    max_dbz DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    echo_coverage_pct DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    storm_cells_detected INTEGER NOT NULL DEFAULT 0,
    raw_bytes INTEGER NOT NULL DEFAULT 0,
    is_nowcast BOOLEAN NOT NULL DEFAULT FALSE,
    backfilled BOOLEAN NOT NULL DEFAULT FALSE,
    ingested_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

ALTER TABLE doppler_grid_frames ADD COLUMN IF NOT EXISTS backfilled BOOLEAN NOT NULL DEFAULT FALSE;
CREATE INDEX IF NOT EXISTS idx_doppler_frames_time ON doppler_grid_frames (frame_time DESC);

-- 8. Radar Nowcast Contingency & dBZ Verification Ledger
CREATE TABLE IF NOT EXISTS radar_nowcast_verification (
    id BIGSERIAL PRIMARY KEY,
    issued_at TIMESTAMPTZ NOT NULL,
    valid_at TIMESTAMPTZ NOT NULL,
    lead_minutes INTEGER NOT NULL,
    threshold_dbz DOUBLE PRECISION NOT NULL,
    hits INTEGER NOT NULL,
    misses INTEGER NOT NULL,
    false_alarms INTEGER NOT NULL,
    correct_negatives INTEGER NOT NULL,
    csi DOUBLE PRECISION NOT NULL,
    pod DOUBLE PRECISION NOT NULL,
    far DOUBLE PRECISION NOT NULL,
    bias_score DOUBLE PRECISION NOT NULL,
    mae_dbz DOUBLE PRECISION NOT NULL,
    flow_engine TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (issued_at, lead_minutes, threshold_dbz)
);
CREATE INDEX IF NOT EXISTS idx_radar_verify_valid ON radar_nowcast_verification (valid_at DESC, lead_minutes);
"""


def eval_diurnal_bias(beta0: float, beta_sin: float, beta_cos: float, utc_hour: int) -> float:
    """
    Evaluates the 3-parameter harmonic diurnal bias curve at a given UTC hour (0-23):
      Bias(h) = beta0 + beta_sin * sin(2*pi*h/24) + beta_cos * cos(2*pi*h/24)
    """
    rad = (2.0 * math.pi * (utc_hour % 24)) / 24.0
    val = beta0 + beta_sin * math.sin(rad) + beta_cos * math.cos(rad)
    return max(-3.5, min(3.5, val))


def _harmonic_bias_rls_step(
    beta0: float,
    beta_sin: float,
    beta_cos: float,
    utc_hour: int,
    observed_bias: float,
    lr: float = 0.08,
    l2_decay: float = 0.01,
) -> Tuple[float, float, float]:
    """
    O(1) Regularized Recursive Least Squares / NLMS step for the 3-parameter diurnal harmonic bias curve.
    L2 shrinkage on the harmonic terms prevents oscillation when observations only arrive at certain hours.
    """
    rad = (2.0 * math.pi * (utc_hour % 24)) / 24.0
    s_h = math.sin(rad)
    c_h = math.cos(rad)
    pred_bias = beta0 + beta_sin * s_h + beta_cos * c_h
    innovation = max(-6.0, min(6.0, observed_bias - pred_bias))

    # Feature norm squared ||[1, sin, cos]||^2 = 1 + sin^2 + cos^2 = 2.0
    step = lr * innovation / 2.0
    new_b0 = max(-2.5, min(2.5, beta0 * (1.0 - l2_decay) + step))
    new_bsin = max(-2.2, min(2.2, beta_sin * (1.0 - l2_decay) + step * s_h))
    new_bcos = max(-2.2, min(2.2, beta_cos * (1.0 - l2_decay) + step * c_h))
    return round(new_b0, 4), round(new_bsin, 4), round(new_bcos, 4)


def _fit_hour_balanced_harmonic_bias(hourly_means: Dict[int, float]) -> Tuple[float, float, float]:
    """
    Fits the 3-parameter diurnal harmonic bias curve weighting each distinct UTC hour equally
    via Ridge normal equations: (X^T X + diag(1.5, 3.0, 3.0)) @ beta = X^T y.
    """
    if not hourly_means:
        return (0.0, 0.0, 0.0)
    xs: List[List[float]] = []
    ys: List[float] = []
    for h, mean_b in hourly_means.items():
        rad = (2.0 * math.pi * (h % 24)) / 24.0
        xs.append([1.0, math.sin(rad), math.cos(rad)])
        ys.append(max(-5.0, min(5.0, float(mean_b))))
    try:
        x_mat = np.asarray(xs, dtype=float)
        y_vec = np.asarray(ys, dtype=float)
        reg = np.diag([1.5, 3.0, 3.0])
        beta = np.linalg.solve(x_mat.T @ x_mat + reg, x_mat.T @ y_vec)
    except Exception:
        beta = [sum(ys) / len(ys), 0.0, 0.0]

    b0 = round(max(-2.5, min(2.5, float(beta[0]))), 4)
    bsin = round(max(-2.2, min(2.2, float(beta[1]))), 4)
    bcos = round(max(-2.2, min(2.2, float(beta[2]))), 4)
    return (b0, bsin, bcos)


def _project_capped_simplex(weights: List[float], min_w: float = 0.03) -> List[float]:
    """
    Projects an arbitrary K-dimensional weight vector onto the probability simplex
    with floor constraint w_i >= min_w and sum(w_i) = 1.0 in O(K log K) time.
    """
    k = len(weights)
    if k == 0:
        return []
    if k * min_w >= 1.0:
        return [round(1.0 / k, 4) for _ in range(k)]

    # Shift by min_w and project onto simplex of mass (1 - k * min_w)
    target_mass = 1.0 - k * min_w
    shifted = [w - min_w for w in weights]
    u = sorted(shifted, reverse=True)
    cssv = 0.0
    rho = 0
    for j in range(k):
        cssv += u[j]
        if u[j] - (cssv - target_mass) / (j + 1) > 0:
            rho = j
    theta = (sum(u[: rho + 1]) - target_mass) / (rho + 1)
    projected = [max(0.0, v - theta) + min_w for v in shifted]
    total = sum(projected) or 1.0
    return [round(v / total, 4) for v in projected]


def _rls_ensemble_step(
    weights: List[float],
    cov_flat: List[float],
    x_vec: List[float],
    y_true: float,
    forgetting_factor: float = 0.965,
    ridge_diag: float = 0.015,
) -> Tuple[List[float], List[float]]:
    """
    O(K^2) Constrained Recursive Least Squares (RLS) update for K ensemble models.
    Accounts for inter-model error covariance so collinear models don't gang up on independent models.
    - weights: length K prior weight vector
    - cov_flat: length K*K flattened inverse covariance matrix P_{t-1}
    - x_vec: length K vector of bias-corrected model predictions
    - y_true: ground-truth observation
    """
    k = len(weights)
    if k == 0 or len(cov_flat) != k * k or len(x_vec) != k:
        return weights, cov_flat

    # Center predictions around y_true to work directly in error space e_i = x_i - y_true
    # Minimizing (w^T x - y)^2 s.t. sum(w)=1 is equivalent to minimizing (w^T e)^2
    e_vec = [max(-12.0, min(12.0, x_i - y_true)) for x_i in x_vec]

    # 1. Compute P * e_vec (K operations per row -> K^2 ops)
    p_e = [0.0] * k
    for i in range(k):
        row_off = i * k
        s = 0.0
        for j in range(k):
            s += cov_flat[row_off + j] * e_vec[j]
        p_e[i] = s

    # 2. Innovation denominator: lambda + e^T P e
    e_p_e = sum(e_vec[i] * p_e[i] for i in range(k))
    denom = max(1e-4, forgetting_factor + e_p_e)

    # 3. Kalman gain vector k_t = (P * e) / denom
    gain = [val / denom for val in p_e]

    # 4. Prediction residual (0 - w^T e_vec = y_true - w^T x_vec)
    pred_err = -sum(weights[i] * e_vec[i] for i in range(k))

    # 5. Update weights & project onto probability simplex (w_i >= 0.03, sum = 1)
    raw_w = [weights[i] + gain[i] * pred_err for i in range(k)]
    new_weights = _project_capped_simplex(raw_w, min_w=0.03)

    # 6. Update inverse covariance matrix P_t = (1/lambda) * (P - k_t * (P*e)^T) + ridge_diag * I
    inv_lambda = 1.0 / forgetting_factor
    if settings.zus_accuracy_v2:
        raw_p = [[0.0] * k for _ in range(k)]
        for i in range(k):
            row_off = i * k
            g_i = gain[i]
            for j in range(k):
                raw_p[i][j] = inv_lambda * (cov_flat[row_off + j] - g_i * p_e[j])
        # Enforce exact symmetry and gentle PSD-preserving shrinkage toward diagonal
        sym_p = [[0.0] * k for _ in range(k)]
        for i in range(k):
            for j in range(i, k):
                sym_val = 0.5 * (raw_p[i][j] + raw_p[j][i])
                if i == j:
                    val = max(0.02, sym_val + ridge_diag)
                    sym_p[i][i] = val
                else:
                    val = 0.98 * sym_val
                    sym_p[i][j] = val
                    sym_p[j][i] = val
        # Congruent scaling D * P * D if any diagonal exceeds 2.5 (preserves positive-semidefiniteness)
        d_scale = [
            math.sqrt(2.5 / sym_p[i][i]) if sym_p[i][i] > 2.5 else 1.0
            for i in range(k)
        ]
        new_cov = [0.0] * (k * k)
        for i in range(k):
            row_off = i * k
            for j in range(k):
                val = sym_p[i][j] * d_scale[i] * d_scale[j]
                if i == j:
                    val = max(0.02, min(2.5, val))
                new_cov[row_off + j] = round(val, 5)
    else:
        new_cov = [0.0] * (k * k)
        for i in range(k):
            row_off = i * k
            g_i = gain[i]
            for j in range(k):
                val = inv_lambda * (cov_flat[row_off + j] - g_i * p_e[j])
                if i == j:
                    # Diagonal stabilization + cap trace so P never explodes or collapses
                    val = max(0.02, min(2.5, val + ridge_diag))
                else:
                    val = max(-1.5, min(1.5, val))
                new_cov[row_off + j] = round(val, 5)

    return new_weights, new_cov


def resolve_backfill_truth(
    target_hour: datetime,
    real_station_hourly: Dict[datetime, float],
    past_hourly_temps: Dict[datetime, float],
    use_v2: bool = True,
) -> Tuple[Optional[float], bool]:
    """
    Resolves ground-truth temperature for an expired snapshot hour.
    Explicitly distinguishes 0.0°C (freezing) from missing None and blocks
    circular NWP self-grading when use_v2 is True.
    """
    obs_val = real_station_hourly.get(target_hour)
    if obs_val is not None:
        return (float(obs_val), True)
    if use_v2:
        return (None, False)
    nwp_val = past_hourly_temps.get(target_hour)
    return (float(nwp_val), False) if nwp_val is not None else (None, False)


def _init_identity_cov(k: int, diag_val: float = 0.35) -> List[float]:
    cov = [0.0] * (k * k)
    for i in range(k):
        cov[i * k + i] = diag_val
    return cov


def _rls_ensemble_substep(
    weights: List[float],
    cov_flat: List[float],
    model_order: List[str],
    bucket_vec: Dict[str, float],
    y_true: float,
) -> Tuple[List[float], List[float], bool]:
    """
    Executes an active-subset Constrained RLS update when >= 3 models in model_order
    have predictions in bucket_vec (allowing continuous learning in med/ext after HRRR drops out).
    Returns (new_weights, new_cov_flat, updated).
    """
    k = len(model_order)
    if k == 0 or len(weights) != k or len(cov_flat) != k * k:
        return list(weights), list(cov_flat), False

    active_idx = [i for i, m in enumerate(model_order) if m in bucket_vec]
    k_sub = len(active_idx)
    if k_sub < 3:
        return list(weights), list(cov_flat), False

    total_w = sum(max(0.0, float(w)) for w in weights)
    base_w = (
        [max(0.0, float(w)) / total_w for w in weights]
        if total_w > 0.0
        else [1.0 / k] * k
    )
    sub_x = [float(bucket_vec[model_order[i]]) for i in active_idx]

    if k_sub == k:
        new_w, new_cov = _rls_ensemble_step(base_w, list(cov_flat), sub_x, y_true)
        return new_w, new_cov, True

    active_mass = sum(base_w[i] for i in active_idx)
    if active_mass > 0.0:
        sub_w = [base_w[i] / active_mass for i in active_idx]
    else:
        sub_w = [1.0 / k_sub] * k_sub
        active_mass = float(k_sub) / float(k)

    sub_cov: List[float] = []
    for r_idx in active_idx:
        row_off = r_idx * k
        for c_idx in active_idx:
            sub_cov.append(float(cov_flat[row_off + c_idx]))

    new_sub_w, new_sub_cov = _rls_ensemble_step(sub_w, sub_cov, sub_x, y_true)

    raw_weights = list(base_w)
    for pos, orig_idx in enumerate(active_idx):
        raw_weights[orig_idx] = new_sub_w[pos] * active_mass
    new_weights = _project_capped_simplex(raw_weights, min_w=0.03)

    new_cov = list(cov_flat)
    for sub_r, r_idx in enumerate(active_idx):
        row_off = r_idx * k
        sub_off = sub_r * k_sub
        for sub_c, c_idx in enumerate(active_idx):
            new_cov[row_off + c_idx] = new_sub_cov[sub_off + sub_c]

    return new_weights, new_cov, True


def _wind_vector_error_sq(
    pred_spd: float,
    pred_dir: float,
    obs_spd: float,
    obs_dir: float,
) -> float:
    """Returns squared vector wind error (km/h)^2 accounting for speed and direction."""
    delta_rad = math.radians(pred_dir - obs_dir)
    return max(
        0.0,
        pred_spd * pred_spd + obs_spd * obs_spd - 2.0 * pred_spd * obs_spd * math.cos(delta_rad),
    )


def _update_model_state_metrics(
    st: Dict[str, Any],
    utc_hour: int,
    pred_temp_c: float,
    pred_wind_kmh: float,
    brier_err: Optional[float],
    ground_truth_temp_c: float,
    ground_truth_wind_kmh: Optional[float],
    pred_dewpoint_c: Optional[float],
    ground_truth_dewpoint_c: Optional[float],
    pred_wind_dir: Optional[int],
    ground_truth_wind_dir: Optional[int],
    lr_bias: float,
    alpha_temp: float,
    alpha_other: float,
    update_v3_metrics: bool,
) -> Tuple[float, float, float]:
    """Updates recursive harmonic temperature bias, MAE/Brier/wind/dewpoint EMAs, and sample count."""
    abs_err = abs(pred_temp_c - ground_truth_temp_c)
    signed_bias = pred_temp_c - ground_truth_temp_c
    b0, b_sin, b_cos = _harmonic_bias_rls_step(
        float(st["bias_temp_c"]),
        float(st["bias_sin_c"]),
        float(st["bias_cos_c"]),
        utc_hour,
        signed_bias,
        lr=lr_bias,
    )
    st["bias_temp_c"] = b0
    st["bias_sin_c"] = b_sin
    st["bias_cos_c"] = b_cos
    st["mae_temp_c"] = max(0.25, (1.0 - alpha_temp) * float(st["mae_temp_c"]) + alpha_temp * abs_err)
    if brier_err is not None:
        st["brier_precip"] = max(0.02, (1.0 - alpha_other) * float(st["brier_precip"]) + alpha_other * brier_err)
    if ground_truth_wind_kmh is not None:
        w_err = abs(pred_wind_kmh - ground_truth_wind_kmh)
        st["mae_wind_kmh"] = max(0.5, (1.0 - alpha_other) * float(st["mae_wind_kmh"]) + alpha_other * w_err)
        st["bias_wind_kmh"] = (1.0 - alpha_other) * float(st["bias_wind_kmh"]) + alpha_other * (
            pred_wind_kmh - ground_truth_wind_kmh
        )
        if update_v3_metrics and pred_wind_dir is not None and ground_truth_wind_dir is not None:
            vec_err_sq = _wind_vector_error_sq(
                pred_wind_kmh,
                float(pred_wind_dir),
                float(ground_truth_wind_kmh),
                float(ground_truth_wind_dir),
            )
            prev_rmse = float(st["rmse_wind_vec_kmh"]) if st.get("rmse_wind_vec_kmh") is not None else 4.0
            new_mse = max(0.0, (1.0 - alpha_other) * (prev_rmse * prev_rmse) + alpha_other * vec_err_sq)
            st["rmse_wind_vec_kmh"] = max(0.5, math.sqrt(new_mse))
    if update_v3_metrics and pred_dewpoint_c is not None and ground_truth_dewpoint_c is not None:
        dp_err = abs(pred_dewpoint_c - ground_truth_dewpoint_c)
        dp_bias = pred_dewpoint_c - ground_truth_dewpoint_c
        prev_dp_mae = float(st["mae_dewpoint_c"]) if st.get("mae_dewpoint_c") is not None else 1.5
        prev_dp_bias = float(st["bias_dewpoint_c"]) if st.get("bias_dewpoint_c") is not None else 0.0
        st["mae_dewpoint_c"] = max(0.25, (1.0 - alpha_other) * prev_dp_mae + alpha_other * dp_err)
        st["bias_dewpoint_c"] = max(-4.0, min(4.0, (1.0 - alpha_other) * prev_dp_bias + alpha_other * dp_bias))
    st["samples_verified"] = int(st["samples_verified"]) + 1
    return b0, b_sin, b_cos


def _build_snapshot_insert_tuple(
    cell_id: str,
    model_name: str,
    issued_at: datetime,
    lead: int,
    h: Dict[str, Any],
    default_none_pop: int = -1,
) -> Tuple[Any, ...]:
    """Builds a 12-column forecast_snapshots insert tuple from an hourly forecast dict."""
    pop_snap = h.get("precip_prob")
    raw_dp = h.get("dew_c") if h.get("dew_c") is not None else h.get("dewpoint_c")
    raw_qpf = h.get("precip_mm") if h.get("precip_mm") is not None else h.get("qpf_mm")
    raw_wdir = h.get("wind_dir") if h.get("wind_dir") is not None else h.get("wind_direction")
    return (
        cell_id,
        model_name,
        issued_at,
        h["time"],
        lead,
        float(h["temp_c"]),
        int(pop_snap) if pop_snap is not None else default_none_pop,
        float(h.get("wind_kmh") or 0.0),
        int(h.get("wmo_code") or 0),
        float(raw_dp) if raw_dp is not None else None,
        float(raw_qpf) if raw_qpf is not None else None,
        (int(round(float(raw_wdir))) % 360) if raw_wdir is not None else None,
    )


class DatabaseManager:
    def __init__(self):
        self.pool: Optional[asyncpg.Pool] = None

    async def connect(self):
        if self.pool is not None:
            return
        try:
            self.pool = await asyncpg.create_pool(
                dsn=settings.database_url,
                min_size=2,
                max_size=10,
                command_timeout=15.0,
            )
            async with self.pool.acquire() as conn:
                await conn.execute(SCHEMA_SQL)
            try:
                await self.rebalance_harmonic_biases()
            except Exception as e:
                print(f"⚠️ Harmonic bias rebalance warning: {e}")
            print("⚡️ Connected to PostGIS Telemetry Database and verified RLS schema.")
        except Exception as e:
            print(f"⚠️ Database connection warning: {e}")
            self.pool = None

    async def rebalance_harmonic_biases(self):
        if not self.pool:
            return
        async with self.pool.acquire() as conn:
            await conn.execute(
                """
                UPDATE model_accuracy_weights
                SET bias_temp_c = GREATEST(-2.5, LEAST(2.5, bias_temp_c)),
                    bias_sin_c  = GREATEST(-2.2, LEAST(2.2, bias_sin_c)),
                    bias_cos_c  = GREATEST(-2.2, LEAST(2.2, bias_cos_c))
                WHERE ABS(bias_temp_c) > 2.5 OR ABS(bias_sin_c) > 2.2 OR ABS(bias_cos_c) > 2.2;
                """
            )
            rows = await conn.fetch(
                """
                SELECT cell_id, model_name,
                       EXTRACT(HOUR FROM target_hour AT TIME ZONE 'UTC')::int AS uh,
                       AVG(signed_bias_c) AS mean_bias,
                       COUNT(*) AS cnt
                FROM forecast_snapshots
                WHERE verified = TRUE
                  AND signed_bias_c IS NOT NULL
                  AND target_hour >= NOW() - INTERVAL '14 days'
                GROUP BY cell_id, model_name, uh;
                """
            )
            grouped: Dict[Tuple[str, str], Tuple[Dict[int, float], int]] = {}
            for r in rows:
                key = (r["cell_id"], r["model_name"])
                hourly_means, total_cnt = grouped.get(key, ({}, 0))
                hourly_means[int(r["uh"])] = float(r["mean_bias"])
                total_cnt += int(r["cnt"])
                grouped[key] = (hourly_means, total_cnt)

            updates: List[Tuple[str, str, float, float, float]] = []
            for (cell_id, model_name), (hourly_means, total_cnt) in grouped.items():
                if len(hourly_means) >= 6 and total_cnt >= 24:
                    b0, bsin, bcos = _fit_hour_balanced_harmonic_bias(hourly_means)
                    updates.append((cell_id, model_name, b0, bsin, bcos))

            if updates:
                await conn.executemany(
                    """
                    UPDATE model_accuracy_weights
                    SET bias_temp_c = $3,
                        bias_sin_c = $4,
                        bias_cos_c = $5
                    WHERE cell_id = $1 AND model_name = $2;
                    """,
                    updates,
                )

    async def disconnect(self):
        if self.pool:
            await self.pool.close()
            self.pool = None

    @staticmethod
    def make_cell_id(lat: float, lon: float) -> str:
        # ~10km grid cell resolution (0.1 degree)
        r_lat = round(float(lat), 1)
        r_lon = round(float(lon), 1)
        if r_lat == 0.0:
            r_lat = 0.0
        if r_lon == 0.0:
            r_lon = 0.0
        return f"{r_lat:.1f}:{r_lon:.1f}"

    async def update_cell_elevation(self, cell_id: str, elevation_m: float) -> None:
        if not self.pool or elevation_m <= 0.0:
            return
        async with self.pool.acquire() as conn:
            await conn.execute(
                "UPDATE tracked_cells SET elevation_m = $2 WHERE cell_id = $1 AND elevation_m <= 5.0;",
                cell_id,
                float(elevation_m),
            )

    @staticmethod
    def is_us_region(lat: float, lon: float) -> bool:
        # CONUS, Alaska, Hawaii, Puerto Rico bounding check
        in_conus = (24.0 <= lat <= 50.0) and (-125.5 <= lon <= -66.5)
        in_alaska = (51.0 <= lat <= 71.5) and (-170.0 <= lon <= -129.0)
        in_hawaii = (18.5 <= lat <= 22.5) and (-160.5 <= lon <= -154.5)
        return in_conus or in_alaska or in_hawaii

    @staticmethod
    def is_conus_region(lat: float, lon: float) -> bool:
        """Return True when coordinates lie inside the contiguous US (CONUS)."""
        return (24.0 <= lat <= 50.0) and (-125.5 <= lon <= -66.5)

    async def _seed_cell_models_and_rls(
        self,
        conn: asyncpg.Connection,
        cell_id: str,
        region_mode: str,
        in_conus: bool,
    ) -> None:
        """Seeds baseline model_accuracy_weights and cell_rls_state rows for a tracked cell."""
        if settings.zus_accuracy_v2:
            if region_mode == "US_HYPERLOCAL":
                if in_conus:
                    priors = [
                        ("HRRR", 0.85, 0.0, 0.08, 0.24, 0.34, 0.20, 0.10, 96.4),
                        ("ECMWF", 0.90, -0.1, 0.09, 0.22, 0.18, 0.22, 0.28, 96.0),
                        ("AIFS", 0.88, 0.0, 0.09, 0.18, 0.12, 0.20, 0.26, 96.1),
                        ("NBM", 0.88, 0.0, 0.07, 0.20, 0.18, 0.22, 0.22, 96.2),
                        ("GFS", 1.20, 0.2, 0.12, 0.07, 0.07, 0.07, 0.07, 92.8),
                        ("ICON", 1.12, -0.1, 0.11, 0.05, 0.06, 0.05, 0.04, 93.6),
                        ("GEM", 1.30, 0.1, 0.13, 0.04, 0.05, 0.04, 0.03, 91.5),
                    ]
                    target_order = ["HRRR", "ECMWF", "AIFS", "NBM", "GFS", "ICON", "GEM"]
                else:
                    priors = [
                        ("HRRR", 0.85, 0.0, 0.08, 0.28, 0.38, 0.24, 0.14, 96.4),
                        ("ECMWF", 0.90, -0.1, 0.09, 0.25, 0.20, 0.26, 0.32, 96.0),
                        ("AIFS", 0.88, 0.0, 0.09, 0.20, 0.14, 0.22, 0.28, 96.1),
                        ("GFS", 1.20, 0.2, 0.12, 0.12, 0.12, 0.12, 0.12, 92.8),
                        ("ICON", 1.12, -0.1, 0.11, 0.09, 0.09, 0.09, 0.08, 93.6),
                        ("GEM", 1.30, 0.1, 0.13, 0.06, 0.07, 0.07, 0.06, 91.5),
                    ]
                    target_order = ["HRRR", "ECMWF", "AIFS", "GFS", "ICON", "GEM"]
            else:
                priors = [
                    ("ECMWF", 0.88, 0.0, 0.08, 0.30, 0.28, 0.30, 0.34, 96.2),
                    ("AIFS", 0.86, 0.0, 0.09, 0.26, 0.22, 0.26, 0.30, 96.2),
                    ("ICON", 0.96, -0.1, 0.09, 0.20, 0.24, 0.20, 0.16, 95.1),
                    ("GFS", 1.20, 0.2, 0.12, 0.14, 0.16, 0.14, 0.12, 92.8),
                    ("GEM", 1.30, 0.0, 0.13, 0.10, 0.10, 0.10, 0.08, 91.9),
                ]
                target_order = ["ECMWF", "AIFS", "ICON", "GFS", "GEM"]

            for m_name, mae, bias, brier, w_comp, w_s, w_m, w_e, acc in priors:
                await conn.execute(
                    """
                    INSERT INTO model_accuracy_weights
                        (cell_id, model_name, mae_temp_c, bias_temp_c, brier_precip,
                         dynamic_weight, weight_short, weight_med, weight_ext,
                         weight_precip, weight_wind, accuracy_pct, samples_verified)
                    VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $6, $6, $10, 12)
                    ON CONFLICT (cell_id, model_name) DO NOTHING;
                    """,
                    cell_id,
                    m_name,
                    mae,
                    bias,
                    brier,
                    w_comp,
                    w_s,
                    w_m,
                    w_e,
                    acc,
                )

            existing_order = await conn.fetchval(
                "SELECT model_order FROM cell_rls_state WHERE cell_id = $1",
                cell_id,
            )
            if existing_order is None:
                init_cov = _init_identity_cov(len(target_order), diag_val=0.35)
                await conn.execute(
                    """
                    INSERT INTO cell_rls_state (cell_id, model_order, cov_short, cov_med, cov_ext, radar_zr_factor, rls_updates)
                    VALUES ($1, $2, $3, $4, $5, 1.0, 0)
                    ON CONFLICT (cell_id) DO NOTHING;
                    """,
                    cell_id,
                    target_order,
                    init_cov,
                    init_cov,
                    init_cov,
                )
            elif list(existing_order) != target_order:
                init_cov = _init_identity_cov(len(target_order), diag_val=0.35)
                await conn.execute(
                    """
                    UPDATE cell_rls_state
                    SET model_order = $2,
                        cov_short = $3,
                        cov_med = $3,
                        cov_ext = $3,
                        updated_at = NOW()
                    WHERE cell_id = $1;
                    """,
                    cell_id,
                    target_order,
                    init_cov,
                )
        else:
            existing = await conn.fetchval(
                "SELECT COUNT(*) FROM model_accuracy_weights WHERE cell_id = $1",
                cell_id,
            )
            if existing == 0:
                if region_mode == "US_HYPERLOCAL":
                    if in_conus:
                        priors = [
                            ("HRRR", 0.85, 0.0, 0.08, 0.28, 0.38, 0.24, 0.12, 96.4),
                            ("ECMWF", 0.92, -0.1, 0.09, 0.26, 0.20, 0.26, 0.34, 95.8),
                            ("NBM", 0.88, 0.0, 0.08, 0.24, 0.20, 0.26, 0.30, 96.0),
                            ("GFS", 1.25, 0.2, 0.13, 0.10, 0.10, 0.10, 0.12, 92.5),
                            ("ICON", 1.15, -0.1, 0.11, 0.07, 0.07, 0.08, 0.07, 93.4),
                            ("GEM", 1.35, 0.1, 0.14, 0.05, 0.05, 0.06, 0.05, 91.2),
                        ]
                    else:
                        priors = [
                            ("HRRR", 0.85, 0.0, 0.08, 0.34, 0.44, 0.32, 0.18, 96.4),
                            ("ECMWF", 0.92, -0.1, 0.09, 0.30, 0.24, 0.32, 0.42, 95.8),
                            ("GFS", 1.25, 0.2, 0.13, 0.16, 0.14, 0.16, 0.18, 92.5),
                            ("ICON", 1.15, -0.1, 0.11, 0.12, 0.10, 0.12, 0.14, 93.4),
                            ("GEM", 1.35, 0.1, 0.14, 0.08, 0.08, 0.08, 0.08, 91.2),
                        ]
                else:
                    priors = [
                        ("ECMWF", 0.88, 0.0, 0.08, 0.38, 0.36, 0.38, 0.42, 96.2),
                        ("ICON", 0.96, -0.1, 0.09, 0.28, 0.30, 0.28, 0.26, 95.1),
                        ("GFS", 1.22, 0.2, 0.12, 0.18, 0.18, 0.18, 0.18, 92.8),
                        ("GEM", 1.30, 0.0, 0.13, 0.16, 0.16, 0.16, 0.14, 91.9),
                    ]
                for m_name, mae, bias, brier, w_comp, w_s, w_m, w_e, acc in priors:
                    await conn.execute(
                        """
                        INSERT INTO model_accuracy_weights
                            (cell_id, model_name, mae_temp_c, bias_temp_c, brier_precip,
                             dynamic_weight, weight_short, weight_med, weight_ext, accuracy_pct, samples_verified)
                        VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, 12)
                        ON CONFLICT (cell_id, model_name) DO NOTHING;
                        """,
                        cell_id,
                        m_name,
                        mae,
                        bias,
                        brier,
                        w_comp,
                        w_s,
                        w_m,
                        w_e,
                        acc,
                    )
            elif in_conus:
                await conn.execute(
                    """
                    INSERT INTO model_accuracy_weights
                        (cell_id, model_name, mae_temp_c, bias_temp_c, brier_precip,
                         dynamic_weight, weight_short, weight_med, weight_ext, accuracy_pct, samples_verified)
                    VALUES ($1, 'NBM', 0.88, 0.0, 0.08, 0.24, 0.20, 0.26, 0.30, 96.0, 12)
                    ON CONFLICT (cell_id, model_name) DO NOTHING;
                    """,
                    cell_id,
                )

            rls_exists = await conn.fetchval(
                "SELECT 1 FROM cell_rls_state WHERE cell_id = $1",
                cell_id,
            )
            if not rls_exists:
                if in_conus:
                    model_order = ["HRRR", "ECMWF", "NBM", "GFS", "ICON", "GEM"]
                elif region_mode == "US_HYPERLOCAL":
                    model_order = ["HRRR", "ECMWF", "GFS", "ICON", "GEM"]
                else:
                    model_order = ["ECMWF", "ICON", "GFS", "GEM"]
                init_cov = _init_identity_cov(len(model_order), diag_val=0.35)
                await conn.execute(
                    """
                    INSERT INTO cell_rls_state (cell_id, model_order, cov_short, cov_med, cov_ext, radar_zr_factor, rls_updates)
                    VALUES ($1, $2, $3, $4, $5, 1.0, 0)
                    ON CONFLICT (cell_id) DO NOTHING;
                    """,
                    cell_id,
                    model_order,
                    init_cov,
                    init_cov,
                    init_cov,
                )
            elif in_conus:
                await conn.execute(
                    """
                    UPDATE cell_rls_state
                    SET model_order = array_append(model_order, 'NBM')
                    WHERE cell_id = $1 AND NOT ('NBM' = ANY(model_order));
                    """,
                    cell_id,
                )

    async def register_active_cell(
        self,
        lat: float,
        lon: float,
        city_name: str,
        elevation_m: float = 0.0,
        is_coastal: bool = False,
    ) -> str:
        cell_id = self.make_cell_id(lat, lon)
        in_conus = self.is_conus_region(lat, lon)
        region_mode = "US_HYPERLOCAL" if self.is_us_region(lat, lon) else "GLOBAL_ENSEMBLE"

        if not self.pool:
            return cell_id

        async with self.pool.acquire() as conn:
            await conn.execute(
                """
                INSERT INTO tracked_cells (cell_id, city_name, latitude, longitude, elevation_m, region_mode, is_coastal, request_count, last_requested_at, geom)
                VALUES ($1, $2, $3, $4, $5, $6, $7, 1, NOW(), ST_SetSRID(ST_MakePoint($4, $3), 4326))
                ON CONFLICT (cell_id) DO UPDATE SET
                    city_name = CASE
                        WHEN EXCLUDED.city_name NOT IN ('', 'Unknown Location')
                             AND EXCLUDED.city_name !~ '^-?[0-9]+\\.[0-9]+,\\s*-?[0-9]+\\.[0-9]+$'
                        THEN EXCLUDED.city_name
                        ELSE tracked_cells.city_name
                    END,
                    elevation_m = CASE WHEN EXCLUDED.elevation_m > 0 THEN EXCLUDED.elevation_m ELSE tracked_cells.elevation_m END,
                    request_count = tracked_cells.request_count + 1,
                    last_requested_at = NOW();
                """,
                cell_id,
                city_name,
                lat,
                lon,
                elevation_m,
                region_mode,
                is_coastal,
            )

            # Seed baseline prior weights & horizon buckets for active models in this region
            await self._seed_cell_models_and_rls(conn, cell_id, region_mode, in_conus)

        return cell_id

    async def get_model_weights(
        self,
        cell_id: str,
        lat: Optional[float] = None,
        lon: Optional[float] = None,
    ) -> List[Dict[str, Any]]:
        if not self.pool:
            return []
        if lat is None or lon is None:
            async with self.pool.acquire() as conn:
                rows = await conn.fetch(
                    """
                    SELECT model_name, mae_temp_c, bias_temp_c, bias_sin_c, bias_cos_c,
                           mae_wind_kmh, bias_wind_kmh, brier_precip,
                           mae_dewpoint_c, bias_dewpoint_c, rmse_wind_vec_kmh,
                           dynamic_weight, weight_short, weight_med, weight_ext,
                           weight_precip, weight_wind,
                           accuracy_pct, samples_verified, updated_at
                    FROM model_accuracy_weights
                    WHERE cell_id = $1
                    ORDER BY dynamic_weight DESC;
                    """,
                    cell_id,
                )
                return [dict(r) for r in rows]

        lat0 = math.floor(lat * 10.0) / 10.0
        lat1 = round(lat0 + 0.1, 1)
        lon0 = math.floor(lon * 10.0) / 10.0
        lon1 = round(lon0 + 0.1, 1)
        u = max(0.0, min(1.0, (lat - lat0) / 0.1))
        v = max(0.0, min(1.0, (lon - lon0) / 0.1))

        corner_weights: Dict[str, float] = {}
        for c_lat, c_lon, cw in (
            (lat0, lon0, (1.0 - u) * (1.0 - v)),
            (lat0, lon1, (1.0 - u) * v),
            (lat1, lon0, u * (1.0 - v)),
            (lat1, lon1, u * v),
        ):
            cid = f"{c_lat:.1f}:{c_lon:.1f}"
            corner_weights[cid] = corner_weights.get(cid, 0.0) + cw
        corner_weights[cell_id] = max(corner_weights.get(cell_id, 0.0), 1e-4)

        async with self.pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT cell_id, model_name, mae_temp_c, bias_temp_c, bias_sin_c, bias_cos_c,
                       mae_wind_kmh, bias_wind_kmh, brier_precip,
                       mae_dewpoint_c, bias_dewpoint_c, rmse_wind_vec_kmh,
                       dynamic_weight, weight_short, weight_med, weight_ext,
                       weight_precip, weight_wind,
                       accuracy_pct, samples_verified, updated_at
                FROM model_accuracy_weights
                WHERE cell_id = ANY($1::text[]);
                """,
                list(corner_weights.keys()),
            )

        if len({r["cell_id"] for r in rows}) <= 1:
            result = [dict(r) for r in rows]
            result.sort(key=lambda r: float(r.get("dynamic_weight") or 0.0), reverse=True)
            return result

        by_model: Dict[str, List[Dict[str, Any]]] = {}
        for r in rows:
            d = dict(r)
            by_model.setdefault(d["model_name"], []).append(d)

        blend_fields = (
            "mae_temp_c",
            "bias_temp_c",
            "bias_sin_c",
            "bias_cos_c",
            "mae_wind_kmh",
            "bias_wind_kmh",
            "brier_precip",
            "mae_dewpoint_c",
            "bias_dewpoint_c",
            "rmse_wind_vec_kmh",
            "dynamic_weight",
            "weight_short",
            "weight_med",
            "weight_ext",
            "weight_precip",
            "weight_wind",
            "accuracy_pct",
        )
        blended_rows: List[Dict[str, Any]] = []
        for m_name, m_rows in by_model.items():
            raw_weights = [
                corner_weights.get(r["cell_id"], 0.0)
                * max(0.05, min(1.0, float(r["samples_verified"] or 1) / 48.0))
                for r in m_rows
            ]
            w_sum = sum(raw_weights)
            if w_sum <= 0.0:
                raw_weights = [1.0] * len(m_rows)
                w_sum = float(len(m_rows))

            blended: Dict[str, Any] = {"model_name": m_name}
            for field in blend_fields:
                blended[field] = sum(
                    float(r.get(field) or 0.0) * wt for r, wt in zip(m_rows, raw_weights)
                ) / w_sum

            weighted_samples = sum(
                float(r.get("samples_verified") or 0) * wt for r, wt in zip(m_rows, raw_weights)
            ) / w_sum
            blended["samples_verified"] = int(round(weighted_samples))
            blended["updated_at"] = max(
                (r["updated_at"] for r in m_rows if r.get("updated_at") is not None),
                default=None,
            )
            blended_rows.append(blended)

        blended_rows.sort(key=lambda r: float(r.get("dynamic_weight") or 0.0), reverse=True)
        return blended_rows

    async def get_today_observed_temp_bounds(
        self,
        cell_id: str,
        since_utc: datetime,
    ) -> Tuple[Optional[float], Optional[float]]:
        if not self.pool:
            return (None, None)
        async with self.pool.acquire() as conn:
            row = await conn.fetchrow(
                """
                SELECT MIN(actual_temp_c) AS min_t, MAX(actual_temp_c) AS max_t
                FROM forecast_snapshots
                WHERE cell_id = $1
                  AND verified = TRUE
                  AND target_hour >= $2
                  AND actual_temp_c IS NOT NULL;
                """,
                cell_id,
                since_utc,
            )
            return (
                float(row["min_t"]) if row and row["min_t"] is not None else None,
                float(row["max_t"]) if row and row["max_t"] is not None else None,
            )

    async def get_cell_rls_metadata(self, cell_id: str) -> Dict[str, Any]:
        if not self.pool:
            return {"radar_zr_factor": 1.0, "rls_updates": 0}
        async with self.pool.acquire() as conn:
            row = await conn.fetchrow(
                "SELECT radar_zr_factor, rls_updates, updated_at FROM cell_rls_state WHERE cell_id = $1",
                cell_id,
            )
            return dict(row) if row else {"radar_zr_factor": 1.0, "rls_updates": 0}

    async def get_station_reliability_map(self, station_ids: List[str]) -> Dict[str, Dict[str, float]]:
        if not self.pool or not station_ids:
            return {}
        async with self.pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT station_id, reliability_score, residual_bias_c, residual_mae_c
                FROM weather_stations
                WHERE station_id = ANY($1::text[]);
                """,
                station_ids,
            )
            return {
                r["station_id"]: {
                    "reliability_score": float(r["reliability_score"] or 1.0),
                    "residual_bias_c": float(r["residual_bias_c"] or 0.0),
                    "residual_mae_c": float(r["residual_mae_c"] or 0.6),
                }
                for r in rows
            }

    async def upsert_station_and_observation(
        self,
        station_id: str,
        name: str,
        network: str,
        lat: float,
        lon: float,
        elevation_m: float,
        observed_at: datetime,
        temp_c: float,
        dewpoint_c: Optional[float],
        humidity: Optional[int],
        wind_kmh: Optional[float],
        wind_dir: Optional[int],
        pressure_hpa: Optional[float],
        qc_passed: bool,
        qc_zscore: float,
        precip_rate_mm: float = 0.0,
        spatial_residual_c: float = 0.0,
    ) -> Tuple[float, float]:
        """
        Upserts station metadata, recursively updates the station's micro-site residual bias
        and reliability score (1 / variance vs. local station consensus), and records the observation.
        Returns (updated_reliability_score, updated_residual_bias_c).
        """
        if not self.pool:
            return (1.0, 0.0)
        abs_res = abs(spatial_residual_c)
        clamped_res = max(-5.0, min(5.0, spatial_residual_c))

        async with self.pool.acquire() as conn:
            row = await conn.fetchrow(
                """
                INSERT INTO weather_stations
                    (station_id, name, network, latitude, longitude, elevation_m, residual_bias_c, residual_mae_c, last_seen_at, geom)
                VALUES ($1, $2, $3, $4, $5, $6, $8::double precision * 0.15, GREATEST(0.25, $9::double precision), NOW(), ST_SetSRID(ST_MakePoint($5, $4), 4326))
                ON CONFLICT (station_id) DO UPDATE SET
                    last_seen_at = NOW(),
                    outlier_strikes = CASE WHEN $7 = FALSE THEN weather_stations.outlier_strikes + 1 ELSE weather_stations.outlier_strikes END,
                    residual_bias_c = CASE
                        WHEN $7 = TRUE THEN GREATEST(-3.5, LEAST(3.5, 0.90 * weather_stations.residual_bias_c + 0.10 * $8::double precision))
                        ELSE weather_stations.residual_bias_c
                    END,
                    residual_mae_c = GREATEST(0.20, LEAST(4.0, 0.88 * weather_stations.residual_mae_c + 0.12 * $9::double precision)),
                    reliability_score = CASE
                        WHEN $7 = FALSE THEN GREATEST(0.15, weather_stations.reliability_score - 0.12)
                        ELSE GREATEST(0.20, LEAST(1.0, 1.0 / (1.0 + 0.35 * POW(0.88 * weather_stations.residual_mae_c + 0.12 * $9::double precision, 2))))
                    END
                RETURNING reliability_score, residual_bias_c;
                """,
                station_id,
                name,
                network,
                lat,
                lon,
                elevation_m,
                qc_passed,
                clamped_res,
                abs_res,
            )
            await conn.execute(
                """
                INSERT INTO station_observations
                    (station_id, observed_at, temperature_c, dewpoint_c, humidity, wind_speed_kmh, wind_dir, pressure_hpa, precip_rate_mm, qc_passed, qc_zscore, spatial_residual_c)
                VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12)
                ON CONFLICT (station_id, observed_at) DO UPDATE SET
                    precip_rate_mm = GREATEST(station_observations.precip_rate_mm, EXCLUDED.precip_rate_mm),
                    pressure_hpa = COALESCE(EXCLUDED.pressure_hpa, station_observations.pressure_hpa),
                    spatial_residual_c = EXCLUDED.spatial_residual_c;
                """,
                station_id,
                observed_at,
                temp_c,
                dewpoint_c,
                humidity,
                wind_kmh,
                wind_dir,
                pressure_hpa,
                float(precip_rate_mm or 0.0),
                qc_passed,
                qc_zscore,
                clamped_res,
            )
            if row:
                return (round(float(row["reliability_score"]), 3), round(float(row["residual_bias_c"]), 2))
            return (1.0, 0.0)

    async def batch_upsert_stations_and_observations(
        self,
        records: List[Dict[str, Any]],
        observed_at: datetime,
    ) -> Dict[str, Tuple[float, float]]:
        """
        Batch-upserts N stations and their observations using two set-based UNNEST SQL
        statements inside a single pooled transaction (reducing 2N round-trips to 2).
        Returns mapping of station_id -> (reliability_score, residual_bias_c).
        """
        if not self.pool or not records:
            return {r["station_id"]: (1.0, 0.0) for r in records}

        results: Dict[str, Tuple[float, float]] = {r["station_id"]: (1.0, 0.0) for r in records}

        # Deduplicate and sort by station_id to guarantee conflict-free, deadlock-free UNNEST batches
        unique_by_id: Dict[str, Dict[str, Any]] = {}
        for rec in records:
            sid = str(rec["station_id"])
            if sid not in unique_by_id:
                unique_by_id[sid] = rec
        ordered_records = [unique_by_id[sid] for sid in sorted(unique_by_id)]

        ws_station_ids: List[str] = []
        ws_names: List[str] = []
        ws_networks: List[str] = []
        ws_lats: List[float] = []
        ws_lons: List[float] = []
        ws_elevs: List[float] = []
        ws_qc_passed: List[bool] = []
        ws_clamped_res: List[float] = []
        ws_abs_res: List[float] = []

        obs_temps: List[float] = []
        obs_dewpoints: List[Optional[float]] = []
        obs_humidities: List[Optional[int]] = []
        obs_winds: List[Optional[float]] = []
        obs_wind_dirs: List[Optional[int]] = []
        obs_pressures: List[Optional[float]] = []
        obs_precips: List[float] = []
        obs_qc_zscores: List[float] = []

        for c in ordered_records:
            spatial_res = float(c.get("spatial_residual_c") or 0.0)
            abs_res = abs(spatial_res)
            clamped_res = max(-5.0, min(5.0, spatial_res))
            qc_passed = bool(c.get("qc_passed", True))
            qc_zscore = float(c.get("qc_zscore") or 0.0)

            ws_station_ids.append(str(c["station_id"]))
            ws_names.append(str(c["name"]))
            ws_networks.append(str(c["network"]))
            ws_lats.append(float(c["lat"]))
            ws_lons.append(float(c["lon"]))
            ws_elevs.append(float(c["elev_m"]) if c.get("elev_m") is not None else 0.0)
            ws_qc_passed.append(qc_passed)
            ws_clamped_res.append(clamped_res)
            ws_abs_res.append(abs_res)

            obs_temps.append(float(c["raw_temp_c"]))
            obs_dewpoints.append(float(c["dewpoint_c"]) if c.get("dewpoint_c") is not None else None)
            obs_humidities.append(int(round(float(c["humidity"]))) if c.get("humidity") is not None else None)
            obs_winds.append(float(c["wind_kmh"]) if c.get("wind_kmh") is not None else None)
            obs_wind_dirs.append((int(round(float(c["wind_dir"]))) % 360) if c.get("wind_dir") is not None else None)
            obs_pressures.append(float(c["pressure_hpa"]) if c.get("pressure_hpa") is not None else None)
            obs_precips.append(float(c.get("precip_mmhr") or 0.0))
            obs_qc_zscores.append(qc_zscore)

        async with self.pool.acquire() as conn:
            async with conn.transaction():
                ws_rows = await conn.fetch(
                    """
                    WITH input_rows AS (
                        SELECT *
                        FROM UNNEST(
                            $1::text[],
                            $2::text[],
                            $3::text[],
                            $4::double precision[],
                            $5::double precision[],
                            $6::double precision[],
                            $7::boolean[],
                            $8::double precision[],
                            $9::double precision[]
                        ) AS u(station_id, name, network, latitude, longitude, elevation_m, qc_passed, clamped_res, abs_res)
                    ),
                    updated AS (
                        UPDATE weather_stations ws
                        SET last_seen_at = NOW(),
                            outlier_strikes = CASE WHEN u.qc_passed = FALSE THEN ws.outlier_strikes + 1 ELSE ws.outlier_strikes END,
                            residual_bias_c = CASE
                                WHEN u.qc_passed = TRUE THEN GREATEST(-3.5, LEAST(3.5, 0.90 * ws.residual_bias_c + 0.10 * u.clamped_res))
                                ELSE ws.residual_bias_c
                            END,
                            residual_mae_c = GREATEST(0.20, LEAST(4.0, 0.88 * ws.residual_mae_c + 0.12 * u.abs_res)),
                            reliability_score = CASE
                                WHEN u.qc_passed = FALSE THEN GREATEST(0.15, ws.reliability_score - 0.12)
                                ELSE GREATEST(0.20, LEAST(1.0, 1.0 / (1.0 + 0.35 * POW(0.88 * ws.residual_mae_c + 0.12 * u.abs_res, 2))))
                            END
                        FROM input_rows u
                        WHERE ws.station_id = u.station_id
                        RETURNING ws.station_id, ws.reliability_score, ws.residual_bias_c
                    ),
                    inserted AS (
                        INSERT INTO weather_stations
                            (station_id, name, network, latitude, longitude, elevation_m, residual_bias_c, residual_mae_c, last_seen_at, geom)
                        SELECT
                            u.station_id,
                            u.name,
                            u.network,
                            u.latitude,
                            u.longitude,
                            u.elevation_m,
                            u.clamped_res * 0.15,
                            GREATEST(0.25, u.abs_res),
                            NOW(),
                            ST_SetSRID(ST_MakePoint(u.longitude, u.latitude), 4326)
                        FROM input_rows u
                        WHERE NOT EXISTS (SELECT 1 FROM updated up WHERE up.station_id = u.station_id)
                        ON CONFLICT (station_id) DO NOTHING
                        RETURNING station_id, reliability_score, residual_bias_c
                    )
                    SELECT station_id, reliability_score, residual_bias_c FROM updated
                    UNION ALL
                    SELECT station_id, reliability_score, residual_bias_c FROM inserted;
                    """,
                    ws_station_ids,
                    ws_names,
                    ws_networks,
                    ws_lats,
                    ws_lons,
                    ws_elevs,
                    ws_qc_passed,
                    ws_clamped_res,
                    ws_abs_res,
                )
                for row in ws_rows:
                    results[row["station_id"]] = (
                        round(float(row["reliability_score"]), 3),
                        round(float(row["residual_bias_c"]), 2),
                    )

                await conn.execute(
                    """
                    INSERT INTO station_observations
                        (station_id, observed_at, temperature_c, dewpoint_c, humidity, wind_speed_kmh, wind_dir, pressure_hpa, precip_rate_mm, qc_passed, qc_zscore, spatial_residual_c)
                    SELECT
                        u.station_id,
                        $2::timestamptz,
                        u.temperature_c,
                        u.dewpoint_c,
                        u.humidity,
                        u.wind_speed_kmh,
                        u.wind_dir,
                        u.pressure_hpa,
                        u.precip_rate_mm,
                        u.qc_passed,
                        u.qc_zscore,
                        u.spatial_residual_c
                    FROM UNNEST(
                        $1::text[],
                        $3::double precision[],
                        $4::double precision[],
                        $5::integer[],
                        $6::double precision[],
                        $7::integer[],
                        $8::double precision[],
                        $9::double precision[],
                        $10::boolean[],
                        $11::double precision[],
                        $12::double precision[]
                    ) AS u(
                        station_id,
                        temperature_c,
                        dewpoint_c,
                        humidity,
                        wind_speed_kmh,
                        wind_dir,
                        pressure_hpa,
                        precip_rate_mm,
                        qc_passed,
                        qc_zscore,
                        spatial_residual_c
                    )
                    ON CONFLICT (station_id, observed_at) DO UPDATE SET
                        precip_rate_mm = GREATEST(station_observations.precip_rate_mm, EXCLUDED.precip_rate_mm),
                        pressure_hpa = COALESCE(EXCLUDED.pressure_hpa, station_observations.pressure_hpa),
                        spatial_residual_c = EXCLUDED.spatial_residual_c;
                    """,
                    ws_station_ids,
                    observed_at,
                    obs_temps,
                    obs_dewpoints,
                    obs_humidities,
                    obs_winds,
                    obs_wind_dirs,
                    obs_pressures,
                    obs_precips,
                    ws_qc_passed,
                    obs_qc_zscores,
                    ws_clamped_res,
                )
        return results

    async def has_expired_unverified_snapshots(self, cell_id: str) -> bool:
        """
        O(1) indexed check whether a cell has any unverified snapshots older than 3 hours
        that require past_hours=24 historical backfill from Open-Meteo.
        """
        if not self.pool:
            return False
        async with self.pool.acquire() as conn:
            val = await conn.fetchval(
                """
                SELECT EXISTS(
                    SELECT 1 FROM forecast_snapshots
                    WHERE cell_id = $1
                      AND verified = FALSE
                      AND target_hour < NOW() - INTERVAL '3 hours'
                );
                """,
                cell_id,
            )
            return bool(val)

    async def save_forecast_snapshots_and_verify(
        self,
        cell_id: str,
        model_forecasts: Dict[str, List[Optional[Dict[str, Any]]]],
        ground_truth_temp_c: Optional[float],
        ground_truth_precip_active: Optional[bool] = None,
        ground_truth_wind_kmh: Optional[float] = None,
        ground_truth_precip_mmhr: Optional[float] = None,
        radar_raw_mmhr: Optional[float] = None,
        obs_precip_checked: bool = True,
        consensus_hours: Optional[List[Dict[str, Any]]] = None,
        ground_truth_dewpoint_c: Optional[float] = None,
        ground_truth_wind_dir: Optional[int] = None,
        obs_has_precip_gauge: bool = False,
    ):
        """
        Recursive Grading & Constrained RLS Weighting Engine:
        1. Grades snapshots matching the current verification hour against ground-truth station observations
           (Temp, Dewpoint, Wind speed/vector, Precip Brier).
        2. Updates 3-parameter Diurnal Harmonic Bias Regression (beta0, beta_sin, beta_cos) per model
           at most once per model per cycle when zus_accuracy_v3 is enabled.
        3. Runs O(K^2) Constrained Recursive Least Squares (RLS) covariance updates across 3 horizon buckets
           (using sub-vector RLS in v3 so partial-horizon buckets still learn continuously).
        4. Recursively calibrates the cell's Radar Z-R / Virga attenuation factor when gauges or corroborated virga exist.
        5. Stores future forecast snapshots across 1h..168h lead times (plus ZUS_CONSENSUS) and prunes verified snapshots >14d old.
        """
        if not self.pool:
            return
        now = datetime.now(timezone.utc)
        current_hour = now.replace(minute=0, second=0, microsecond=0)
        obs_wet = 1.0 if ground_truth_precip_active else 0.0
        gt_wdir_int: Optional[int] = (
            (int(round(float(ground_truth_wind_dir))) % 360)
            if ground_truth_wind_dir is not None
            else None
        )
        use_v3 = bool(settings.zus_accuracy_v3)

        async with self.pool.acquire() as conn:
            # Load current model weights & diurnal bias harmonics for this cell
            w_rows = await conn.fetch(
                """
                SELECT model_name, mae_temp_c, bias_temp_c, bias_sin_c, bias_cos_c,
                       mae_wind_kmh, bias_wind_kmh, brier_precip,
                       mae_dewpoint_c, bias_dewpoint_c, rmse_wind_vec_kmh,
                       dynamic_weight, weight_short, weight_med, weight_ext,
                       weight_precip, weight_wind, samples_verified
                FROM model_accuracy_weights
                WHERE cell_id = $1;
                """,
                cell_id,
            )
            model_state: Dict[str, Dict[str, Any]] = {r["model_name"]: dict(r) for r in w_rows}

            rls_row = await conn.fetchrow(
                "SELECT model_order, cov_short, cov_med, cov_ext, radar_zr_factor, rls_updates, last_live_graded_hour FROM cell_rls_state WHERE cell_id = $1",
                cell_id,
            )
            should_grade_live_0h = (rls_row is None) or (rls_row.get("last_live_graded_hour") != current_hour)

            if ground_truth_temp_c is not None and model_state:
                # Step 1: Fetch unverified snapshots matching current_hour (exact temporal alignment in v2+)
                if settings.zus_accuracy_v2:
                    unverified = await conn.fetch(
                        """
                        SELECT id, model_name, target_hour, lead_hours, predicted_temp_c,
                               predicted_precip_prob, predicted_wind_kmh, wmo_code,
                               predicted_dewpoint_c, predicted_qpf_mm, predicted_wind_dir
                        FROM forecast_snapshots
                        WHERE cell_id = $1
                          AND verified = FALSE
                          AND target_hour = $2::timestamptz
                        ORDER BY lead_hours ASC;
                        """,
                        cell_id,
                        current_hour,
                    )
                else:
                    unverified = await conn.fetch(
                        """
                        SELECT id, model_name, target_hour, lead_hours, predicted_temp_c,
                               predicted_precip_prob, predicted_wind_kmh, wmo_code,
                               predicted_dewpoint_c, predicted_qpf_mm, predicted_wind_dir
                        FROM forecast_snapshots
                        WHERE cell_id = $1
                          AND verified = FALSE
                          AND target_hour <= $2::timestamptz
                          AND target_hour >= $2::timestamptz - INTERVAL '3 hours'
                        ORDER BY lead_hours ASC;
                        """,
                        cell_id,
                        current_hour,
                    )

                # Group verified predictions by lead_hours bucket so RLS can grade the full/active K-model vector
                bucket_vectors: Dict[str, Dict[str, float]] = {"short": {}, "med": {}, "ext": {}}
                verify_updates_batch: List[Tuple[Any, ...]] = []
                graded_models_step1: Set[str] = set()

                for row in unverified:
                    m_name = row["model_name"]
                    pred_t = float(row["predicted_temp_c"])
                    pred_w = float(row["predicted_wind_kmh"] or 0.0)
                    raw_pop = row["predicted_precip_prob"]
                    raw_dp = row["predicted_dewpoint_c"]
                    pred_dp: Optional[float] = float(raw_dp) if raw_dp is not None else None
                    raw_wdir = row["predicted_wind_dir"]
                    pred_wdir: Optional[int] = int(raw_wdir) if raw_wdir is not None else None

                    if settings.zus_accuracy_v2:
                        has_pop = (raw_pop is not None) and (int(raw_pop) >= 0) and obs_precip_checked
                        pred_prob = min(1.0, max(0.0, float(raw_pop) / 100.0)) if has_pop else None
                        brier_err = ((pred_prob - obs_wet) ** 2) if pred_prob is not None else None
                    else:
                        pred_prob = min(1.0, max(0.0, float(raw_pop or 0) / 100.0))
                        if int(row["wmo_code"] or 0) >= 51:
                            pred_prob = max(pred_prob, 0.75)
                        brier_err = (pred_prob - obs_wet) ** 2

                    abs_err = abs(pred_t - ground_truth_temp_c)
                    signed_bias = pred_t - ground_truth_temp_c
                    wind_err = (
                        abs(pred_w - ground_truth_wind_kmh)
                        if ground_truth_wind_kmh is not None
                        else None
                    )

                    if use_v3:
                        verify_updates_batch.append(
                            (
                                row["id"],
                                ground_truth_temp_c,
                                abs_err,
                                signed_bias,
                                ground_truth_wind_kmh,
                                wind_err,
                                brier_err,
                                ground_truth_dewpoint_c,
                                gt_wdir_int,
                            )
                        )
                    else:
                        verify_updates_batch.append(
                            (
                                row["id"],
                                ground_truth_temp_c,
                                abs_err,
                                signed_bias,
                                ground_truth_wind_kmh,
                                wind_err,
                                brier_err,
                            )
                        )

                    if m_name in model_state:
                        st = model_state[m_name]
                        t_hour = row["target_hour"].hour
                        lead_h = int(row["lead_hours"])
                        if use_v3:
                            # Anti-overfit: update recursive model weights at most once per model using lowest lead_hours >= 1
                            if lead_h >= 1 and m_name not in graded_models_step1:
                                graded_models_step1.add(m_name)
                                _update_model_state_metrics(
                                    st=st,
                                    utc_hour=t_hour,
                                    pred_temp_c=pred_t,
                                    pred_wind_kmh=pred_w,
                                    brier_err=brier_err,
                                    ground_truth_temp_c=ground_truth_temp_c,
                                    ground_truth_wind_kmh=ground_truth_wind_kmh,
                                    pred_dewpoint_c=pred_dp,
                                    ground_truth_dewpoint_c=ground_truth_dewpoint_c,
                                    pred_wind_dir=pred_wdir,
                                    ground_truth_wind_dir=gt_wdir_int,
                                    lr_bias=0.08,
                                    alpha_temp=0.14,
                                    alpha_other=0.12,
                                    update_v3_metrics=True,
                                )

                            b_corr_pred = pred_t - eval_diurnal_bias(
                                float(st["bias_temp_c"]),
                                float(st["bias_sin_c"]),
                                float(st["bias_cos_c"]),
                                t_hour,
                            )
                            if lead_h <= 6:
                                bucket_vectors["short"].setdefault(m_name, b_corr_pred)
                            elif lead_h <= 24:
                                bucket_vectors["med"].setdefault(m_name, b_corr_pred)
                            else:
                                bucket_vectors["ext"].setdefault(m_name, b_corr_pred)
                        else:
                            b0, b_sin, b_cos = _update_model_state_metrics(
                                st=st,
                                utc_hour=t_hour,
                                pred_temp_c=pred_t,
                                pred_wind_kmh=pred_w,
                                brier_err=brier_err,
                                ground_truth_temp_c=ground_truth_temp_c,
                                ground_truth_wind_kmh=ground_truth_wind_kmh,
                                pred_dewpoint_c=None,
                                ground_truth_dewpoint_c=None,
                                pred_wind_dir=None,
                                ground_truth_wind_dir=None,
                                lr_bias=0.08,
                                alpha_temp=0.14,
                                alpha_other=0.12,
                                update_v3_metrics=False,
                            )
                            b_corr_pred = pred_t - eval_diurnal_bias(b0, b_sin, b_cos, t_hour)
                            if lead_h <= 6:
                                bucket_vectors["short"][m_name] = b_corr_pred
                            elif lead_h <= 24:
                                bucket_vectors["med"][m_name] = b_corr_pred
                            else:
                                bucket_vectors["ext"][m_name] = b_corr_pred

                if verify_updates_batch:
                    if use_v3:
                        await conn.executemany(
                            """
                            UPDATE forecast_snapshots
                            SET verified = TRUE,
                                actual_temp_c = $2,
                                abs_error_c = $3,
                                signed_bias_c = $4,
                                actual_wind_kmh = $5,
                                wind_abs_error_kmh = $6,
                                brier_error = $7,
                                actual_dewpoint_c = $8,
                                actual_wind_dir = $9
                            WHERE id = $1;
                            """,
                            verify_updates_batch,
                        )
                    else:
                        await conn.executemany(
                            """
                            UPDATE forecast_snapshots
                            SET verified = TRUE,
                                actual_temp_c = $2,
                                abs_error_c = $3,
                                signed_bias_c = $4,
                                actual_wind_kmh = $5,
                                wind_abs_error_kmh = $6,
                                brier_error = $7
                            WHERE id = $1;
                            """,
                            verify_updates_batch,
                        )

                # Step 2: Also grade current-hour (0h) live stream against ground truth once per (cell_id, current_hour)
                now_hour_utc = current_hour.hour
                if should_grade_live_0h:
                    for m_name, hours in model_forecasts.items():
                        if not hours or hours[0] is None or m_name not in model_state:
                            continue
                        h0 = hours[0]
                        st = model_state[m_name]
                        pred_now = float(h0["temp_c"])
                        if use_v3 and m_name in graded_models_step1:
                            # Already updated weights/MAE/samples once from Step 1 snapshot;
                            # only populate missing short bucket vector deterministically.
                            bucket_vectors["short"].setdefault(
                                m_name,
                                pred_now - eval_diurnal_bias(
                                    float(st["bias_temp_c"]),
                                    float(st["bias_sin_c"]),
                                    float(st["bias_cos_c"]),
                                    now_hour_utc,
                                ),
                            )
                            continue

                        pred_w_now = float(h0.get("wind_kmh", 0.0))
                        raw_pop_0 = h0.get("precip_prob")
                        if settings.zus_accuracy_v2:
                            has_pop_0 = (raw_pop_0 is not None) and (int(raw_pop_0) >= 0) and obs_precip_checked
                            brier_err = (
                                (min(1.0, max(0.0, float(raw_pop_0) / 100.0)) - obs_wet) ** 2
                                if has_pop_0
                                else None
                            )
                        else:
                            pred_prob = min(1.0, max(0.0, float(raw_pop_0 or 0) / 100.0))
                            if int(h0.get("wmo_code", 0)) >= 51:
                                pred_prob = max(pred_prob, 0.75)
                            brier_err = (pred_prob - obs_wet) ** 2

                        raw_dp_0 = h0.get("dew_c") if h0.get("dew_c") is not None else h0.get("dewpoint_c")
                        pred_dp_0: Optional[float] = float(raw_dp_0) if raw_dp_0 is not None else None
                        raw_wdir_0 = h0.get("wind_dir") if h0.get("wind_dir") is not None else h0.get("wind_direction")
                        pred_wdir_0: Optional[int] = (
                            (int(round(float(raw_wdir_0))) % 360) if raw_wdir_0 is not None else None
                        )

                        b0, b_sin, b_cos = _update_model_state_metrics(
                            st=st,
                            utc_hour=now_hour_utc,
                            pred_temp_c=pred_now,
                            pred_wind_kmh=pred_w_now,
                            brier_err=brier_err,
                            ground_truth_temp_c=ground_truth_temp_c,
                            ground_truth_wind_kmh=ground_truth_wind_kmh,
                            pred_dewpoint_c=pred_dp_0,
                            ground_truth_dewpoint_c=ground_truth_dewpoint_c,
                            pred_wind_dir=pred_wdir_0,
                            ground_truth_wind_dir=gt_wdir_int,
                            lr_bias=0.06,
                            alpha_temp=0.10,
                            alpha_other=0.10,
                            update_v3_metrics=use_v3,
                        )

                        # Ensure 'short' bucket always has a complete K-model vector from hour 0 if snapshots weren't all present
                        if use_v3:
                            bucket_vectors["short"].setdefault(
                                m_name,
                                pred_now - eval_diurnal_bias(b0, b_sin, b_cos, now_hour_utc),
                            )
                        elif m_name not in bucket_vectors["short"]:
                            bucket_vectors["short"][m_name] = pred_now - eval_diurnal_bias(b0, b_sin, b_cos, now_hour_utc)
                elif verify_updates_batch:
                    for m_name, hours in model_forecasts.items():
                        if not hours or hours[0] is None or m_name not in model_state or m_name in bucket_vectors["short"]:
                            continue
                        st = model_state[m_name]
                        pred_now = float(hours[0]["temp_c"])
                        bucket_vectors["short"][m_name] = pred_now - eval_diurnal_bias(
                            float(st["bias_temp_c"]),
                            float(st["bias_sin_c"]),
                            float(st["bias_cos_c"]),
                            now_hour_utc,
                        )

                if bool(verify_updates_batch) or should_grade_live_0h:
                    # Step 3: Execute Constrained Recursive Least Squares (RLS) Covariance Updates per Horizon Bucket
                    if rls_row:
                        model_order = [m for m in rls_row["model_order"] if m in model_state]
                        k = len(model_order)
                        cov_short = list(rls_row["cov_short"]) if len(rls_row["cov_short"]) == k * k else _init_identity_cov(k)
                        cov_med = list(rls_row["cov_med"]) if len(rls_row["cov_med"]) == k * k else _init_identity_cov(k)
                        cov_ext = list(rls_row["cov_ext"]) if len(rls_row["cov_ext"]) == k * k else _init_identity_cov(k)
                        zr_factor = float(rls_row["radar_zr_factor"] or 1.0)
                        rls_updates = int(rls_row["rls_updates"] or 0)

                        if use_v3:
                            # Short-range (1-6h) sub-vector RLS update
                            w_s = [float(model_state[m]["weight_short"]) for m in model_order]
                            new_w_s, cov_short, updated_s = _rls_ensemble_substep(
                                w_s, cov_short, model_order, bucket_vectors["short"], ground_truth_temp_c
                            )
                            if updated_s:
                                for idx, m in enumerate(model_order):
                                    model_state[m]["weight_short"] = new_w_s[idx]

                            # Medium-range (7-24h) sub-vector RLS update
                            w_m = [float(model_state[m]["weight_med"]) for m in model_order]
                            new_w_m, cov_med, updated_m = _rls_ensemble_substep(
                                w_m, cov_med, model_order, bucket_vectors["med"], ground_truth_temp_c
                            )
                            if updated_m:
                                for idx, m in enumerate(model_order):
                                    model_state[m]["weight_med"] = new_w_m[idx]
                            else:
                                for m in model_order:
                                    model_state[m]["weight_med"] = (
                                        0.85 * float(model_state[m]["weight_med"])
                                        + 0.15 * float(model_state[m]["weight_short"])
                                    )
                                med_sum = sum(float(model_state[m]["weight_med"]) for m in model_order) or 1.0
                                for m in model_order:
                                    model_state[m]["weight_med"] = round(float(model_state[m]["weight_med"]) / med_sum, 4)

                            # Extended-range (25h+) sub-vector RLS update (learns continuously even when HRRR drops out)
                            w_e = [float(model_state[m]["weight_ext"]) for m in model_order]
                            new_w_e, cov_ext, updated_e = _rls_ensemble_substep(
                                w_e, cov_ext, model_order, bucket_vectors["ext"], ground_truth_temp_c
                            )
                            if updated_e:
                                for idx, m in enumerate(model_order):
                                    model_state[m]["weight_ext"] = new_w_e[idx]

                            if updated_s or updated_m or updated_e:
                                rls_updates += 1

                            # Calibrate Radar Z-R / Virga attenuation factor only with an actual gauge or corroborated dry virga
                            if (
                                obs_has_precip_gauge
                                and radar_raw_mmhr is not None
                                and radar_raw_mmhr >= 0.25
                                and ground_truth_precip_mmhr is not None
                            ):
                                ratio = max(0.35, min(1.75, (ground_truth_precip_mmhr + 0.15) / (radar_raw_mmhr + 0.15)))
                                zr_factor = round(max(0.45, min(1.50, 0.90 * zr_factor + 0.10 * ratio)), 3)
                            elif (
                                obs_precip_checked
                                and not ground_truth_precip_active
                                and radar_raw_mmhr is not None
                                and radar_raw_mmhr >= 0.35
                            ):
                                ratio = max(0.35, min(1.75, 0.15 / (radar_raw_mmhr + 0.15)))
                                zr_factor = round(max(0.45, min(1.50, 0.90 * zr_factor + 0.10 * ratio)), 3)
                        else:
                            # Short-range (1-6h) RLS update
                            if all(m in bucket_vectors["short"] for m in model_order):
                                w_s = [float(model_state[m]["weight_short"]) for m in model_order]
                                x_s = [bucket_vectors["short"][m] for m in model_order]
                                new_w_s, cov_short = _rls_ensemble_step(w_s, cov_short, x_s, ground_truth_temp_c)
                                for idx, m in enumerate(model_order):
                                    model_state[m]["weight_short"] = new_w_s[idx]
                                rls_updates += 1

                            # Medium-range (7-24h) RLS update
                            if all(m in bucket_vectors["med"] for m in model_order):
                                w_m = [float(model_state[m]["weight_med"]) for m in model_order]
                                x_m = [bucket_vectors["med"][m] for m in model_order]
                                new_w_m, cov_med = _rls_ensemble_step(w_m, cov_med, x_m, ground_truth_temp_c)
                                for idx, m in enumerate(model_order):
                                    model_state[m]["weight_med"] = new_w_m[idx]
                            else:
                                # Gently nudge medium weights toward short skill when waiting for 12-24h snapshots, preserving simplex sum
                                for m in model_order:
                                    model_state[m]["weight_med"] = (
                                        0.85 * float(model_state[m]["weight_med"])
                                        + 0.15 * float(model_state[m]["weight_short"])
                                    )
                                med_sum = sum(float(model_state[m]["weight_med"]) for m in model_order) or 1.0
                                for m in model_order:
                                    model_state[m]["weight_med"] = round(float(model_state[m]["weight_med"]) / med_sum, 4)

                            # Extended-range (25h+) RLS update
                            if all(m in bucket_vectors["ext"] for m in model_order):
                                w_e = [float(model_state[m]["weight_ext"]) for m in model_order]
                                x_e = [bucket_vectors["ext"][m] for m in model_order]
                                new_w_e, cov_ext = _rls_ensemble_step(w_e, cov_ext, x_e, ground_truth_temp_c)
                                for idx, m in enumerate(model_order):
                                    model_state[m]["weight_ext"] = new_w_e[idx]

                            # Calibrate Radar Z-R / Virga attenuation factor when radar echoes or station precip are present
                            if radar_raw_mmhr is not None and radar_raw_mmhr >= 0.25 and ground_truth_precip_mmhr is not None:
                                ratio = max(0.35, min(1.75, (ground_truth_precip_mmhr + 0.15) / (radar_raw_mmhr + 0.15)))
                                zr_factor = round(max(0.45, min(1.50, 0.90 * zr_factor + 0.10 * ratio)), 3)

                        await conn.execute(
                            """
                            UPDATE cell_rls_state
                            SET cov_short = $2,
                                cov_med = $3,
                                cov_ext = $4,
                                radar_zr_factor = $5,
                                rls_updates = $6,
                                last_live_graded_hour = $7,
                                updated_at = NOW()
                            WHERE cell_id = $1;
                            """,
                            cell_id,
                            cov_short,
                            cov_med,
                            cov_ext,
                            zr_factor,
                            rls_updates,
                            current_hour,
                        )

                    # Step 4: Compute decoupled per-variable weights (Temp composite, Precip Brier, Wind MAE) & persist
                    raw_comp: Dict[str, float] = {}
                    raw_precip_w: Dict[str, float] = {}
                    raw_wind_w: Dict[str, float] = {}
                    for m, st in model_state.items():
                        rls_blend = (
                            0.45 * float(st["weight_short"])
                            + 0.35 * float(st["weight_med"])
                            + 0.20 * float(st["weight_ext"])
                        )
                        brier_val = max(0.02, float(st["brier_precip"]))
                        wind_mae_val = max(0.5, float(st["mae_wind_kmh"]))
                        brier_mod = 1.0 / (1.0 + 1.8 * brier_val)
                        wind_mod = 1.0 / (1.0 + 0.04 * wind_mae_val)
                        raw_comp[m] = rls_blend * brier_mod * wind_mod
                        raw_precip_w[m] = 1.0 / ((0.04 + brier_val) ** 1.5)
                        raw_wind_w[m] = 1.0 / ((1.0 + wind_mae_val) ** 1.5)

                    total_comp = sum(raw_comp.values()) or 1.0
                    total_precip_w = sum(raw_precip_w.values()) or 1.0
                    total_wind_w = sum(raw_wind_w.values()) or 1.0
                    weight_updates_batch: List[Tuple[Any, ...]] = []
                    for m, st in model_state.items():
                        comp_w = round(raw_comp[m] / total_comp, 4)
                        prec_w = round(raw_precip_w[m] / total_precip_w, 4)
                        wind_w = round(raw_wind_w[m] / total_wind_w, 4)
                        acc_pct = round(
                            max(
                                70.0,
                                min(
                                    99.4,
                                    100.0
                                    - (float(st["mae_temp_c"]) * 3.1)
                                    - (float(st["brier_precip"]) * 7.5)
                                    - (max(0.0, float(st["mae_wind_kmh"]) - 2.5) * 0.25),
                                ),
                            ),
                            1,
                        )
                        mae_dp_val = float(st["mae_dewpoint_c"]) if st.get("mae_dewpoint_c") is not None else 1.5
                        bias_dp_val = float(st["bias_dewpoint_c"]) if st.get("bias_dewpoint_c") is not None else 0.0
                        rmse_wvec_val = float(st["rmse_wind_vec_kmh"]) if st.get("rmse_wind_vec_kmh") is not None else 4.0
                        weight_updates_batch.append(
                            (
                                cell_id,
                                m,
                                round(float(st["mae_temp_c"]), 3),
                                round(float(st["bias_temp_c"]), 4),
                                round(float(st["bias_sin_c"]), 4),
                                round(float(st["bias_cos_c"]), 4),
                                round(float(st["mae_wind_kmh"]), 2),
                                round(float(st["bias_wind_kmh"]), 2),
                                round(float(st["brier_precip"]), 4),
                                comp_w,
                                round(float(st["weight_short"]), 4),
                                round(float(st["weight_med"]), 4),
                                round(float(st["weight_ext"]), 4),
                                acc_pct,
                                int(st["samples_verified"]),
                                prec_w,
                                wind_w,
                                round(mae_dp_val, 3),
                                round(bias_dp_val, 4),
                                round(rmse_wvec_val, 2),
                            )
                        )
                    if weight_updates_batch:
                        await conn.executemany(
                            """
                            UPDATE model_accuracy_weights
                            SET mae_temp_c = $3,
                                bias_temp_c = $4,
                                bias_sin_c = $5,
                                bias_cos_c = $6,
                                mae_wind_kmh = $7,
                                bias_wind_kmh = $8,
                                brier_precip = $9,
                                dynamic_weight = $10,
                                weight_short = $11,
                                weight_med = $12,
                                weight_ext = $13,
                                accuracy_pct = $14,
                                samples_verified = $15,
                                weight_precip = $16,
                                weight_wind = $17,
                                mae_dewpoint_c = $18,
                                bias_dewpoint_c = $19,
                                rmse_wind_vec_kmh = $20,
                                updated_at = NOW()
                            WHERE cell_id = $1 AND model_name = $2;
                            """,
                            weight_updates_batch,
                        )

            # Step 5: Store future forecast snapshots across 1h..168h horizons
            lead_schedule = (1, 3, 6, 12, 24, 48, 72, 120, 168) if settings.zus_accuracy_v2 else (1, 3, 6, 12, 24, 48)
            default_pop = -1 if settings.zus_accuracy_v2 else 0
            snapshot_inserts_batch: List[Tuple[Any, ...]] = []
            for model_name, hours in model_forecasts.items():
                for lead in lead_schedule:
                    if lead < len(hours) and hours[lead] is not None:
                        snapshot_inserts_batch.append(
                            _build_snapshot_insert_tuple(
                                cell_id, model_name, now, lead, hours[lead], default_none_pop=default_pop
                            )
                        )
            if consensus_hours:
                for lead in lead_schedule:
                    if lead < len(consensus_hours) and consensus_hours[lead] is not None:
                        snapshot_inserts_batch.append(
                            _build_snapshot_insert_tuple(
                                cell_id, "ZUS_CONSENSUS", now, lead, consensus_hours[lead], default_none_pop=-1
                            )
                        )
            if snapshot_inserts_batch:
                await conn.executemany(
                    """
                    INSERT INTO forecast_snapshots
                        (cell_id, model_name, issued_at, target_hour, lead_hours,
                         predicted_temp_c, predicted_precip_prob, predicted_wind_kmh, wmo_code,
                         predicted_dewpoint_c, predicted_qpf_mm, predicted_wind_dir)
                    VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12)
                    ON CONFLICT (cell_id, model_name, target_hour, lead_hours) DO NOTHING;
                    """,
                    snapshot_inserts_batch,
                )

            # Lightweight housekeeping: prune verified snapshots older than 14 days so disk stays compact
            await conn.execute(
                """
                DELETE FROM forecast_snapshots
                WHERE cell_id = $1
                  AND verified = TRUE
                  AND target_hour < NOW() - INTERVAL '14 days';
                """,
                cell_id,
            )

    async def archive_consensus_snapshots(
        self,
        cell_id: str,
        consensus_hours: List[Dict[str, Any]],
    ) -> None:
        """Archives final ZUS_CONSENSUS predictions across 1h..168h for live benchmark verification."""
        if not self.pool or not consensus_hours:
            return
        now = datetime.now(timezone.utc)
        lead_schedule = (1, 3, 6, 12, 24, 48, 72, 120, 168)
        batch: List[Tuple[Any, ...]] = []
        for lead in lead_schedule:
            if lead < len(consensus_hours) and consensus_hours[lead] is not None:
                batch.append(
                    _build_snapshot_insert_tuple(
                        cell_id, "ZUS_CONSENSUS", now, lead, consensus_hours[lead], default_none_pop=-1
                    )
                )
        if batch:
            async with self.pool.acquire() as conn:
                await conn.executemany(
                    """
                    INSERT INTO forecast_snapshots
                        (cell_id, model_name, issued_at, target_hour, lead_hours,
                         predicted_temp_c, predicted_precip_prob, predicted_wind_kmh, wmo_code,
                         predicted_dewpoint_c, predicted_qpf_mm, predicted_wind_dir)
                    VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12)
                    ON CONFLICT (cell_id, model_name, target_hour, lead_hours) DO NOTHING;
                    """,
                    batch,
                )

    async def record_doppler_frame(
        self,
        frame_id: str,
        frame_time: datetime,
        grid_shape: str,
        resolution_km: float,
        max_dbz: float,
        echo_coverage_pct: float,
        storm_cells_detected: int,
        raw_bytes: int,
        is_nowcast: bool = False,
        backfilled: bool = False,
    ):
        if not self.pool:
            return
        async with self.pool.acquire() as conn:
            await conn.execute(
                """
                INSERT INTO doppler_grid_frames
                    (frame_id, frame_time, grid_shape, resolution_km, max_dbz, echo_coverage_pct, storm_cells_detected, raw_bytes, is_nowcast, backfilled, ingested_at)
                VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, NOW())
                ON CONFLICT (frame_id) DO UPDATE SET
                    max_dbz = EXCLUDED.max_dbz,
                    echo_coverage_pct = EXCLUDED.echo_coverage_pct,
                    storm_cells_detected = EXCLUDED.storm_cells_detected,
                    raw_bytes = EXCLUDED.raw_bytes,
                    ingested_at = NOW();
                """,
                frame_id,
                frame_time,
                grid_shape,
                resolution_km,
                max_dbz,
                echo_coverage_pct,
                storm_cells_detected,
                raw_bytes,
                is_nowcast,
                backfilled,
            )

    async def get_existing_doppler_frame_ids(self, since_dt: datetime) -> Set[str]:
        if not self.pool:
            return set()
        async with self.pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT frame_id FROM doppler_grid_frames
                WHERE frame_time >= $1 AND is_nowcast = FALSE;
                """,
                since_dt,
            )
            return {str(r["frame_id"]) for r in rows}

    async def backfill_expired_snapshots(
        self, cell_id: str, past_hourly_temps: Dict[datetime, float]
    ) -> int:
        """
        Grades unverified forecast_snapshots whose target_hour has already passed against
        elevation-adjusted PostGIS station_observations within 45km of the cell.
        """
        if not self.pool:
            return 0
        now = datetime.now(timezone.utc)
        current_hour = now.replace(minute=0, second=0, microsecond=0)
        cutoff_hour = current_hour if settings.zus_accuracy_v2 else (now - timedelta(hours=3))
        graded_count = 0
        async with self.pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT id, model_name, target_hour, predicted_temp_c
                FROM forecast_snapshots
                WHERE cell_id = $1
                  AND verified = FALSE
                  AND target_hour < $2::timestamptz;
                """,
                cell_id,
                cutoff_hour,
            )
            if not rows:
                return 0

            # Lookup QC-passed station observations within 45km, elevation-adjusted to cell altitude
            station_obs_rows = await conn.fetch(
                """
                SELECT date_trunc('hour', o.observed_at) AS obs_hour,
                       AVG(
                           o.temperature_c + GREATEST(
                               -6.0,
                               LEAST(
                                   6.0,
                                   ((CASE WHEN s.elevation_m IS NOT NULL AND c.elevation_m IS NOT NULL THEN (s.elevation_m - c.elevation_m) ELSE 0.0 END) / 1000.0) * 6.5
                               )
                           )
                       ) AS avg_temp_c
                FROM station_observations o
                JOIN weather_stations s ON s.station_id = o.station_id
                JOIN tracked_cells c ON c.cell_id = $1
                WHERE o.qc_passed = TRUE
                  AND o.observed_at >= $2::timestamptz - INTERVAL '172 hours'
                  AND ST_DWithin(s.geom::geography, c.geom::geography, 45000)
                GROUP BY obs_hour;
                """,
                cell_id,
                now,
            )
            real_station_hourly = {
                r["obs_hour"].replace(minute=0, second=0, microsecond=0): float(r["avg_temp_c"])
                for r in station_obs_rows
                if r["obs_hour"] is not None and r["avg_temp_c"] is not None
            }

            stale_cutoff = now - timedelta(hours=6)
            for row in rows:
                th = row["target_hour"].replace(minute=0, second=0, microsecond=0)
                truth_c, is_real_obs = resolve_backfill_truth(
                    th,
                    real_station_hourly,
                    past_hourly_temps,
                    use_v2=settings.zus_accuracy_v2,
                )
                if truth_c is not None:
                    pred_c = float(row["predicted_temp_c"])
                    abs_err = abs(pred_c - truth_c)
                    signed_bias = pred_c - truth_c
                    alpha = 0.10 if is_real_obs else 0.03
                    await conn.execute(
                        """
                        UPDATE forecast_snapshots
                        SET verified = TRUE,
                            actual_temp_c = $2,
                            abs_error_c = $3,
                            signed_bias_c = $4
                        WHERE id = $1;
                        """,
                        row["id"],
                        truth_c,
                        abs_err,
                        signed_bias,
                    )
                    if is_real_obs or not settings.zus_accuracy_v2:
                        await conn.execute(
                            """
                            UPDATE model_accuracy_weights
                            SET mae_temp_c = GREATEST(0.25, (1.0 - $5::double precision) * mae_temp_c + $5::double precision * $3::double precision),
                                bias_temp_c = (1.0 - $5::double precision) * bias_temp_c + $5::double precision * $4::double precision,
                                samples_verified = samples_verified + 1,
                                updated_at = NOW()
                            WHERE cell_id = $1 AND model_name = $2;
                            """,
                            cell_id,
                            row["model_name"],
                            abs_err,
                            signed_bias,
                            alpha,
                        )
                    graded_count += 1
                elif settings.zus_accuracy_v2 and th < stale_cutoff:
                    await conn.execute(
                        "UPDATE forecast_snapshots SET verified = TRUE WHERE id = $1;",
                        row["id"],
                    )
        return graded_count

    async def get_database_stats(self) -> Dict[str, Any]:
        if not self.pool:
            return {"connected": False}
        async with self.pool.acquire() as conn:
            cells_count = await conn.fetchval("SELECT COUNT(*) FROM tracked_cells;")
            stations_count = await conn.fetchval("SELECT COUNT(*) FROM weather_stations;")
            obs_count = await conn.fetchval("SELECT COUNT(*) FROM station_observations;")
            snapshots_count = await conn.fetchval("SELECT COUNT(*) FROM forecast_snapshots;")
            verified_count = await conn.fetchval("SELECT COUNT(*) FROM forecast_snapshots WHERE verified = TRUE;")
            rls_updates_total = await conn.fetchval("SELECT COALESCE(SUM(rls_updates), 0) FROM cell_rls_state;")
            doppler_count = await conn.fetchval("SELECT COUNT(*) FROM doppler_grid_frames;")
            backfilled_count = await conn.fetchval("SELECT COUNT(*) FROM doppler_grid_frames WHERE backfilled = TRUE;")
            db_size = await conn.fetchval("SELECT pg_size_pretty(pg_database_size(current_database()));")
            postgis_ver = await conn.fetchval("SELECT PostGIS_Lib_Version();")

            cells = await conn.fetch(
                """
                SELECT c.cell_id, c.city_name, c.region_mode, c.elevation_m, c.request_count, c.last_requested_at,
                       COALESCE(r.rls_updates, 0) AS rls_updates, COALESCE(r.radar_zr_factor, 1.0) AS radar_zr_factor
                FROM tracked_cells c
                LEFT JOIN cell_rls_state r ON r.cell_id = c.cell_id
                ORDER BY c.last_requested_at DESC
                LIMIT 10;
                """
            )
            latest_doppler = await conn.fetchrow(
                """
                SELECT frame_id, frame_time, grid_shape, max_dbz, echo_coverage_pct, storm_cells_detected
                FROM doppler_grid_frames
                WHERE is_nowcast = FALSE
                ORDER BY frame_time DESC
                LIMIT 1;
                """
            )
            return {
                "connected": True,
                "engine": f"PostgreSQL 16 + PostGIS {postgis_ver} (Constrained RLS + Harmonic MOS)",
                "database_size": db_size,
                "tracked_cells_count": cells_count,
                "stations_indexed": stations_count,
                "station_observations_stored": obs_count,
                "forecast_snapshots_stored": snapshots_count,
                "verified_predictions_count": verified_count,
                "rls_covariance_updates": int(rls_updates_total or 0),
                "doppler_frames_indexed": doppler_count,
                "doppler_backfilled_frames": backfilled_count,
                "latest_doppler_frame": dict(latest_doppler) if latest_doppler else None,
                "active_cells": [dict(c) for c in cells],
            }

    async def record_radar_nowcast_verification(self, rows: List[Dict[str, Any]]) -> None:
        """Batch-upserts radar nowcast contingency & dBZ verification rows into radar_nowcast_verification."""
        if not self.pool or not rows:
            return

        def _coerce_ts(val: Any) -> datetime:
            if isinstance(val, datetime):
                return val if val.tzinfo is not None else val.replace(tzinfo=timezone.utc)
            dt = datetime.fromisoformat(str(val).replace("Z", "+00:00"))
            return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)

        issued_ats: List[datetime] = []
        valid_ats: List[datetime] = []
        lead_minutes_list: List[int] = []
        threshold_dbz_list: List[float] = []
        hits_list: List[int] = []
        misses_list: List[int] = []
        false_alarms_list: List[int] = []
        correct_negatives_list: List[int] = []
        csi_list: List[float] = []
        pod_list: List[float] = []
        far_list: List[float] = []
        bias_score_list: List[float] = []
        mae_dbz_list: List[float] = []
        flow_engines_list: List[str] = []

        for r in rows:
            issued_ats.append(_coerce_ts(r["issued_at"]))
            valid_ats.append(_coerce_ts(r["valid_at"]))
            lead_minutes_list.append(int(r["lead_minutes"]))
            threshold_dbz_list.append(float(r["threshold_dbz"]))
            hits_list.append(int(r["hits"]))
            misses_list.append(int(r["misses"]))
            false_alarms_list.append(int(r["false_alarms"]))
            correct_negatives_list.append(int(r["correct_negatives"]))
            csi_list.append(float(r["csi"]))
            pod_list.append(float(r["pod"]))
            far_list.append(float(r["far"]))
            bias_score_list.append(float(r["bias_score"]))
            mae_dbz_list.append(float(r["mae_dbz"]))
            flow_engines_list.append(str(r.get("flow_engine") or "unknown"))

        async with self.pool.acquire() as conn:
            await conn.execute(
                """
                INSERT INTO radar_nowcast_verification (
                    issued_at, valid_at, lead_minutes, threshold_dbz,
                    hits, misses, false_alarms, correct_negatives,
                    csi, pod, far, bias_score, mae_dbz, flow_engine
                )
                SELECT *
                FROM UNNEST(
                    $1::timestamptz[],
                    $2::timestamptz[],
                    $3::integer[],
                    $4::double precision[],
                    $5::integer[],
                    $6::integer[],
                    $7::integer[],
                    $8::integer[],
                    $9::double precision[],
                    $10::double precision[],
                    $11::double precision[],
                    $12::double precision[],
                    $13::double precision[],
                    $14::text[]
                )
                ON CONFLICT (issued_at, lead_minutes, threshold_dbz) DO NOTHING;
                """,
                issued_ats,
                valid_ats,
                lead_minutes_list,
                threshold_dbz_list,
                hits_list,
                misses_list,
                false_alarms_list,
                correct_negatives_list,
                csi_list,
                pod_list,
                far_list,
                bias_score_list,
                mae_dbz_list,
                flow_engines_list,
            )

    async def ensure_benchmark_cells(
        self,
        cells: List[Tuple[str, float, float, str]],
    ) -> List[Dict[str, Any]]:
        """
        Upserts canonical US microclimate benchmark cells (city_name, lat, lon, regime_tag)
        with is_benchmark = TRUE and regime_tag set, and ensures model_accuracy_weights
        and cell_rls_state rows exist for each cell.
        """
        if not self.pool or not cells:
            return []

        results: List[Dict[str, Any]] = []
        async with self.pool.acquire() as conn:
            for city_name, lat, lon, regime_tag in cells:
                f_lat = float(lat)
                f_lon = float(lon)
                cell_id = self.make_cell_id(f_lat, f_lon)
                in_conus = self.is_conus_region(f_lat, f_lon)
                region_mode = "US_HYPERLOCAL" if self.is_us_region(f_lat, f_lon) else "GLOBAL_ENSEMBLE"

                await conn.execute(
                    """
                    INSERT INTO tracked_cells
                        (cell_id, city_name, latitude, longitude, elevation_m, region_mode, is_coastal, is_benchmark, regime_tag, request_count, last_requested_at, geom)
                    VALUES ($1, $2, $3, $4, 0.0, $5, FALSE, TRUE, $6, 1, NOW(), ST_SetSRID(ST_MakePoint($4, $3), 4326))
                    ON CONFLICT (cell_id) DO UPDATE SET
                        city_name = CASE
                            WHEN EXCLUDED.city_name NOT IN ('', 'Unknown Location')
                                 AND EXCLUDED.city_name !~ '^-?[0-9]+\\.[0-9]+,\\s*-?[0-9]+\\.[0-9]+$'
                            THEN EXCLUDED.city_name
                            ELSE tracked_cells.city_name
                        END,
                        is_benchmark = TRUE,
                        regime_tag = EXCLUDED.regime_tag,
                        last_requested_at = NOW();
                    """,
                    cell_id,
                    city_name,
                    f_lat,
                    f_lon,
                    region_mode,
                    regime_tag,
                )
                await self._seed_cell_models_and_rls(conn, cell_id, region_mode, in_conus)
                results.append(
                    {
                        "cell_id": cell_id,
                        "city_name": city_name,
                        "latitude": f_lat,
                        "longitude": f_lon,
                        "region_mode": region_mode,
                        "is_benchmark": True,
                        "regime_tag": regime_tag,
                    }
                )
        return results

    async def get_accuracy_report(self, days: int = 14) -> Dict[str, Any]:
        """
        Builds a structured verification report over the trailing `days` window:
        - Model leaderboard grouped by model_name and horizon (short <=6h, med 7..24h, ext >=25h)
        - Microclimate regime breakdown grouped by tracked_cells.regime_tag
        - Radar nowcast contingency & MAE summary grouped by (lead_minutes, threshold_dbz)
        - Active runtime feature flags
        """
        days_clamped = max(1, min(365, int(days)))
        feature_flags = {
            "zusAccuracyV2": bool(settings.zus_accuracy_v2),
            "zusAccuracyV3": bool(settings.zus_accuracy_v3),
            "glmEnabled": bool(settings.glm_enabled),
            "mrmsDualPolEnabled": bool(settings.mrms_dualpol_enabled),
        }
        if not self.pool:
            return {
                "connected": False,
                "windowDays": days_clamped,
                "leaderboard": [],
                "byHorizon": {"short": [], "med": [], "ext": []},
                "regimes": [],
                "radarNowcast": [],
                "featureFlags": feature_flags,
            }

        def _round_opt(val: Any, digits: int) -> Optional[float]:
            return round(float(val), digits) if val is not None else None

        def _format_metric_row(r: Any) -> Dict[str, Any]:
            return {
                "samples": int(r["samples"] or 0),
                "maeTempC": _round_opt(r["mae_temp_c"], 3),
                "rmseTempC": _round_opt(r["rmse_temp_c"], 3),
                "biasTempC": _round_opt(r["bias_temp_c"], 3),
                "maeDewpointC": _round_opt(r["mae_dewpoint_c"], 3),
                "biasDewpointC": _round_opt(r["bias_dewpoint_c"], 3),
                "maeWindKmh": _round_opt(r["mae_wind_kmh"], 2),
                "biasWindKmh": _round_opt(r["bias_wind_kmh"], 2),
                "rmseWindVecKmh": _round_opt(r["rmse_wind_vec_kmh"], 2),
                "brierPrecip": _round_opt(r["brier_precip"], 4),
            }

        async with self.pool.acquire() as conn:
            lb_rows = await conn.fetch(
                """
                SELECT model_name,
                       CASE
                           WHEN lead_hours <= 6 THEN 'short'
                           WHEN lead_hours <= 24 THEN 'med'
                           ELSE 'ext'
                       END AS horizon,
                       COUNT(abs_error_c) AS samples,
                       AVG(abs_error_c) AS mae_temp_c,
                       SQRT(AVG(POWER(abs_error_c, 2))) AS rmse_temp_c,
                       AVG(signed_bias_c) AS bias_temp_c,
                       AVG(ABS(predicted_dewpoint_c - actual_dewpoint_c))
                           FILTER (WHERE predicted_dewpoint_c IS NOT NULL AND actual_dewpoint_c IS NOT NULL) AS mae_dewpoint_c,
                       AVG(predicted_dewpoint_c - actual_dewpoint_c)
                           FILTER (WHERE predicted_dewpoint_c IS NOT NULL AND actual_dewpoint_c IS NOT NULL) AS bias_dewpoint_c,
                       AVG(wind_abs_error_kmh) AS mae_wind_kmh,
                       AVG(predicted_wind_kmh - actual_wind_kmh)
                           FILTER (WHERE actual_wind_kmh IS NOT NULL) AS bias_wind_kmh,
                       SQRT(AVG(GREATEST(
                           0.0,
                           POWER(predicted_wind_kmh, 2) + POWER(actual_wind_kmh, 2)
                           - 2.0 * predicted_wind_kmh * actual_wind_kmh * COS(RADIANS(predicted_wind_dir - actual_wind_dir))
                       )) FILTER (WHERE actual_wind_kmh IS NOT NULL AND predicted_wind_dir IS NOT NULL AND actual_wind_dir IS NOT NULL)) AS rmse_wind_vec_kmh,
                       AVG(brier_error) AS brier_precip
                FROM forecast_snapshots
                WHERE verified = TRUE
                  AND actual_temp_c IS NOT NULL
                  AND target_hour >= NOW() - make_interval(days => $1)
                GROUP BY GROUPING SETS (
                    (model_name, CASE WHEN lead_hours <= 6 THEN 'short' WHEN lead_hours <= 24 THEN 'med' ELSE 'ext' END),
                    (model_name)
                )
                ORDER BY model_name, horizon NULLS FIRST;
                """,
                days_clamped,
            )

            regime_rows = await conn.fetch(
                """
                SELECT c.regime_tag,
                       fs.model_name,
                       CASE
                           WHEN fs.lead_hours <= 6 THEN 'short'
                           WHEN fs.lead_hours <= 24 THEN 'med'
                           ELSE 'ext'
                       END AS horizon,
                       COUNT(fs.abs_error_c) AS samples,
                       AVG(fs.abs_error_c) AS mae_temp_c,
                       SQRT(AVG(POWER(fs.abs_error_c, 2))) AS rmse_temp_c,
                       AVG(fs.signed_bias_c) AS bias_temp_c,
                       AVG(ABS(fs.predicted_dewpoint_c - fs.actual_dewpoint_c))
                           FILTER (WHERE fs.predicted_dewpoint_c IS NOT NULL AND fs.actual_dewpoint_c IS NOT NULL) AS mae_dewpoint_c,
                       AVG(fs.wind_abs_error_kmh) AS mae_wind_kmh,
                       AVG(fs.brier_error) AS brier_precip
                FROM forecast_snapshots fs
                JOIN tracked_cells c ON c.cell_id = fs.cell_id
                WHERE fs.verified = TRUE
                  AND fs.actual_temp_c IS NOT NULL
                  AND fs.target_hour >= NOW() - make_interval(days => $1)
                  AND c.regime_tag IS NOT NULL
                GROUP BY c.regime_tag, fs.model_name, horizon
                ORDER BY c.regime_tag ASC, horizon ASC, mae_temp_c ASC NULLS LAST;
                """,
                days_clamped,
            )

            radar_rows = await conn.fetch(
                """
                SELECT lead_minutes,
                       threshold_dbz,
                       COUNT(*) AS samples,
                       SUM(hits) AS total_hits,
                       SUM(misses) AS total_misses,
                       SUM(false_alarms) AS total_false_alarms,
                       SUM(correct_negatives) AS total_correct_negatives,
                       AVG(csi) AS mean_csi,
                       AVG(pod) AS mean_pod,
                       AVG(far) AS mean_far,
                       AVG(bias_score) AS mean_bias_score,
                       AVG(mae_dbz) AS mean_mae_dbz,
                       ARRAY_AGG(DISTINCT flow_engine) AS flow_engines
                FROM radar_nowcast_verification
                WHERE valid_at >= NOW() - make_interval(days => $1)
                GROUP BY lead_minutes, threshold_dbz
                ORDER BY lead_minutes ASC, threshold_dbz ASC;
                """,
                days_clamped,
            )

        models_by_name: Dict[str, Dict[str, Any]] = {}
        by_horizon: Dict[str, List[Dict[str, Any]]] = {"short": [], "med": [], "ext": []}
        for r in lb_rows:
            m_name = str(r["model_name"])
            horizon = r["horizon"]
            metrics = _format_metric_row(r)
            entry = models_by_name.setdefault(
                m_name,
                {"modelName": m_name, "horizons": {}},
            )
            if horizon is None:
                entry.update(metrics)
            else:
                entry["horizons"][horizon] = metrics
                if horizon in by_horizon:
                    by_horizon[horizon].append({"modelName": m_name, **metrics})

        leaderboard = list(models_by_name.values())
        leaderboard.sort(
            key=lambda m: (
                m.get("maeTempC") if m.get("maeTempC") is not None else 999.0,
                m["modelName"],
            )
        )
        for h_key in by_horizon:
            by_horizon[h_key].sort(
                key=lambda m: (
                    m.get("maeTempC") if m.get("maeTempC") is not None else 999.0,
                    m["modelName"],
                )
            )

        regimes = [
            {
                "regimeTag": str(r["regime_tag"]),
                "modelName": str(r["model_name"]),
                "horizon": str(r["horizon"]),
                "samples": int(r["samples"] or 0),
                "maeTempC": _round_opt(r["mae_temp_c"], 3),
                "rmseTempC": _round_opt(r["rmse_temp_c"], 3),
                "biasTempC": _round_opt(r["bias_temp_c"], 3),
                "maeDewpointC": _round_opt(r["mae_dewpoint_c"], 3),
                "maeWindKmh": _round_opt(r["mae_wind_kmh"], 2),
                "brierPrecip": _round_opt(r["brier_precip"], 4),
            }
            for r in regime_rows
        ]

        radar_nowcast: List[Dict[str, Any]] = []
        for r in radar_rows:
            hits = int(r["total_hits"] or 0)
            misses = int(r["total_misses"] or 0)
            false_alarms = int(r["total_false_alarms"] or 0)
            correct_negatives = int(r["total_correct_negatives"] or 0)
            denom_csi = hits + misses + false_alarms
            denom_pod = hits + misses
            denom_far = hits + false_alarms
            pooled_csi = (hits / denom_csi) if denom_csi > 0 else float(r["mean_csi"] or 0.0)
            pooled_pod = (hits / denom_pod) if denom_pod > 0 else float(r["mean_pod"] or 0.0)
            pooled_far = (false_alarms / denom_far) if denom_far > 0 else float(r["mean_far"] or 0.0)
            pooled_bias = ((hits + false_alarms) / denom_pod) if denom_pod > 0 else float(r["mean_bias_score"] or 0.0)
            radar_nowcast.append(
                {
                    "leadMinutes": int(r["lead_minutes"]),
                    "thresholdDbz": float(r["threshold_dbz"]),
                    "samples": int(r["samples"] or 0),
                    "hits": hits,
                    "misses": misses,
                    "falseAlarms": false_alarms,
                    "correctNegatives": correct_negatives,
                    "csi": round(pooled_csi, 4),
                    "pod": round(pooled_pod, 4),
                    "far": round(pooled_far, 4),
                    "biasScore": round(pooled_bias, 4),
                    "maeDbz": round(float(r["mean_mae_dbz"] or 0.0), 3),
                    "flowEngines": sorted(str(fe) for fe in (r["flow_engines"] or []) if fe),
                }
            )

        return {
            "connected": True,
            "windowDays": days_clamped,
            "generatedAt": datetime.now(timezone.utc).isoformat(),
            "leaderboard": leaderboard,
            "byHorizon": by_horizon,
            "regimes": regimes,
            "radarNowcast": radar_nowcast,
            "featureFlags": feature_flags,
        }


db_manager = DatabaseManager()
