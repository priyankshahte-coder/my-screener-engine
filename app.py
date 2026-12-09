import io
import os
import json
import time
import threading
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Literal

import boto3
import numpy as np
import pandas as pd
from botocore.config import Config
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from fundamentals import get_company_fundamentals, run_fundamental_screen

app = FastAPI(title="My Screener 15-Year Backtest & Fundamentals Engine", version="3.2.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

R2_ACCOUNT_ID = os.environ.get("R2_ACCOUNT_ID", "").strip()
R2_ACCESS_KEY_ID = os.environ.get("R2_ACCESS_KEY_ID", "").strip()
R2_SECRET_ACCESS_KEY = os.environ.get("R2_SECRET_ACCESS_KEY", "").strip()
R2_BUCKET_NAME = os.environ.get("R2_BUCKET_NAME", "my-screener-data").strip()
LOCAL_DATA_DIR = os.environ.get("LOCAL_DATA_DIR", "").strip()

MARKET_FILES = {
    "america": ("us_15y.parquet", "us_meta.parquet"),
    "india": ("india_15y.parquet", "india_meta.parquet"),
}

_CACHE = {}
_CACHE_LOCK = threading.Lock()
ETAG_CHECK_INTERVAL = 600  # Check R2 ETag every 10 minutes


def _month_end_rule() -> str:
    parts = pd.__version__.split(".")
    major, minor = int(parts[0]), int(parts[1])
    return "ME" if (major > 2 or (major == 2 and minor >= 2)) else "M"


def get_r2_client():
    if not (R2_ACCOUNT_ID and R2_ACCESS_KEY_ID and R2_SECRET_ACCESS_KEY):
        raise RuntimeError(
            "Missing R2 credentials. Set R2_ACCOUNT_ID, R2_ACCESS_KEY_ID, R2_SECRET_ACCESS_KEY, and R2_BUCKET_NAME."
        )
    return boto3.client(
        "s3",
        endpoint_url=f"https://{R2_ACCOUNT_ID}.r2.cloudflarestorage.com",
        aws_access_key_id=R2_ACCESS_KEY_ID,
        aws_secret_access_key=R2_SECRET_ACCESS_KEY,
        region_name="auto",
        config=Config(signature_version="s3v4"),
    )


def _pivot_ohlcv(df: pd.DataFrame):
    df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None)
    dates = pd.DatetimeIndex(sorted(df["date"].unique()))
    tickers = sorted(df["symbol"].unique().tolist())

    date_idx = dates.get_indexer(df["date"])
    ticker_to_col = {t: i for i, t in enumerate(tickers)}
    col_idx = df["symbol"].map(ticker_to_col).to_numpy(dtype=np.int32)

    n_dates = len(dates)
    n_tickers = len(tickers)

    mats = {}
    for field in ("open", "high", "low", "close", "volume"):
        arr = np.full((n_dates, n_tickers), np.nan, dtype=np.float32)
        if field in df.columns:
            arr[date_idx, col_idx] = df[field].to_numpy(dtype=np.float32)
        mats[field] = arr

    return dates, tickers, mats


def load_market_data(market: str, force: bool = False):
    if market not in MARKET_FILES:
        raise HTTPException(status_code=400, detail=f"Unsupported market: {market}")

    ohlcv_key, meta_key = MARKET_FILES[market]
    now = time.time()

    with _CACHE_LOCK:
        cached = _CACHE.get(market)
        if cached and not force and (now - cached["checked_at"] < ETAG_CHECK_INTERVAL):
            return cached

    if LOCAL_DATA_DIR:
        ohlcv_path = os.path.join(LOCAL_DATA_DIR, ohlcv_key)
        meta_path = os.path.join(LOCAL_DATA_DIR, meta_key)
        if not os.path.exists(ohlcv_path) or not os.path.exists(meta_path):
            raise HTTPException(status_code=404, detail=f"Local data files not found in {LOCAL_DATA_DIR}")
        mtime = str(os.path.getmtime(ohlcv_path))
        if cached and cached["etag"] == mtime and not force:
            cached["checked_at"] = now
            return cached
        df_ohlcv = pd.read_parquet(ohlcv_path)
        df_meta = pd.read_parquet(meta_path)
        etag = mtime
    else:
        s3 = get_r2_client()
        try:
            head = s3.head_object(Bucket=R2_BUCKET_NAME, Key=ohlcv_key)
            etag = head.get("ETag", "")
        except Exception as exc:
            raise HTTPException(
                status_code=404,
                detail=f"Could not find {ohlcv_key} in R2 bucket '{R2_BUCKET_NAME}': {exc}",
            )

        if cached and cached["etag"] == etag and not force:
            cached["checked_at"] = now
            return cached

        obj_ohlcv = s3.get_object(Bucket=R2_BUCKET_NAME, Key=ohlcv_key)
        df_ohlcv = pd.read_parquet(io.BytesIO(obj_ohlcv["Body"].read()))

        obj_meta = s3.get_object(Bucket=R2_BUCKET_NAME, Key=meta_key)
        df_meta = pd.read_parquet(io.BytesIO(obj_meta["Body"].read()))

    dates, tickers, mats = _pivot_ohlcv(df_ohlcv)
    meta_lookup = {row["symbol"]: row.to_dict() for _, row in df_meta.iterrows()}

    entry = {
        "etag": etag,
        "checked_at": now,
        "as_of": dates[-1].strftime("%d-%m-%Y") if len(dates) else "",
        "dates": dates,
        "tickers": tickers,
        "mats": mats,
        "meta_lookup": meta_lookup,
        "universe_count": len(tickers),
    }

    with _CACHE_LOCK:
        _CACHE[market] = entry
    return entry


def _get_symbol_df(market: str, symbol: str) -> pd.DataFrame:
    """Extracts a single stock's OHLCV DataFrame from the cached R2 Parquet matrices."""
    mkt_key = "india" if market.lower() in ("india", "in", "nse", "bse") else "america"
    try:
        data = load_market_data(mkt_key)
    except Exception:
        return pd.DataFrame()

    target = symbol.upper().replace(".NS", "").replace(".BO", "")
    col_idx = None
    for i, t in enumerate(data["tickers"]):
        clean_t = t.upper().replace(".NS", "").replace(".BO", "")
        if clean_t == target:
            col_idx = i
            break

    if col_idx is None:
        return pd.DataFrame()

    df = pd.DataFrame({
        "date": data["dates"],
        "open": data["mats"]["open"][:, col_idx],
        "high": data["mats"]["high"][:, col_idx],
        "low": data["mats"]["low"][:, col_idx],
        "close": data["mats"]["close"][:, col_idx],
        "volume": data["mats"]["volume"][:, col_idx],
    })
    return df.dropna(subset=["close"]).reset_index(drop=True)


# ---------------------------------------------------------
# Vectorized Technical Indicators (NumPy)
# ---------------------------------------------------------

def _sma(mat: np.ndarray, period: int) -> np.ndarray:
    return pd.DataFrame(mat).rolling(window=period, min_periods=period).mean().to_numpy(dtype=np.float64)


def _ema(mat: np.ndarray, period: int) -> np.ndarray:
    n_bars, n_cols = mat.shape
    out = np.full((n_bars, n_cols), np.nan, dtype=np.float64)
    if n_bars < period:
        return out
    alpha = 2.0 / (period + 1.0)
    valid = ~np.isnan(mat)
    vals = np.where(valid, mat, 0.0)

    streak = np.zeros(n_cols, dtype=np.int32)
    acc = np.zeros(n_cols, dtype=np.float64)
    ema_val = np.full(n_cols, np.nan, dtype=np.float64)

    for i in range(n_bars):
        v = valid[i]
        not_init = np.isnan(ema_val)
        reset = (~v) & not_init
        streak[reset] = 0
        acc[reset] = 0.0

        inc = v & not_init
        streak[inc] += 1
        acc[inc] += vals[i, inc]

        init_now = (streak == period) & not_init
        if np.any(init_now):
            ema_val[init_now] = acc[init_now] / period

        upd = v & (~not_init) & (~init_now)
        if np.any(upd):
            ema_val[upd] = alpha * vals[i, upd] + (1.0 - alpha) * ema_val[upd]

        ready = ~np.isnan(ema_val)
        out[i, ready] = ema_val[ready]
    return out


def _wilder_rma(mat: np.ndarray, period: int) -> np.ndarray:
    n_bars, n_cols = mat.shape
    out = np.full((n_bars, n_cols), np.nan, dtype=np.float64)
    if n_bars < period:
        return out
    valid = ~np.isnan(mat)
    vals = np.where(valid, mat, 0.0)

    streak = np.zeros(n_cols, dtype=np.int32)
    acc = np.zeros(n_cols, dtype=np.float64)
    rma = np.full(n_cols, np.nan, dtype=np.float64)

    for i in range(n_bars):
        v = valid[i]
        not_init = np.isnan(rma)
        reset = (~v) & not_init
        streak[reset] = 0
        acc[reset] = 0.0

        inc = v & not_init
        streak[inc] += 1
        acc[inc] += vals[i, inc]

        init_now = (streak == period) & not_init
        if np.any(init_now):
            rma[init_now] = acc[init_now] / period

        upd = v & (~not_init) & (~init_now)
        if np.any(upd):
            rma[upd] = (rma[upd] * (period - 1.0) + vals[i, upd]) / period

        ready = ~np.isnan(rma)
        out[i, ready] = rma[ready]
    return out


def _rsi(close: np.ndarray, period: int = 14) -> np.ndarray:
    n_bars, n_cols = close.shape
    rsi = np.full((n_bars, n_cols), np.nan, dtype=np.float64)
    if n_bars <= period:
        return rsi

    deltas = np.diff(close.astype(np.float64), axis=0)
    valid = ~np.isnan(deltas)
    gains = np.where(valid & (deltas > 0), deltas, 0.0)
    losses = np.where(valid & (deltas < 0), -deltas, 0.0)

    avg_gain = _wilder_rma(np.where(valid, gains, np.nan), period)
    avg_loss = _wilder_rma(np.where(valid, losses, np.nan), period)

    with np.errstate(divide="ignore", invalid="ignore"):
        rs = np.where(avg_loss == 0, np.inf, avg_gain / avg_loss)
        val = np.where(avg_loss == 0, 100.0, 100.0 - (100.0 / (1.0 + rs)))
    rsi[1:] = val
    return rsi


def _true_range(high: np.ndarray, low: np.ndarray, close: np.ndarray) -> np.ndarray:
    prev_close = np.vstack([np.full((1, close.shape[1]), np.nan), close[:-1]])
    tr1 = high - low
    tr2 = np.abs(high - prev_close)
    tr3 = np.abs(low - prev_close)
    return np.fmax(tr1, np.fmax(tr2, tr3))


def _atr(high: np.ndarray, low: np.ndarray, close: np.ndarray, period: int = 14) -> np.ndarray:
    tr = _true_range(high.astype(np.float64), low.astype(np.float64), close.astype(np.float64))
    return _wilder_rma(tr, period)


def _adx_di(high: np.ndarray, low: np.ndarray, close: np.ndarray, period: int = 14):
    h = high.astype(np.float64)
    l = low.astype(np.float64)
    c = close.astype(np.float64)

    up_move = np.vstack([np.full((1, h.shape[1]), np.nan), np.diff(h, axis=0)])
    down_move = np.vstack([np.full((1, l.shape[1]), np.nan), -np.diff(l, axis=0)])

    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)
    invalid = np.isnan(up_move) | np.isnan(down_move)
    plus_dm = np.where(invalid, np.nan, plus_dm)
    minus_dm = np.where(invalid, np.nan, minus_dm)

    atr = _atr(h, l, c, period)
    sm_plus = _wilder_rma(plus_dm, period)
    sm_minus = _wilder_rma(minus_dm, period)

    with np.errstate(divide="ignore", invalid="ignore"):
        di_plus = 100.0 * sm_plus / atr
        di_minus = 100.0 * sm_minus / atr
        dx = 100.0 * np.abs(di_plus - di_minus) / (di_plus + di_minus)
    adx = _wilder_rma(dx, period)
    return adx, di_plus, di_minus


def _macd(close: np.ndarray):
    c = close.astype(np.float64)
    ema12 = _ema(c, 12)
    ema26 = _ema(c, 26)
    macd_line = ema12 - ema26
    signal_line = _ema(macd_line, 9)
    return macd_line, signal_line


def _bollinger(close: np.ndarray, period: int = 20, mult: float = 2.0):
    df = pd.DataFrame(close.astype(np.float64))
    basis = df.rolling(period, min_periods=period).mean().to_numpy(dtype=np.float64)
    std = df.rolling(period, min_periods=period).std(ddof=0).to_numpy(dtype=np.float64)
    return basis + mult * std, basis, basis - mult * std


def _stochastic(high: np.ndarray, low: np.ndarray, close: np.ndarray, k_period: int = 14, smooth_k: int = 3, d_period: int = 3):
    hh = pd.DataFrame(high.astype(np.float64)).rolling(k_period, min_periods=k_period).max().to_numpy(dtype=np.float64)
    ll = pd.DataFrame(low.astype(np.float64)).rolling(k_period, min_periods=k_period).min().to_numpy(dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        raw_k = 100.0 * (close.astype(np.float64) - ll) / (hh - ll)
    k = _sma(raw_k, smooth_k)
    d = _sma(k, d_period)
    return k, d


def _cci(high: np.ndarray, low: np.ndarray, close: np.ndarray, period: int = 20) -> np.ndarray:
    tp = (high.astype(np.float64) + low.astype(np.float64) + close.astype(np.float64)) / 3.0
    df = pd.DataFrame(tp)
    sma_tp = df.rolling(period, min_periods=period).mean().to_numpy(dtype=np.float64)
    n_bars, n_cols = tp.shape
    mad = np.full((n_bars, n_cols), np.nan, dtype=np.float64)
    if n_bars >= period:
        for i in range(period - 1, n_bars):
            win = tp[i - period + 1 : i + 1]
            mad[i] = np.mean(np.abs(win - sma_tp[i]), axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        return (tp - sma_tp) / (0.015 * mad)


def _vwma(close: np.ndarray, volume: np.ndarray, period: int = 20) -> np.ndarray:
    pv = pd.DataFrame(close.astype(np.float64) * volume.astype(np.float64)).rolling(period, min_periods=period).sum().to_numpy(dtype=np.float64)
    v = pd.DataFrame(volume.astype(np.float64)).rolling(period, min_periods=period).sum().to_numpy(dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        return pv / v


def _supertrend(high: np.ndarray, low: np.ndarray, close: np.ndarray, period: int = 10, mult: float = 3.0) -> np.ndarray:
    h = high.astype(np.float64)
    l = low.astype(np.float64)
    c = close.astype(np.float64)
    atr = _atr(h, l, c, period)
    hl2 = (h + l) / 2.0
    basic_ub = hl2 + mult * atr
    basic_lb = hl2 - mult * atr

    n_bars, n_cols = c.shape
    final_ub = np.copy(basic_ub)
    final_lb = np.copy(basic_lb)
    st = np.full((n_bars, n_cols), np.nan, dtype=np.float64)
    direction = np.ones(n_cols, dtype=np.int8)

    for i in range(1, n_bars):
        prev_ub = final_ub[i - 1]
        prev_lb = final_lb[i - 1]
        prev_c = c[i - 1]
        cur_bub = basic_ub[i]
        cur_blb = basic_lb[i]

        valid = (~np.isnan(cur_bub)) & (~np.isnan(cur_blb))
        has_prev = (~np.isnan(prev_ub)) & (~np.isnan(prev_lb)) & (~np.isnan(prev_c))

        fub = np.where(has_prev, np.where((cur_bub < prev_ub) | (prev_c > prev_ub), cur_bub, prev_ub), cur_bub)
        flb = np.where(has_prev, np.where((cur_blb > prev_lb) | (prev_c < prev_lb), cur_blb, prev_lb), cur_blb)

        final_ub[i] = fub
        final_lb[i] = flb

        cur_c = c[i]
        new_dir = np.where(
            direction == 1,
            np.where(cur_c < flb, -1, 1),
            np.where(cur_c > fub, 1, -1),
        )
        direction = np.where(valid & (~np.isnan(cur_c)), new_dir, direction)
        st[i] = np.where(valid, np.where(direction == 1, flb, fub), np.nan)

    return st


def _resample_ohlcv(dates: pd.DatetimeIndex, mats: dict, timeframe: str):
    if timeframe == "daily":
        return dates, mats

    rule = "W-FRI" if timeframe == "weekly" else _month_end_rule()
    res = {}
    out_dates = None
    for field, agg in [("open", "first"), ("high", "max"), ("low", "min"), ("close", "last"), ("volume", "sum")]:
        df = pd.DataFrame(mats[field], index=dates)
        rdf = getattr(df.resample(rule), agg)()
        if field == "close":
            keep = rdf.notna().any(axis=1)
            out_dates = rdf.index[keep]
        res[field] = rdf
    for field in res:
        res[field] = res[field].loc[out_dates].to_numpy(dtype=np.float32)
    return out_dates, res


def _compute_indicator(mats: dict, indicator: str, cache: dict, timeframe: str) -> np.ndarray:
    key = (timeframe, indicator)
    if key in cache:
        return cache[key]

    o, h, l, c, v = mats["open"], mats["high"], mats["low"], mats["close"], mats["volume"]
    ind = indicator.lower()

    if ind == "close":
        res = c.astype(np.float64)
    elif ind == "open":
        res = o.astype(np.float64)
    elif ind == "high":
        res = h.astype(np.float64)
    elif ind == "low":
        res = l.astype(np.float64)
    elif ind == "volume":
        res = v.astype(np.float64)
    elif ind == "change_pct":
        prev_c = np.vstack([np.full((1, c.shape[1]), np.nan), c[:-1].astype(np.float64)])
        with np.errstate(divide="ignore", invalid="ignore"):
            res = 100.0 * (c.astype(np.float64) - prev_c) / prev_c
    elif ind == "rsi_14":
        res = _rsi(c, 14)
    elif ind == "rsi_7":
        res = _rsi(c, 7)
    elif ind.startswith("sma_"):
        res = _sma(c.astype(np.float64), int(ind.split("_")[1]))
    elif ind.startswith("ema_"):
        res = _ema(c.astype(np.float64), int(ind.split("_")[1]))
    elif ind in ("macd", "macd_signal"):
        m, s = _macd(c)
        cache[(timeframe, "macd")] = m
        cache[(timeframe, "macd_signal")] = s
        return cache[key]
    elif ind in ("bb_upper", "bb_basis", "bb_lower"):
        u, b, lo = _bollinger(c, 20, 2.0)
        cache[(timeframe, "bb_upper")] = u
        cache[(timeframe, "bb_basis")] = b
        cache[(timeframe, "bb_lower")] = lo
        return cache[key]
    elif ind in ("stoch_k", "stoch_d"):
        k, d = _stochastic(h, l, c, 14, 3, 3)
        cache[(timeframe, "stoch_k")] = k
        cache[(timeframe, "stoch_d")] = d
        return cache[key]
    elif ind == "cci_20":
        res = _cci(h, l, c, 20)
    elif ind == "atr_14":
        res = _atr(h, l, c, 14)
    elif ind in ("adx_14", "di_plus_14", "di_minus_14"):
        adx, dp, dm = _adx_di(h, l, c, 14)
        cache[(timeframe, "adx_14")] = adx
        cache[(timeframe, "di_plus_14")] = dp
        cache[(timeframe, "di_minus_14")] = dm
        return cache[key]
    elif ind == "vwma_20":
        res = _vwma(c, v, 20)
    elif ind == "vwap":
        tp = (h.astype(np.float64) + l.astype(np.float64) + c.astype(np.float64)) / 3.0
        res = _vwma(tp, v, 20)
    elif ind == "supertrend_10_3":
        res = _supertrend(h, l, c, 10, 3.0)
    elif ind == "high_52w":
        win = 252 if timeframe == "daily" else (52 if timeframe == "weekly" else 12)
        res = pd.DataFrame(h.astype(np.float64)).rolling(win, min_periods=max(2, win // 2)).max().to_numpy(dtype=np.float64)
    elif ind == "low_52w":
        win = 252 if timeframe == "daily" else (52 if timeframe == "weekly" else 12)
        res = pd.DataFrame(l.astype(np.float64)).rolling(win, min_periods=max(2, win // 2)).min().to_numpy(dtype=np.float64)
    else:
        raise HTTPException(status_code=400, detail=f"Unsupported indicator: {indicator}")

    cache[key] = res
    return res


def _align_to_target(src_dates: pd.DatetimeIndex, src_mat: np.ndarray, tgt_dates: pd.DatetimeIndex) -> np.ndarray:
    if len(src_dates) == len(tgt_dates) and (src_dates == tgt_dates).all():
        return src_mat
    df = pd.DataFrame(src_mat, index=src_dates)
    aligned = df.reindex(tgt_dates, method="ffill")
    return aligned.to_numpy(dtype=np.float64)


class Rule(BaseModel):
    timeframe: Literal["daily", "weekly", "monthly"] = "daily"
    left: str = "rsi_14"
    operator: Literal["gt", "lt", "gte", "lte", "crosses_above", "crosses_below"] = "crosses_above"
    right_type: Literal["number", "indicator"] = "number"
    right_value: Optional[float] = 35.0
    right_indicator: Optional[str] = None
    right_timeframe: Optional[Literal["daily", "weekly", "monthly"]] = None


class BacktestRequest(BaseModel):
    market: Literal["america", "india"] = "america"
    exchange: str = "ALL"
    marketcap: str = "ALL"
    sector: str = "ALL"
    logic: Literal["AND", "OR"] = "AND"
    range_key: Literal["3m", "6m", "9m", "1y", "5y", "10y", "15y"] = "1y"
    rules: List[Rule] = Field(min_length=1)
    latest_only: bool = False


class FundamentalScreenRequest(BaseModel):
    market: str = "india"
    query: str


class TradeBookSaveRequest(BaseModel):
    rows: List[Dict[str, Any]] = Field(default_factory=list)


RANGE_MONTHS = {"3m": 3, "6m": 6, "9m": 9, "1y": 12, "5y": 60, "10y": 120, "15y": 180}


@app.get("/")
def health():
    return {
        "status": "ok",
        "service": "My Screener 15-Year Backtest & Fundamentals Engine",
        "cached_markets": {k: {"as_of": v["as_of"], "stocks": v["universe_count"]} for k, v in _CACHE.items()},
    }


@app.post("/refresh/{market}")
def refresh_market(market: Literal["america", "india"]):
    data = load_market_data(market, force=True)
    return {"status": "refreshed", "market": market, "as_of": data["as_of"], "universe_count": data["universe_count"]}


# ---------------------------------------------------------
# Server-Side TradeBook Storage (Cloudflare R2 + Backup)
# ---------------------------------------------------------

@app.get("/api/tradebook/{market}")
def get_tradebook(market: str):
    mkt = "india" if market.lower() in ("india", "in") else "us"
    key = f"tradebook/{mkt}.json"
    if LOCAL_DATA_DIR:
        path = os.path.join(LOCAL_DATA_DIR, f"tradebook_{mkt}.json")
        if not os.path.exists(path):
            return {"market": mkt, "rows": [], "updated_at": None}
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    try:
        s3 = get_r2_client()
        obj = s3.get_object(Bucket=R2_BUCKET_NAME, Key=key)
        return json.loads(obj["Body"].read().decode("utf-8"))
    except Exception:
        return {"market": mkt, "rows": [], "updated_at": None}


@app.post("/api/tradebook/{market}")
def save_tradebook(market: str, req: TradeBookSaveRequest):
    mkt = "india" if market.lower() in ("india", "in") else "us"
    now_iso = datetime.now(timezone.utc).isoformat()
    payload = {"market": mkt, "rows": req.rows, "updated_at": now_iso}

    if LOCAL_DATA_DIR:
        os.makedirs(LOCAL_DATA_DIR, exist_ok=True)
        path = os.path.join(LOCAL_DATA_DIR, f"tradebook_{mkt}.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f)
        return {"status": "saved", "market": mkt, "count": len(req.rows), "updated_at": now_iso}

    key = f"tradebook/{mkt}.json"
    backup_key = f"tradebook/{mkt}_backup.json"
    try:
        s3 = get_r2_client()
        # Keep a rolling backup of the previous version before overwriting
        if len(req.rows) > 0:
            try:
                old_obj = s3.get_object(Bucket=R2_BUCKET_NAME, Key=key)
                s3.put_object(
                    Bucket=R2_BUCKET_NAME,
                    Key=backup_key,
                    Body=old_obj["Body"].read(),
                    ContentType="application/json",
                )
            except Exception:
                pass

        s3.put_object(
            Bucket=R2_BUCKET_NAME,
            Key=key,
            Body=json.dumps(payload).encode("utf-8"),
            ContentType="application/json",
        )
        return {"status": "saved", "market": mkt, "count": len(req.rows), "updated_at": now_iso}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to save tradebook to R2: {exc}")


@app.get("/api/company/{market}/{symbol}")
def company_fundamentals(market: str, symbol: str, refresh: bool = False):
    try:
        df_sym = _get_symbol_df(market, symbol)
        return get_company_fundamentals(market, symbol, df_sym, refresh=refresh)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to load fundamentals for {symbol}: {exc}")


@app.post("/api/fundamental-screen")
def fundamental_screen(req: FundamentalScreenRequest):
    try:
        return run_fundamental_screen(req.market, req.query)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Fundamental screen error: {exc}")


@app.post("/backtest")
def run_backtest(req: BacktestRequest):
    t0 = time.time()
    data = load_market_data(req.market)

    all_tickers = data["tickers"]
    meta_lookup = data["meta_lookup"]

    keep_cols = []
    filtered_tickers = []
    for idx, sym in enumerate(all_tickers):
        m = meta_lookup.get(sym)
        if not m:
            continue
        if req.exchange != "ALL" and m.get("exchange") != req.exchange:
            continue
        if req.marketcap != "ALL" and m.get("marketcapname") != req.marketcap:
            continue
        if req.sector != "ALL" and m.get("sector") != req.sector:
            continue
        keep_cols.append(idx)
        filtered_tickers.append(sym)

    if not keep_cols:
        return {
            "market": req.market,
            "as_of": data["as_of"],
            "eval_timeframe": "daily",
            "universe_scanned": 0,
            "total_signals": 0,
            "unique_stocks": 0,
            "elapsed_ms": int((time.time() - t0) * 1000),
            "series": [],
            "events": [],
        }

    col_arr = np.array(keep_cols, dtype=np.int32)
    daily_mats = {k: v[:, col_arr] for k, v in data["mats"].items()}
    daily_dates = data["dates"]

    tfs_used = set()
    for r in req.rules:
        tfs_used.add(r.timeframe)
        if r.right_type == "indicator" and r.right_timeframe:
            tfs_used.add(r.right_timeframe)

    eval_tf = "daily" if "daily" in tfs_used else ("weekly" if "weekly" in tfs_used else "monthly")

    tf_mats = {}
    tf_dates = {}
    for tf in tfs_used | {eval_tf}:
        d_tf, m_tf = _resample_ohlcv(daily_dates, daily_mats, tf)
        tf_dates[tf] = d_tf
        tf_mats[tf] = m_tf

    target_dates = tf_dates[eval_tf]
    target_close = tf_mats[eval_tf]["close"].astype(np.float64)
    n_bars, n_cols = target_close.shape

    ind_cache = {}
    rule_masks = []
    primary_left_mat = None

    for idx_r, r in enumerate(req.rules):
        left_raw = _compute_indicator(tf_mats[r.timeframe], r.left, ind_cache, r.timeframe)
        left_mat = _align_to_target(tf_dates[r.timeframe], left_raw, target_dates)
        if idx_r == 0:
            primary_left_mat = left_mat

        if r.right_type == "indicator" and r.right_indicator:
            r_tf = r.right_timeframe or r.timeframe
            right_raw = _compute_indicator(tf_mats[r_tf], r.right_indicator, ind_cache, r_tf)
            right_mat = _align_to_target(tf_dates[r_tf], right_raw, target_dates)
        else:
            val = 0.0 if r.right_value is None else float(r.right_value)
            right_mat = np.full_like(left_mat, val)

        valid = (~np.isnan(left_mat)) & (~np.isnan(right_mat)) & (~np.isnan(target_close))

        if r.operator == "gt":
            mask = valid & (left_mat > right_mat)
        elif r.operator == "lt":
            mask = valid & (left_mat < right_mat)
        elif r.operator == "gte":
            mask = valid & (left_mat >= right_mat)
        elif r.operator == "lte":
            mask = valid & (left_mat <= right_mat)
        elif r.operator == "crosses_above":
            prev_l = np.vstack([np.full((1, n_cols), np.nan), left_mat[:-1]])
            prev_r = np.vstack([np.full((1, n_cols), np.nan), right_mat[:-1]])
            mask = valid & (~np.isnan(prev_l)) & (~np.isnan(prev_r)) & (prev_l <= prev_r) & (left_mat > right_mat)
        elif r.operator == "crosses_below":
            prev_l = np.vstack([np.full((1, n_cols), np.nan), left_mat[:-1]])
            prev_r = np.vstack([np.full((1, n_cols), np.nan), right_mat[:-1]])
            mask = valid & (~np.isnan(prev_l)) & (~np.isnan(prev_r)) & (prev_l >= prev_r) & (left_mat < right_mat)
        else:
            mask = np.zeros((n_bars, n_cols), dtype=bool)

        rule_masks.append(mask)

    combined = rule_masks[0].copy()
    for m in rule_masks[1:]:
        combined = (combined & m) if req.logic == "AND" else (combined | m)

    latest_dt = target_dates[-1]
    if req.latest_only:
        start_bar = max(0, n_bars - 1)
    else:
        cutoff_dt = latest_dt - pd.DateOffset(months=RANGE_MONTHS[req.range_key])
        start_bar = int(np.searchsorted(target_dates, cutoff_dt, side="left"))

    events = []
    series = []
    unique_syms = set()
    total_signals = 0
    MAX_DETAIL_EVENTS = 25000

    for b in range(start_bar, n_bars):
        idxs = np.where(combined[b])[0]
        if len(idxs) == 0:
            continue
        dt = target_dates[b]
        date_str = dt.strftime("%d-%m-%Y")
        iso_str = dt.strftime("%Y-%m-%d")

        sector_counts = {}
        for col_i in idxs:
            sym = filtered_tickers[col_i]
            m = meta_lookup[sym]
            sec = m.get("sector", "Other")
            sector_counts[sec] = sector_counts.get(sec, 0) + 1
            unique_syms.add(sym)
            total_signals += 1

            if len(events) < MAX_DETAIL_EVENTS:
                px = float(target_close[b, col_i])
                lv = float(primary_left_mat[b, col_i]) if not np.isnan(primary_left_mat[b, col_i]) else None
                events.append({
                    "date": date_str,
                    "iso": iso_str,
                    "symbol": sym,
                    "name": m.get("name", sym),
                    "exchange": m.get("exchange", ""),
                    "marketcap": round(float(m.get("marketcap", 0.0)), 2),
                    "marketcapname": m.get("marketcapname", "Smallcap"),
                    "sector": sec,
                    "close": round(px, 2),
                    "val": round(lv, 2) if lv is not None else None,
                })

        series.append({"date": date_str, "iso": iso_str, "total": int(len(idxs)), "sectors": sector_counts})

    return {
        "market": req.market,
        "as_of": data["as_of"],
        "eval_timeframe": eval_tf,
        "universe_scanned": len(filtered_tickers),
        "total_signals": total_signals,
        "unique_stocks": len(unique_syms),
        "truncated_events": total_signals > MAX_DETAIL_EVENTS,
        "elapsed_ms": int((time.time() - t0) * 1000),
        "series": series,
        "events": events,
    }
