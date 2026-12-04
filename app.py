import io
import os
import time
import threading
from typing import List, Optional, Literal

import boto3
import numpy as np
import pandas as pd
from botocore.config import Config
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from fundamentals import get_company_fundamentals, run_fundamental_screen

app = FastAPI(title="My Screener 15-Year Backtest & Fundamentals Engine", version="3.1.0")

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
        df_meta = pd.read_parquet(io.
