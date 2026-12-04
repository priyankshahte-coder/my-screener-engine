import os
import re
import json
import math
import boto3
import requests
import numpy as np
import pandas as pd
import yfinance as yf
from bs4 import BeautifulSoup
from datetime import datetime, timezone

SEC_HEADERS = {"User-Agent": "MyScreenerApp research@myscreener.local"}
SCREENER_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/124.0.0.0 Safari/537.36"
}

_CIK_MAP_CACHE = {}

def get_r2_client():
    return boto3.client(
        "s3",
        endpoint_url=f"https://{os.environ['R2_ACCOUNT_ID']}.r2.cloudflarestorage.com",
        aws_access_key_id=os.environ["R2_ACCESS_KEY_ID"],
        aws_secret_access_key=os.environ["R2_SECRET_ACCESS_KEY"],
        region_name="auto",
    )

def read_r2_json(key: str):
    try:
        s3 = get_r2_client()
        obj = s3.get_object(Bucket=os.environ["R2_BUCKET_NAME"], Key=key)
        return json.loads(obj["Body"].read().decode("utf-8"))
    except Exception:
        return None

def write_r2_json(key: str, data):
    try:
        s3 = get_r2_client()
        s3.put_object(
            Bucket=os.environ["R2_BUCKET_NAME"],
            Key=key,
            Body=json.dumps(data).encode("utf-8"),
            ContentType="application/json",
        )
    except Exception as e:
        print(f"R2 write warning for {key}: {e}")

def _clean_num(txt):
    if txt is None:
        return None
    if isinstance(txt, (int, float)):
        return None if math.isnan(txt) else float(txt)
    s = str(txt).replace(",", "").replace("%", "").replace("₹", "").replace("$", "").replace("Cr.", "").replace("M", "").strip()
    try:
        return float(s)
    except ValueError:
        return None

# ---------------------------------------------------------
# 1. PRICE, RSI(14), 52W HIGH/LOW & PRICE CAGR FROM PARQUET
# ---------------------------------------------------------
def compute_price_metrics(df_sym: pd.DataFrame) -> dict:
    if df_sym is None or df_sym.empty:
        return {}
    df = df_sym.sort_values("date").copy()
    close = df["close"].astype(float)
    last_close = float(close.iloc[-1])
    prev_close = float(close.iloc[-2]) if len(close) > 1 else last_close
    chg_pct = ((last_close - prev_close) / prev_close * 100.0) if prev_close else 0.0

    recent = df.tail(252)
    high_52w = float(recent["high"].max()) if "high" in recent else float(recent["close"].max())
    low_52w = float(recent["low"].min()) if "low" in recent else float(recent["close"].min())
    down_52w = ((high_52w - last_close) / high_52w * 100.0) if high_52w else 0.0

    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1/14, min_periods=14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1/14, min_periods=14, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    rsi = float((100 - (100 / (1 + rs))).iloc[-1]) if len(close) >= 15 else None

    def price_cagr(years: int):
        target_days = years * 252
        if len(close) < target_days:
            return None
        old_p = float(close.iloc[-target_days])
        if old_p <= 0:
            return None
        return round(((last_close / old_p) ** (1 / years) - 1) * 100.0, 1)

    return {
        "price": round(last_close, 2),
        "change_pct": round(chg_pct, 2),
        "as_of": str(df["date"].iloc[-1])[:10],
        "high_52w": round(high_52w, 2),
        "low_52w": round(low_52w, 2),
        "down_from_52w_high": round(down_52w, 1),
        "rsi_14": round(rsi, 1) if rsi and not math.isnan(rsi) else None,
        "price_cagr": {
            "10Y": price_cagr(10),
            "5Y": price_cagr(5),
            "3Y": price_cagr(3),
            "1Y": price_cagr(1),
        },
    }

def calc_cagr(series: list, years: int):
    vals = [v for v in series if v is not None]
    if len(vals) <= years:
        return None
    end_val = vals[-1]
    start_val = vals[-(years + 1)]
    if start_val is None or end_val is None or start_val <= 0 or end_val <= 0:
        return None
    return round(((end_val / start_val) ** (1 / years) - 1) * 100.0, 1)

# ---------------------------------------------------------
# 2. INDIA PARSER (SCREENER.IN)
# ---------------------------------------------------------
def _parse_screener_table(section):
    if not section:
        return {"columns": [], "rows": []}
    table = section.find("table")
    if not table:
        return {"columns": [], "rows": []}
    headers = [th.get_text(strip=True) for th in table.select("thead th")][1:]
    rows = []
    for tr in table.select("tbody tr"):
        tds = tr.find_all("td")
        if not tds:
            continue
        label = tds[0].get_text(" ", strip=True).replace("+", "").strip()
        vals = [_clean_num(td.get_text(strip=True)) for td in tds[1:]]
        rows.append({"label": label, "values": vals})
    return {"columns": headers, "rows": rows}

def fetch_india_company(symbol: str, price_metrics: dict) -> dict:
    sym = symbol.upper().replace(".NS", "").replace(".BO", "")
    html = None
    used_url = None
    for suffix in ["/consolidated/", "/"]:
        url = f"https://www.screener.in/company/{sym}{suffix}"
        r = requests.get(url, headers=SCREENER_HEADERS, timeout=20)
        if r.status_code == 200 and "top-ratios" in r.text:
            html = r.text
            used_url = url
            break
    if not html:
        raise ValueError(f"Could not find {sym} on Screener.in")

    soup = BeautifulSoup(html, "lxml")
    name = soup.select_one("h1").get_text(strip=True) if soup.select_one("h1") else sym
    about_el = soup.select_one(".company-profile .about p")
    about = about_el.get_text(" ", strip=True) if about_el else ""

    ratios = {}
    for li in soup.select("#top-ratios li"):
        k = li.select_one(".name").get_text(strip=True) if li.select_one(".name") else ""
        v_raw = li.select_one(".value").get_text(" ", strip=True) if li.select_one(".value") else ""
        if k:
            ratios[k] = v_raw

    quarters = _parse_screener_table(soup.select_one("#quarters"))
    pnl = _parse_screener_table(soup.select_one("#profit-loss"))
    bs = _parse_screener_table(soup.select_one("#balance-sheet"))
    cf = _parse_screener_table(soup.select_one("#cash-flow"))
    ratio_tbl = _parse_screener_table(soup.select_one("#ratios"))
    shareholding = _parse_screener_table(soup.select_one("#shareholding"))

    growth_cards = {}
    for tbl in soup.select("#profit-loss .ranges-table"):
        title = tbl.select_one("th").get_text(strip=True) if tbl.select_one("th") else ""
        card = {}
        for tr in tbl.select("tr")[1:]:
            tds = tr.find_all("td")
            if len(tds) == 2:
                card[tds[0].get_text(strip=True).replace(":", "")] = tds[1].get_text(strip=True)
        if title:
            growth_cards[title] = card

    opm_row = next((r["values"] for r in pnl["rows"] if "OPM" in r["label"]), [])
    numeric_metrics = {
        "market_cap": _clean_num(ratios.get("Market Cap")),
        "pe": _clean_num(ratios.get("Stock P/E")),
        "roce": _clean_num(ratios.
