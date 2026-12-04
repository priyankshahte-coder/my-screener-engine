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

    # Numeric metrics for Fundamental Query Screener
    opm_row = next((r["values"] for r in pnl["rows"] if "OPM" in r["label"]), [])
    numeric_metrics = {
        "market_cap": _clean_num(ratios.get("Market Cap")),
        "pe": _clean_num(ratios.get("Stock P/E")),
        "roce": _clean_num(ratios.get("ROCE")),
        "roe": _clean_num(ratios.get("ROE")),
        "book_value": _clean_num(ratios.get("Book Value")),
        "dividend_yield": _clean_num(ratios.get("Dividend Yield")),
        "debt_to_equity": _clean_num(ratios.get("Debt to equity")),
        "opm": opm_row[-1] if opm_row else None,
        "sales_growth_3y": _clean_num(growth_cards.get("Compounded Sales Growth", {}).get("3 Years")),
        "profit_growth_3y": _clean_num(growth_cards.get("Compounded Profit Growth", {}).get("3 Years")),
        "price": price_metrics.get("price") or _clean_num(ratios.get("Current Price")),
        "rsi": price_metrics.get("rsi_14"),
    }

    return {
        "market": "india",
        "symbol": sym,
        "name": name,
        "currency": "₹",
        "unit": "Cr.",
        "source_url": used_url,
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "about": about,
        "price_metrics": price_metrics,
        "top_ratios": ratios,
        "numeric_metrics": numeric_metrics,
        "quarters": quarters,
        "profit_loss": pnl,
        "balance_sheet": bs,
        "cash_flow": cf,
        "ratios_table": ratio_tbl,
        "investors": shareholding,
        "growth_cards": growth_cards,
    }

# ---------------------------------------------------------
# 3. US PARSER (SEC EDGAR XBRL + EXACT PYTHON RATIO ENGINE)
# ---------------------------------------------------------
def _get_cik(ticker: str) -> str:
    global _CIK_MAP_CACHE
    if not _CIK_MAP_CACHE:
        r = requests.get("https://www.sec.gov/files/company_tickers.json", headers=SEC_HEADERS, timeout=20)
        r.raise_for_status()
        for item in r.json().values():
            _CIK_MAP_CACHE[item["ticker"].upper()] = str(item["cik_str"]).zfill(10)
    cik = _CIK_MAP_CACHE.get(ticker.upper())
    if not cik:
        raise ValueError(f"CIK not found for US ticker {ticker}")
    return cik

XBRL_TAGS = {
    "sales": ["RevenueFromContractWithCustomerExcludingAssessedTax", "Revenues", "SalesRevenueNet", "SalesRevenueGoodsNet"],
    "op_profit": ["OperatingIncomeLoss"],
    "net_profit": ["NetIncomeLoss"],
    "interest": ["InterestExpense", "InterestExpenseDebt"],
    "depreciation": ["DepreciationDepletionAndAmortization", "DepreciationAndAmortization", "Depreciation"],
    "pbt": ["IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest", "IncomeLossFromContinuingOperationsBeforeIncomeTaxesMinorityInterestAndIncomeLossFromEquityMethodInvestments"],
    "tax": ["IncomeTaxExpenseBenefit"],
    "eps": ["EarningsPerShareDiluted", "EarningsPerShareBasic"],
    "dividends": ["PaymentsOfDividendsCommonStock", "PaymentsOfDividends"],
    "equity": ["StockholdersEquity", "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"],
    "debt_lt": ["LongTermDebtNoncurrent", "LongTermDebt"],
    "debt_st": ["ShortTermBorrowings", "LongTermDebtCurrent", "DebtCurrent"],
    "cash": ["CashAndCashEquivalentsAtCarryingValue", "CashCashEquivalentsAndShortTermInvestments"],
    "total_assets": ["Assets"],
    "curr_liab": ["LiabilitiesCurrent"],
    "shares": ["CommonStockSharesOutstanding", "WeightedAverageNumberOfDilutedSharesOutstanding"],
    "cfo": ["NetCashProvidedByUsedInOperatingActivities"],
    "cfi": ["NetCashProvidedByUsedInInvestingActivities"],
    "cff": ["NetCashProvidedByUsedInFinancingActivities"],
}

def _extract_xbrl_series(us_gaap: dict, tag_list: list, form_type: str, unit_key="USD"):
    points = {}
    for tag in tag_list:
        if tag not in us_gaap:
            continue
        units = us_gaap[tag].get("units", {})
        records = units.get(unit_key) or units.get("USD/shares") or units.get("shares") or []
        for rec in records:
            if rec.get("form") != form_type:
                continue
            end = rec.get("end")
            val = rec.get("val")
            if not end or val is None:
                continue
            if "start" in rec:
                d1 = datetime.strptime(rec["start"], "%Y-%m-%d")
                d2 = datetime.strptime(rec["end"], "%Y-%m-%d")
                days = (d2 - d1).days
                if form_type == "10-K" and not (300 <= days <= 400):
                    continue
                if form_type == "10-Q" and not (70 <= days <= 110):
                    continue
            prev = points.get(end)
            if not prev or rec.get("filed", "") > prev[1]:
                points[end] = (float(val), rec.get("filed", ""))
        if points:
            break
    return {k: v[0] for k, v in sorted(points.items())}

def fetch_us_company(symbol: str, price_metrics: dict) -> dict:
    sym = symbol.upper()
    cik = _get_cik(sym)
    r = requests.get(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json", headers=SEC_HEADERS, timeout=25)
    r.raise_for_status()
    facts = r.json()
    us_gaap = facts.get("facts", {}).get("us-gaap", {})
    entity_name = facts.get("entityName", sym)

    ann = {k: _extract_xbrl_series(us_gaap, tags, "10-K", "shares" if k == "shares" else "USD")
           for k, tags in XBRL_TAGS.items()}
    years = sorted(ann["sales"].keys())[-12:]
    yr_labels = [datetime.strptime(d, "%Y-%m-%d").strftime("%b %Y") for d in years]

    def m(series, dates, scale=1e6):
        return [round(series[d] / scale, 2) if d in series else None for d in dates]

    sales_a = m(ann["sales"], years)
    op_a = m(ann["op_profit"], years)
    exp_a = [round(s - o, 2) if (s is not None and o is not None) else None for s, o in zip(sales_a, op_a)]
    opm_a = [round(o / s * 100, 2) if (s and o is not None) else None for s, o in zip(sales_a, op_a)]
    int_a = m(ann["interest"], years)
    dep_a = m(ann["depreciation"], years)
    pbt_a = m(ann["pbt"], years)
    tax_a = m(ann["tax"], years)
    tax_pct_a = [round(t / p * 100, 2) if (p and t is not None and p > 0) else None for t, p in zip(tax_a, pbt_a)]
    np_a = m(ann["net_profit"], years)
    eps_a = [round(ann["eps"][d], 2) if d in ann["eps"] else None for d in years]
    div_a = m(ann["dividends"], years)
    payout_a = [round(abs(dv) / npv * 100, 2) if (npv and dv is not None and npv > 0) else None for dv, npv in zip(div_a, np_a)]

    qtr = {k: _extract_xbrl_series(us_gaap, tags, "10-Q", "USD")
           for k in ["sales", "op_profit", "interest", "depreciation", "pbt", "tax", "net_profit", "eps"]}
    q_dates = sorted(qtr["sales"].keys())[-13:]
    q_labels = [datetime.strptime(d, "%Y-%m-%d").strftime("%b %Y") for d in q_dates]
    q_sales = m(qtr["sales"], q_dates)
    q_op = m(qtr["op_profit"], q_dates)
    q_exp = [round(s - o, 2) if (s is not None and o is not None) else None for s, o in zip(q_sales, q_op)]
    q_opm = [round(o / s * 100, 2) if (s and o is not None) else None for s, o in zip(q_sales, q_op)]
    q_np = m(qtr["net_profit"], q_dates)
    q_eps = [round(qtr["eps"][d], 2) if d in qtr["eps"] else None for d in q_dates]

    eq_a = m(ann["equity"], years)
    debt_a = [
        round(((ann["debt_lt"].get(d, 0) + ann["debt_st"].get(d, 0)) / 1e6), 2)
        if (d in ann["debt_lt"] or d in ann["debt_st"]) else None
        for d in years
    ]
    cash_a = m(ann["cash"], years)
    assets_a = m(ann["total_assets"], years)
    cliab_a = m(ann["curr_liab"], years)
    cfo_a = m(ann["cfo"], years)
    cfi_a = m(ann["cfi"], years)
    cff_a = m(ann["cff"], years)

    last_eq = eq_a[-1] if eq_a else None
    last_debt = debt_a[-1] if debt_a else 0.0
    last_cash = cash_a[-1] if cash_a else None
    last_np = np_a[-1] if np_a else None
    last_op = op_a[-1] if op_a else None
    last_assets = assets_a[-1] if assets_a else None
    last_cliab = cliab_a[-1] if cliab_a else None
    last_shares = (ann["shares"][years[-1]] / 1e6) if (years and years[-1] in ann["shares"]) else None

    yf_info = {}
    try:
        yf_info = yf.Ticker(sym).info or {}
    except Exception:
        pass

    price = price_metrics.get("price") or yf_info.get("currentPrice")
    if not last_shares and yf_info.get("sharesOutstanding"):
        last_shares = yf_info["sharesOutstanding"] / 1e6

    mcap_m = round(price * last_shares, 2) if (price and last_shares) else None
    pe = round(mcap_m / last_np, 1) if (mcap_m and last_np and last_np > 0) else None
    bvps = round(last_eq / last_shares, 2) if (last_eq and last_shares) else None
    pb = round(price / bvps, 2) if (price and bvps and bvps > 0) else None
    roe = round(last_np / last_eq * 100, 1) if (last_np and last_eq and last_eq > 0) else None
    cap_emp = (last_assets - last_cliab) if (last_assets and last_cliab) else None
    roce = round(last_op / cap_emp * 100, 1) if (last_op and cap_emp and cap_emp > 0) else None
    d_to_e = round(last_debt / last_eq, 2) if (last_debt is not None and last_eq and last_eq > 0) else None

    top_ratios = {
        "Market Cap": f"${mcap_m:,.0f} M" if mcap_m else "—",
        "Current Price": f"${price:,.2f}" if price else "—",
        "High / Low": f"${price_metrics.get('high_52w', '—')} / {price_metrics.get('low_52w', '—')}",
        "Stock P/E": f"{pe}" if pe else "—",
        "Book Value": f"${bvps}" if bvps else "—",
        "Price to Book": f"{pb}" if pb else "—",
        "ROCE": f"{roce} %" if roce is not None else "—",
        "ROE": f"{roe} %" if roe is not None else "—",
        "Debt to Equity": f"{d_to_e}" if d_to_e is not None else "—",
        "RSI": f"{price_metrics.get('rsi_14', '—')}",
        "Down from 52w high": f"{price_metrics.get('down_from_52w_high', '—')} %",
        "Debt": f"${last_debt:,.0f} M" if last_debt is not None else "—",
        "Cash Equivalents": f"${last_cash:,.0f} M" if last_cash is not None else "—",
        "Net Profit": f"${last_np:,.0f} M" if last_np is not None else "—",
        "Dividend Payout": f"{payout_a[-1]} %" if (payout_a and payout_a[-1] is not None) else "—",
    }

    sales_g3 = calc_cagr(sales_a, 3)
    profit_g3 = calc_cagr(np_a, 3)

    growth_cards = {
        "Compounded Sales Growth": {
            "10 Years": f"{calc_cagr(sales_a, 10)}%" if calc_cagr(sales_a, 10) is not None else "—",
            "5 Years": f"{calc_cagr(sales_a, 5)}%" if calc_cagr(sales_a, 5) is not None else "—",
            "3 Years": f"{sales_g3}%" if sales_g3 is not None else "—",
        },
        "Compounded Profit Growth": {
            "10 Years": f"{calc_cagr(np_a, 10)}%" if calc_cagr(np_a, 10) is not None else "—",
            "5 Years": f"{calc_cagr(np_a, 5)}%" if calc_cagr(np_a, 5) is not None else "—",
            "3 Years": f"{profit_g3}%" if profit_g3 is not None else "—",
        },
        "Stock Price CAGR": {
            f"{k.replace('Y', ' Years')}": f"{v}%" if v is not None else "—"
            for k, v in price_metrics.get("price_cagr", {}).items()
        },
        "Return on Equity": {
            "Last Year": f"{roe}%" if roe is not None else "—",
        },
    }

    numeric_metrics = {
        "market_cap": mcap_m,
        "pe": pe,
        "roce": roce,
        "roe": roe,
        "book_value": bvps,
        "dividend_yield": None,
        "debt_to_equity": d_to_e,
        "opm": opm_a[-1] if opm_a else None,
        "sales_growth_3y": sales_g3,
        "profit_growth_3y": profit_g3,
        "price": price,
        "rsi": price_metrics.get("rsi_14"),
    }

    return {
        "market": "us",
        "symbol": sym,
        "name": entity_name,
        "currency": "$",
        "unit": "M",
        "source_url": f"https://www.sec.gov/edgar/browse/?CIK={cik}",
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "about": yf_info.get("longBusinessSummary", ""),
        "price_metrics": price_metrics,
        "top_ratios": top_ratios,
        "numeric_metrics": numeric_metrics,
        "quarters": {
            "columns": q_labels,
            "rows": [
                {"label": "Sales", "values": q_sales},
                {"label": "Expenses", "values": q_exp},
                {"label": "Operating Profit", "values": q_op},
                {"label": "OPM %", "values": q_opm},
                {"label": "Net Profit", "values": q_np},
                {"label": "EPS in $", "values": q_eps},
            ],
        },
        "profit_loss": {
            "columns": yr_labels,
            "rows": [
                {"label": "Sales", "values": sales_a},
                {"label": "Expenses", "values": exp_a},
                {"label": "Operating Profit", "values": op_a},
                {"label": "OPM %", "values": opm_a},
                {"label": "Interest", "values": int_a},
                {"label": "Depreciation", "values": dep_a},
                {"label": "Profit before tax", "values": pbt_a},
                {"label": "Tax %", "values": tax_pct_a},
                {"label": "Net Profit", "values": np_a},
                {"label": "EPS in $", "values": eps_a},
                {"label": "Dividend Payout %", "values": payout_a},
            ],
        },
        "balance_sheet": {
            "columns": yr_labels,
            "rows": [
                {"label": "Equity", "values": eq_a},
                {"label": "Borrowings (Debt)", "values": debt_a},
                {"label": "Cash Equivalents", "values": cash_a},
                {"label": "Total Assets", "values": assets_a},
            ],
        },
        "cash_flow": {
            "columns": yr_labels,
            "rows": [
                {"label": "Cash from Operating Activity", "values": cfo_a},
                {"label": "Cash from Investing Activity", "values": cfi_a},
                {"label": "Cash from Financing Activity", "values": cff_a},
            ],
        },
        "ratios_table": {"columns": [], "rows": []},
        "investors": {
            "columns": ["Holding %"],
            "rows": [
                {"label": "Institutions", "values": [round(yf_info.get("heldPercentInstitutions", 0) * 100, 2)]},
                {"label": "Insiders", "values": [round(yf_info.get("heldPercentInsiders", 0) * 100, 2)]},
            ],
        },
        "growth_cards": growth_cards,
    }

# ---------------------------------------------------------
# 4. R2 CACHE + FAST FUNDAMENTAL QUERY SCREENER
# ---------------------------------------------------------
def _update_market_index(mkt: str, company_data: dict):
    idx_key = f"fundamentals/{mkt}/_index.json"
    idx = read_r2_json(idx_key) or {}
    idx[company_data["symbol"]] = {
        "symbol": company_data["symbol"],
        "name": company_data["name"],
        **company_data.get("numeric_metrics", {}),
    }
    write_r2_json(idx_key, idx)

def get_company_fundamentals(market: str, symbol: str, df_sym: pd.DataFrame, refresh: bool = False) -> dict:
    mkt = "india" if market.lower() in ("india", "in", "nse", "bse") else "us"
    sym = symbol.upper().replace(".NS", "").replace(".BO", "")
    cache_key = f"fundamentals/{mkt}/{sym}.json"
    price_metrics = compute_price_metrics(df_sym)

    if not refresh:
        cached = read_r2_json(cache_key)
        if cached:
            cached["price_metrics"] = price_metrics
            return cached

    data = fetch_india_company(sym, price_metrics) if mkt == "india" else fetch_us_company(sym, price_metrics)
    write_r2_json(cache_key, data)
    _update_market_index(mkt, data)
    return data

METRIC_ALIASES = {
    "market capitalization": "market_cap",
    "market cap": "market_cap",
    "price to earning": "pe",
    "p/e": "pe",
    "pe": "pe",
    "return on capital employed": "roce",
    "roce": "roce",
    "return on equity": "roe",
    "roe": "roe",
    "debt to equity": "debt_to_equity",
    "opm": "opm",
    "sales growth 3years": "sales_growth_3y",
    "profit growth 3years": "profit_growth_3y",
    "current price": "price",
    "price": "price",
    "rsi": "rsi",
}

def run_fundamental_screen(market: str, query_str: str) -> dict:
    mkt = "india" if market.lower() in ("india", "in", "nse", "bse") else "us"
    idx = read_r2_json(f"fundamentals/{mkt}/_index.json") or {}
    if not idx:
        return {"market": mkt, "total_cached": 0, "matches": [], "message": "No companies cached yet. Open a few companies first to build your R2 index."}

    # Parse simple AND conditions: "Metric > Value"
    conditions = [c.strip() for c in re.split(r"\bAND\b", query_str, flags=re.IGNORECASE) if c.strip()]
    parsed_conds = []
    for cond in conditions:
        m_obj = re.match(r"^([a-zA-Z0-9\s/%]+?)\s*(>=|<=|>|<|=)\s*(-?\d+(?:\.\d+)?)$", cond)
        if not m_obj:
            raise ValueError(f"Could not understand condition: '{cond}'")
        raw_field, op, val_str = m_obj.groups()
        field = METRIC_ALIASES.get(raw_field.strip().lower())
        if not field:
            raise ValueError(f"Unknown metric: '{raw_field.strip()}'")
        parsed_conds.append((field, op, float(val_str)))

    matches = []
    for row in idx.values():
        ok = True
        for field, op, target in parsed_conds:
            v = row.get(field)
            if v is None:
                ok = False
                break
            if op == ">" and not (v > target): ok = False
            elif op == "<" and not (v < target): ok = False
            elif op == ">=" and not (v >= target): ok = False
            elif op == "<=" and not (v <= target): ok = False
            elif op == "=" and not (v == target): ok = False
            if not ok:
                break
        if ok:
            matches.append(row)

    return {"market": mkt, "total_cached": len(idx), "matches": matches}
