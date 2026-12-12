"""
admin_engine.py
Engine for Admin functions: Screener computations, ticker cache updates,
ticker news, analyst snapshots and a
persistent watchlist with price-target alerts (pushed via ntfy.sh), a paper
portfolio, an earnings calendar, saved screener presets and momentum stats
from the cached price history.
"""

import os
import re
import math
import shutil
import csv
import io
import uuid
import urllib.request
import json
import time
from datetime import datetime, date
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
import numpy as np
import yfinance as yf

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TICKERS_FILE = os.path.join(BASE_DIR, "tickers.txt")

# data/
#   watchlist.json             admin watchlist
#   portfolio.json             paper portfolio lots
#   screener_presets.json      saved screener filter sets
#   tickers/<SYMBOL>/          per-ticker cache written by the sync
#       info.json, financials.csv, balance_sheet.csv, history.csv, insider.json
DATA_DIR = os.path.join(BASE_DIR, "data")
TICKER_CACHE_DIR = os.path.join(DATA_DIR, "tickers")
WATCHLIST_FILE = os.path.join(DATA_DIR, "watchlist.json")
PORTFOLIO_FILE = os.path.join(DATA_DIR, "portfolio.json")
PRESETS_FILE = os.path.join(DATA_DIR, "screener_presets.json")
BASE_CURRENCY = "GBP"
NTFY_TOPIC = os.environ.get("NTFY_TOPIC")  # push alerts via https://ntfy.sh/<topic>

CACHE_FILES = {
    "info": "info.json",
    "financials": "financials.csv",
    "balance_sheet": "balance_sheet.csv",
    "history": "history.csv",
    "insider": "insider.json",
}

os.makedirs(TICKER_CACHE_DIR, exist_ok=True)

def ticker_dir(symbol):
    return os.path.join(TICKER_CACHE_DIR, symbol.upper())

def ticker_file(symbol, kind):
    """Path of one cached file for a ticker, e.g. ticker_file("AZN.L", "info")."""
    return os.path.join(ticker_dir(symbol), CACHE_FILES[kind])

def _migrate_flat_cache():
    """One-off move from the old flat layout (data/AZN.L_info.json) into
    data/tickers/AZN.L/info.json. Safe to run repeatedly."""
    pattern = re.compile(r"^(.+)_(info\.json|financials\.csv|balance_sheet\.csv|history\.csv|insider\.json|insider\.csv)$")
    for filename in os.listdir(DATA_DIR):
        m = pattern.match(filename)
        if not m: continue
        symbol, name = m.groups()
        os.makedirs(ticker_dir(symbol), exist_ok=True)
        try: os.replace(os.path.join(DATA_DIR, filename), os.path.join(ticker_dir(symbol), name))
        except OSError: pass

_migrate_flat_cache()

sync_status = {
    "running": False,
    "progress": 0,
    "total": 0,
    "current_ticker": "",
    "message": "Idle",
    "last_run": None,
    "errors": []
}

def naive_local_index(index):
    """Drop the timezone but keep each exchange's local date and time. Converting to
    UTC first would shift London (BST) midnight back to 23:00 the previous day."""
    idx = pd.DatetimeIndex(index)
    return idx.tz_localize(None) if idx.tz is not None else idx

def df_to_records(df):
    if df is None or not isinstance(df, pd.DataFrame) or df.empty:
        return []
    out = []
    for _, row in df.reset_index().iterrows():
        rec = {}
        for k, v in row.items():
            if hasattr(v, "strftime"):
                try: v = v.strftime("%Y-%m-%d")
                except Exception: v = str(v)
            elif isinstance(v, (np.integer, np.floating)):
                v = float(v) if isinstance(v, np.floating) else int(v)
            else:
                try:
                    if pd.isna(v): v = None
                except (TypeError, ValueError): pass
            rec[str(k)] = v
        out.append(rec)
    return out

def get_ticker_list():
    if os.path.exists(TICKERS_FILE):
        with open(TICKERS_FILE, "r") as f:
            tickers = [
                line.strip().upper() for line in f
                if line.strip() and not line.strip().startswith("#")
            ]
            if tickers: return tickers
    default_tickers = ['AZN.L', 'SHEL.L', 'HSBA.L', 'ULVR.L', 'BP.L', 'SAP.DE', 'SIE.DE', 'ALV.DE', 'MC.PA', 'OR.PA', 'TTE.PA']
    with open(TICKERS_FILE, "w") as f:
        for t in default_tickers: f.write(f"{t}\n")
    return default_tickers

def calculate_margin_of_safety(info):
    current_price = info.get("currentPrice") or info.get("regularMarketPrice")
    fcf = info.get("freeCashflow")
    shares = info.get("sharesOutstanding")
    total_debt = info.get("totalDebt") or 0
    total_cash = info.get("totalCash") or 0

    # Work in the price's main unit (pounds, not pence). Only pence-quoted listings
    # are divided: some .L tickers trade in USD or EUR.
    currency = info.get("currency", "")
    if currency in ["GBp", "GBX"]:
        currency = "GBP"
        if current_price: current_price /= 100.0

    if not current_price or not fcf or fcf <= 0 or not shares:
        return {"intrinsic_value": None, "margin_of_safety": None}

    # Cash flow, debt and cash are in the reporting currency, which can differ from
    # the trading currency (e.g. a London listing that reports in USD)
    fin_ccy = info.get("financialCurrency") or currency
    if currency and fin_ccy != currency:
        fx = fx_rate(fin_ccy, currency)
        if not fx:
            return {"intrinsic_value": None, "margin_of_safety": None}
        fcf, total_debt, total_cash = fcf * fx, total_debt * fx, total_cash * fx

    discount_rate = 0.09
    terminal_growth = 0.02
    growth_rate = info.get("earningsGrowth") or 0.05
    growth_rate = max(0.0, min(growth_rate, 0.15))

    projected_fcf_pv = 0
    current_fcf = fcf
    for year in range(1, 6):
        current_fcf *= (1 + growth_rate)
        projected_fcf_pv += current_fcf / ((1 + discount_rate) ** year)

    terminal_value = (current_fcf * (1 + terminal_growth)) / (discount_rate - terminal_growth)
    terminal_value_pv = terminal_value / ((1 + discount_rate) ** 5)

    enterprise_value = projected_fcf_pv + terminal_value_pv
    equity_value = enterprise_value + total_cash - total_debt
    intrinsic_value = equity_value / shares

    if intrinsic_value <= 0:
        return {"intrinsic_value": None, "margin_of_safety": None}

    margin_of_safety = (intrinsic_value - current_price) / intrinsic_value
    return {
        "intrinsic_value": round(intrinsic_value, 2),
        "margin_of_safety": round(margin_of_safety * 100, 2),
    }

def _history_yield(symbol):
    """Trailing-12-month dividend yield (%) from the cached price history. Dividends
    and prices there share the same units (pence for .L), so this is a reliable
    reference for the scale of Yahoo's reported yield."""
    if not symbol: return None
    path = ticker_file(symbol, "history")
    if not os.path.exists(path): return None
    try:
        h = pd.read_csv(path, usecols=["Date", "Close", "Dividends"], parse_dates=["Date"]).dropna(subset=["Close"])
    except Exception:
        return None
    if h.empty: return None
    last = h.iloc[-1]
    paid = h.loc[h["Date"] >= last["Date"] - pd.Timedelta(days=365), "Dividends"].sum()
    return float(paid / last["Close"] * 100) if paid > 0 and last["Close"] else None

def normalise_dividend_yield(info):
    """Dividend yield as a percentage (3.4 means 3.4%).

    Yahoo's `dividendYield` has been reported both as a fraction (0.034) and as a
    percentage (3.4), so a fixed rule gets some tickers 100x wrong. The reported value
    is rescaled by 1, 100 or 1/100, whichever lands closest to an independent
    estimate: the cached dividend history, else trailing dividend rate / price.
    The estimate only picks the scale; it is not used as the yield itself because
    the history includes one-off special dividends.
    """
    reported = _num(info.get("dividendYield"))
    reference = _history_yield((info.get("symbol") or "").upper())
    if reference is None:
        rate = _num(info.get("trailingAnnualDividendRate"))
        price = _num(info.get("currentPrice") or info.get("regularMarketPrice"))
        if rate and price:
            # Yahoo gives the rate in pounds but the price in pence for London listings
            if info.get("currency") in ("GBp", "GBX"): price /= 100.0
            reference = rate / price * 100
    if reported is None:
        return round(reference, 2) if reference else None
    if reported <= 0:
        return 0.0
    if reference:
        best = min((reported, reported * 100, reported / 100), key=lambda c: abs(math.log(c / reference)))
        return round(best, 2)
    # No reference: Yahoo currently reports percentages, and a yield above 25% is far
    # more likely to be a 100x error than real
    return round(reported / 100 if reported > 25 else reported, 2)

def _financial_row(financials, names):
    """Values of the first matching row, newest year first, as floats."""
    if financials is None: return None
    for name in names:
        if name in financials.index:
            row = pd.to_numeric(financials.loc[name], errors="coerce")
            try: row = row[sorted(row.index, reverse=True)]
            except TypeError: pass
            row = row.dropna()
            if not row.empty: return row
    return None

def estimate_eps_growth(info, financials=None):
    """Annual EPS growth (as a fraction) for when Yahoo gives no earningsGrowth.
    Returns (growth, how) or (None, None).
      1. Compound annual growth of EPS over the longest stretch (up to 3 years)
         of reported financials that starts profitable
      2. Analysts' forward EPS against trailing EPS
    A loss in the latest annual results gives no usable growth figure. Genuinely
    loss-making companies are caught separately by their negative P/E."""
    eps = _financial_row(financials, ("Diluted EPS", "Basic EPS"))
    if eps is not None and len(eps) >= 2 and eps.iloc[0] > 0:
        eps = eps.iloc[:4]
        for years in range(len(eps) - 1, 0, -1):
            if eps.iloc[years] > 0:
                return (eps.iloc[0] / eps.iloc[years]) ** (1 / years) - 1, f"{years}y EPS growth"
    fwd, trl = _num(info.get("forwardEps")), _num(info.get("trailingEps"))
    if fwd and trl and trl > 0:
        return fwd / trl - 1, "forward vs trailing EPS"
    return None, None

def estimate_pe(info, financials=None):
    """P/E from net income / shares when Yahoo has neither trailing nor forward P/E."""
    ni = _financial_row(financials, ("Net Income", "Net Income Common Stockholders"))
    shares = _num(info.get("sharesOutstanding"))
    price = _num(info.get("currentPrice") or info.get("regularMarketPrice"))
    if ni is None or not shares or not price or ni.iloc[0] <= 0: return None
    ccy = info.get("currency") or ""
    if ccy in ("GBp", "GBX"): ccy, price = "GBP", price / 100.0
    fx = fx_rate(info.get("financialCurrency") or ccy, ccy) if ccy else 1.0
    if not fx: return None
    return price / (ni.iloc[0] * fx / shares)

# Beyond these, figures are almost always one-off distortions (e.g. Yahoo's
# earningsGrowth compares a single quarter with a year earlier, so a recovery from a
# bad quarter reads as +2000%). They are shown as "—" and treated as missing data.
MAX_SENSIBLE_GROWTH = 1.0   # 100% earnings growth a year
MAX_SENSIBLE_PE = 200

def is_investment_trust(info):
    """Investment trusts / closed-ended funds (incl. externally managed REITs).
    They have no staff of their own (an outside manager runs them), and Yahoo lists
    them with no industry or as Asset Management, or describes them as a fund.
    Real fund-management companies (Schroders, Man Group, 3i Group) have
    employees, so they are kept."""
    if info.get("fullTimeEmployees"): return False
    text = f"{info.get('longName') or ''} {info.get('longBusinessSummary') or ''}".lower()
    return (info.get("industry") in (None, "Asset Management")
            or any(k in text for k in ("investment trust", "closed-ended", "closed ended", "fund")))

def compute_metrics(info, financials=None, balance_sheet=None):
    metrics = {}
    gm = info.get("grossMargins")
    metrics["gross_margin"] = gm * 100 if gm is not None else None
    # _num: Yahoo sometimes stores P/E as text (e.g. "Infinity")
    metrics["pe"] = _num(info.get("trailingPE")) or _num(info.get("forwardPE"))
    metrics["pe_estimated"] = False
    if not metrics["pe"]:
        metrics["pe"] = estimate_pe(info, financials)
        metrics["pe_estimated"] = metrics["pe"] is not None
    metrics["pe_ignored"] = None
    if metrics["pe"] is not None and metrics["pe"] > MAX_SENSIBLE_PE:
        metrics["pe_ignored"] = f"P/E of {metrics['pe']:.0f} is not meaningful"
        metrics["pe"] = None
    de = info.get("debtToEquity")
    # Yahoo reports debtToEquity as a percentage (45.3 = 0.453x) for every ticker
    metrics["debt_equity"] = de / 100.0 if de is not None else None
    fcf = info.get("freeCashflow")
    metrics["fcf"] = fcf / 1e9 if fcf is not None else None
    
    pe = metrics["pe"]
    # PEGY = P/E / (earnings growth % + dividend yield %). If Yahoo has no growth
    # figure, estimate one. When PEGY can't be meaningful (loss-making, or growth +
    # yield <= 0) it is left out with a reason in pegy_ignored, like any other gap,
    # so the stock can still be found by lowering Min Metrics Available.
    eg = _num(info.get("earningsGrowth"))
    metrics["pegy_source"] = None
    if eg is None:
        eg, how = estimate_eps_growth(info, financials)
        if eg is not None: metrics["pegy_source"] = how
    dy_pct = normalise_dividend_yield(info)
    metrics["pegy"] = None
    metrics["pegy_ignored"] = metrics["pe_ignored"]
    if pe and pe > 0 and eg is None:
        eps = _financial_row(financials, ("Diluted EPS", "Basic EPS"))
        if eps is not None and eps.iloc[0] <= 0:
            # Profitable over the last 12 months (positive P/E) but the last annual
            # report was a loss, so there is no meaningful growth rate to use
            metrics["pegy_ignored"] = "last annual results were a loss, so no growth rate can be worked out"
    if eg is not None and eg > MAX_SENSIBLE_GROWTH:
        metrics["pegy_ignored"] = f"earnings growth of {eg * 100:.0f}% a year is not meaningful"
    elif pe is not None and pe <= 0:
        # A negative P/E would give a falsely "cheap" negative PEGY
        metrics["pegy_ignored"] = "loss-making (negative P/E)"
    elif pe and eg is not None:
        growth_total = (eg * 100) + (dy_pct or 0)
        if growth_total > 0: metrics["pegy"] = pe / growth_total
        else: metrics["pegy_ignored"] = (f"earnings shrinking ({eg * 100:.0f}% growth"
                                         f"{f' + {dy_pct:.1f}% yield' if dy_pct else ''} is not positive)")

    roce = None
    if financials is not None and balance_sheet is not None:
        try:
            ebit = None
            for k in ['Operating Income', 'EBIT']:
                if k in financials.index:
                    ebit = financials.loc[k].iloc[0]
                    break
            total_assets = balance_sheet.loc['Total Assets'].iloc[0] if 'Total Assets' in balance_sheet.index else None
            current_liab = 0
            for k in ['Current Liabilities', 'Total Current Liabilities']:
                if k in balance_sheet.index:
                    current_liab = balance_sheet.loc[k].iloc[0]
                    break
            if ebit is not None and total_assets is not None:
                cap_employed = total_assets - current_liab
                if cap_employed > 0: roce = (ebit / cap_employed) * 100
        except Exception: pass
    if roce is None:
        roe = info.get("returnOnEquity")
        roce = roe * 100 if roe is not None else None
        
    metrics["roce"] = roce
    metrics["dividend_yield"] = dy_pct  # percent
    mos = calculate_margin_of_safety(info)
    metrics["intrinsic_value"] = mos["intrinsic_value"]
    metrics["margin_of_safety"] = mos["margin_of_safety"]
    return metrics

def _net_from_transactions(transactions, months=6):
    """Net shares bought minus sold by insiders over the last `months`, from the
    transaction list (whose text reads e.g. "Bought at price ..." / "Sale at price ...").
    Returns None if there were no buys or sells in that window."""
    cutoff = (pd.Timestamp.now() - pd.DateOffset(months=months)).strftime("%Y-%m-%d")
    net, seen = 0.0, False
    for tx in transactions or []:
        when = str(tx.get("Start Date") or "")[:10]
        if not when or when < cutoff: continue
        text = f"{tx.get('Text') or ''} {tx.get('Transaction') or ''}".lower()
        shares = abs(_num(tx.get("Shares")) or 0)
        if re.search(r"\b(buy|bought|purchase)", text): net += shares; seen = True
        elif re.search(r"\b(sale|sold|sell)", text): net -= shares; seen = True
    return net if seen else None

def derive_insider_signal(purchases_records, transactions=None):
    """Buying / Selling / Flat over the last 6 months, or "—" with no activity.
    Counts open-market buys and sells from the transaction list. Yahoo's 6-month
    summary is only a fallback: its "Purchases" include share awards and option
    exercises (e.g. Apple shows net buying while insiders only sold), and for
    many UK stocks it is all zeros."""
    net = _net_from_transactions(transactions)
    if net is None:
        for rec in purchases_records or []:
            # Rows carry an "index" column first, so find the label by type, not position
            label = next((v for v in rec.values() if isinstance(v, str)), "")
            if "net shares purchased" in label.lower():
                # An all-zero summary means "no data" (common for UK stocks), not "flat"
                net = _num(rec.get("Shares")) or None
                break
    if net is None: return "—"
    if net > 0: return "Buying"
    if net < 0: return "Selling"
    return "Flat"

def load_insider_summary(symbol):
    insider_file = ticker_file(symbol, "insider")
    if not os.path.exists(insider_file): return "—"
    try:
        with open(insider_file, "r") as f: data = json.load(f)
        return derive_insider_signal(data.get("purchases", []), data.get("transactions", []))
    except Exception: return "—"

def run_sync_in_background():
    global sync_status
    sync_status["running"] = True
    sync_status["errors"] = []
    sync_status["message"] = "Initializing dataset sync..."
    try:
        tickers = get_ticker_list()
        sync_status["total"] = len(tickers)
        sync_status["progress"] = 0
        
        # Drop cached folders for tickers no longer in the list
        active_symbols = set(tickers)
        for folder in os.listdir(TICKER_CACHE_DIR):
            if folder not in active_symbols:
                shutil.rmtree(os.path.join(TICKER_CACHE_DIR, folder), ignore_errors=True)

        for index, symbol in enumerate(tickers, 1):
            sync_status["current_ticker"] = symbol
            sync_status["progress"] = index
            sync_status["message"] = f"Syncing {symbol} ({index}/{len(tickers)})"
            try:
                t = yf.Ticker(symbol)
                os.makedirs(ticker_dir(symbol), exist_ok=True)
                info = t.info or {}
                with open(ticker_file(symbol, "info"), "w") as f:
                    json.dump(info, f, indent=2)
                fin_df = t.financials
                if fin_df is not None and not fin_df.empty:
                    fin_df.to_csv(ticker_file(symbol, "financials"))
                bs_df = t.balance_sheet
                if bs_df is not None and not bs_df.empty:
                    bs_df.to_csv(ticker_file(symbol, "balance_sheet"))
                
                # Fetch and save historical daily stock prices incrementally
                history_file = ticker_file(symbol, "history")
                df_fresh = t.history(period="5y")
                if df_fresh is not None and not df_fresh.empty:
                    df_fresh.index = naive_local_index(df_fresh.index)
                    df_fresh.to_csv(history_file)

                insider_data = {
                    "transactions": df_to_records(t.get_insider_transactions()),
                    "roster": df_to_records(t.get_insider_roster_holders()),
                    "purchases": df_to_records(t.get_insider_purchases()),
                }
                with open(ticker_file(symbol, "insider"), "w") as f:
                    json.dump(insider_data, f, indent=2)
            except Exception as e:
                sync_status["errors"].append(f"Failed {symbol}: {str(e)}")
            time.sleep(1.0)
        sync_status["message"] = f"Completed sync of {len(tickers)} tickers!"
        sync_status["last_run"] = time.strftime("%Y-%m-%d %H:%M:%S")
    finally:
        sync_status["running"] = False
        sync_status["current_ticker"] = ""


# ── Sync status ──────────────────────────────────────────────────────────────

def get_sync_status():
    status = dict(sync_status)
    status["errors"] = list(sync_status["errors"])[-10:]
    status["percent"] = round(100 * status["progress"] / status["total"], 1) if status["total"] else 0
    return status


# ── Small helpers ────────────────────────────────────────────────────────────

def _num(v):
    """Return v as a finite float, or None."""
    try:
        v = float(v)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(v) or math.isinf(v) else v

def _fmt_date(v):
    if v is None: return None
    if isinstance(v, (int, float)):
        try: return datetime.fromtimestamp(v).strftime("%Y-%m-%d %H:%M")
        except (OverflowError, OSError, ValueError): return None
    if hasattr(v, "strftime"): return v.strftime("%Y-%m-%d")
    return str(v).replace("T", " ").replace("Z", "")[:16]


# ── Ticker news ──────────────────────────────────────────────────────────────

def _parse_news_item(item):
    """yfinance has shipped two news formats: a flat dict (old) and one nested
    under 'content' (new). Normalise both into one shape."""
    c = item.get("content") if isinstance(item.get("content"), dict) else None
    if c:
        url = (c.get("clickThroughUrl") or {}).get("url") or (c.get("canonicalUrl") or {}).get("url")
        thumb = None
        resolutions = (c.get("thumbnail") or {}).get("resolutions") or []
        if resolutions:
            thumb = min(resolutions, key=lambda r: r.get("width") or 10**6).get("url")
        return {
            "title": c.get("title"),
            "summary": c.get("summary") or c.get("description") or "",
            "publisher": (c.get("provider") or {}).get("displayName"),
            "url": url,
            "published": _fmt_date(c.get("pubDate") or c.get("displayTime")),
            "thumbnail": thumb,
        }
    resolutions = (item.get("thumbnail") or {}).get("resolutions") or []
    return {
        "title": item.get("title"),
        "summary": item.get("summary") or "",
        "publisher": item.get("publisher"),
        "url": item.get("link"),
        "published": _fmt_date(item.get("providerPublishTime")),
        "thumbnail": resolutions[-1].get("url") if resolutions else None,
    }

def get_ticker_news(symbol, count=10):
    raw = yf.Ticker(symbol.upper()).get_news(count=count) or []
    news = [_parse_news_item(i) for i in raw]
    news = [n for n in news if n["title"] and n["url"]]
    news.sort(key=lambda n: n["published"] or "", reverse=True)
    return news[:count]


# ── Analyst snapshot ─────────────────────────────────────────────────────────

def get_analyst_snapshot(symbol):
    t = yf.Ticker(symbol.upper())
    info = t.info or {}
    price = _num(info.get("currentPrice") or info.get("regularMarketPrice"))
    target = _num(info.get("targetMeanPrice"))

    snap = {
        "recommendation": (info.get("recommendationKey") or "").replace("_", " ").title() or None,
        "analysts": info.get("numberOfAnalystOpinions"),
        "target_mean": target,
        "target_low": _num(info.get("targetLowPrice")),
        "target_high": _num(info.get("targetHighPrice")),
        "upside_pct": round((target - price) / price * 100, 1) if price and target else None,
        "beta": _num(info.get("beta")),
        "short_pct_float": round(_num(info.get("shortPercentOfFloat")) * 100, 2) if _num(info.get("shortPercentOfFloat")) is not None else None,
        "next_earnings": None,
        "ex_dividend": None,
        "days_to_earnings": None,
    }

    try:
        cal = t.calendar or {}
        earnings = cal.get("Earnings Date") or []
        if not isinstance(earnings, list): earnings = [earnings]
        earnings = [d.date() if isinstance(d, datetime) else d for d in earnings]
        upcoming = sorted(d for d in earnings if isinstance(d, date) and d >= date.today())
        if upcoming:
            snap["next_earnings"] = upcoming[0].strftime("%Y-%m-%d")
            snap["days_to_earnings"] = (upcoming[0] - date.today()).days
        ex_div = cal.get("Ex-Dividend Date")
        if isinstance(ex_div, (date, datetime)): snap["ex_dividend"] = ex_div.strftime("%Y-%m-%d")
    except Exception:
        pass
    return snap


# ── Watchlist ────────────────────────────────────────────────────────────────

def load_watchlist():
    if not os.path.exists(WATCHLIST_FILE): return []
    try:
        with open(WATCHLIST_FILE, "r") as f: return json.load(f)
    except Exception:
        return []

def save_watchlist(items):
    with open(WATCHLIST_FILE, "w") as f:
        json.dump(items, f, indent=2)

def add_to_watchlist(symbol, target_price=None, direction="below", note=""):
    """Add or update a watchlist entry. direction is 'below' (alert when price
    drops to target, e.g. a buy level) or 'above' (e.g. a take-profit level)."""
    symbol = symbol.strip().upper()
    if not symbol: raise ValueError("Symbol required")
    items = [i for i in load_watchlist() if i["symbol"] != symbol]
    items.append({
        "symbol": symbol,
        "target_price": _num(target_price),
        "direction": "above" if direction == "above" else "below",
        "note": (note or "").strip()[:200],
        "added": datetime.now().strftime("%Y-%m-%d"),
    })
    save_watchlist(items)
    return items

def remove_from_watchlist(symbol):
    symbol = symbol.strip().upper()
    items = [i for i in load_watchlist() if i["symbol"] != symbol]
    save_watchlist(items)
    return items

def _watchlist_quote(entry):
    row = dict(entry)
    row.update({"name": None, "price": None, "change_pct": None, "range_pos": None,
                "to_target_pct": None, "alert": False, "currency": None, "error": None})
    try:
        t = yf.Ticker(entry["symbol"])
        fi = t.fast_info
        price = _num(fi.last_price)
        prev = _num(fi.previous_close)
        lo, hi = _num(fi.year_low), _num(fi.year_high)
        row["currency"] = fi.currency
        row["price"] = round(price, 2) if price else None
        if price and prev: row["change_pct"] = round((price - prev) / prev * 100, 2)
        if price and lo is not None and hi and hi > lo:
            row["range_pos"] = round((price - lo) / (hi - lo) * 100, 1)

        target = entry.get("target_price")
        if price and target:
            row["to_target_pct"] = round((target - price) / price * 100, 2)
            row["alert"] = price <= target if entry.get("direction") == "below" else price >= target
    except Exception as e:
        row["error"] = str(e)
    return row

def get_watchlist_quotes():
    items = load_watchlist()
    if not items: return []
    with ThreadPoolExecutor(max_workers=min(8, len(items))) as pool:
        rows = list(pool.map(_watchlist_quote, items))
    # Triggered alerts first, then by daily move
    rows.sort(key=lambda r: (not r["alert"], -(abs(r["change_pct"]) if r["change_pct"] is not None else -1)))
    return rows


# ── JSON file helpers ────────────────────────────────────────────────────────

def _load_json(path, default):
    if not os.path.exists(path): return default
    try:
        with open(path, "r") as f: return json.load(f)
    except Exception:
        return default

def _save_json(path, data):
    tmp = path + ".tmp"
    with open(tmp, "w") as f: json.dump(data, f, indent=2)
    os.replace(tmp, path)


# ── Momentum from the cached price history ──────────────────────────────────

def compute_momentum(symbol):
    """3M / 12M returns and distance below the 52-week high, from history.csv.
    Uses ~21 trading days a month."""
    out = {"mom_3m": None, "mom_12m": None, "off_high": None}
    path = ticker_file(symbol, "history")
    if not os.path.exists(path): return out
    try:
        close = pd.read_csv(path, usecols=["Close"])["Close"].dropna()
    except Exception:
        return out
    if close.empty: return out
    last = close.iloc[-1]
    if len(close) > 63: out["mom_3m"] = round(float(last / close.iloc[-64] - 1) * 100, 1)
    if len(close) > 252: out["mom_12m"] = round(float(last / close.iloc[-253] - 1) * 100, 1)
    high = close.iloc[-252:].max()
    if high: out["off_high"] = round(float(last / high - 1) * 100, 1)
    return out


# ── Currency conversion ──────────────────────────────────────────────────────

_fx_cache = {}

def fx_rate(currency, base=BASE_CURRENCY):
    """Multiplier converting an amount in `currency` into `base`.
    GBp/GBX (pence) are handled as GBP / 100. Cached for 30 minutes."""
    if not currency: return None
    scale = 1.0
    if currency in ("GBp", "GBX"):
        currency, scale = "GBP", 0.01
    if currency == base: return scale
    key = (currency, base)
    hit = _fx_cache.get(key)
    if hit and time.time() - hit[1] < 1800: return hit[0] * scale
    try:
        rate = _num(yf.Ticker(f"{currency}{base}=X").fast_info.last_price)
    except Exception:
        rate = None
    if rate: _fx_cache[key] = (rate, time.time())
    return rate * scale if rate else None


# ── Paper portfolio ──────────────────────────────────────────────────────────

def load_portfolio():
    return _load_json(PORTFOLIO_FILE, [])

def _make_lot(symbol, shares, cost, bought=None, note=""):
    """Validate one purchase. `cost` is per share in the ticker's quote currency
    (pence for .L tickers). `bought` may be any common date format."""
    symbol = (symbol or "").strip().upper()
    shares, cost = _num(shares), _num(cost)
    if not symbol or not shares or shares <= 0 or cost is None or cost < 0:
        raise ValueError("Symbol, a positive share count and a cost are required")
    if bought:
        raw = str(bought).strip()
        # ISO (2025-06-01) is year-first; anything else is read UK-style (01/06/2025)
        iso = re.match(r"^\d{4}[-/.]\d{1,2}[-/.]\d{1,2}", raw)
        try: bought = pd.to_datetime(raw, dayfirst=not iso).strftime("%Y-%m-%d")
        except (ValueError, TypeError): raise ValueError(f"Unreadable date '{bought}'")
    return {
        "id": uuid.uuid4().hex[:12],
        "symbol": symbol, "shares": shares, "cost": cost,
        "bought": bought or datetime.now().strftime("%Y-%m-%d"),
        "note": (note or "").strip()[:200],
    }

def add_lot(symbol, shares, cost, bought=None, note=""):
    lots = load_portfolio()
    lots.append(_make_lot(symbol, shares, cost, bought, note))
    _save_json(PORTFOLIO_FILE, lots)
    return lots

# Accepted CSV header names (case, spaces and punctuation are ignored)
CSV_COLUMNS = {
    "symbol": {"symbol", "ticker", "code", "epic", "instrument"},
    "shares": {"shares", "quantity", "qty", "units", "holding", "amount"},
    "cost":   {"cost", "costpershare", "price", "avgcost", "averagecost", "averageprice",
               "purchaseprice", "buyprice", "pricepershare"},
    "bought": {"bought", "date", "purchasedate", "tradedate", "buydate"},
    "note":   {"note", "notes", "comment", "comments"},
}

def _clean_number(v):
    """'£1,234.50' / '1 234,5' style strings -> float (None if unreadable)."""
    v = re.sub(r"[^\d.\-]", "", str(v or "").replace(",", ""))
    return _num(v) if v else None

def import_portfolio_csv(text, replace=False):
    """Import lots from CSV text. Needs symbol, shares and cost-per-share columns;
    date and note are optional. Rows with problems are skipped and reported.
    With replace=True the existing portfolio is overwritten (only if at least
    one row is valid)."""
    reader = csv.DictReader(io.StringIO(text.lstrip("\ufeff")))
    if not reader.fieldnames:
        raise ValueError("The CSV is empty")
    norm = lambda h: re.sub(r"[^a-z]", "", (h or "").lower())
    colmap = {}
    for field in reader.fieldnames:
        for key, names in CSV_COLUMNS.items():
            if norm(field) in names and key not in colmap:
                colmap[key] = field
    missing = [k for k in ("symbol", "shares", "cost") if k not in colmap]
    if missing:
        raise ValueError(f"Missing column(s): {', '.join(missing)}. Found: {', '.join(reader.fieldnames)}")

    new_lots, errors = [], []
    for line_no, row in enumerate(reader, start=2):
        if not any((v or "").strip() for v in row.values()): continue
        try:
            new_lots.append(_make_lot(
                row.get(colmap["symbol"]), _clean_number(row.get(colmap["shares"])),
                _clean_number(row.get(colmap["cost"])),
                row.get(colmap["bought"]) if "bought" in colmap else None,
                row.get(colmap["note"], "") if "note" in colmap else "",
            ))
        except ValueError as e:
            errors.append(f"Line {line_no}: {e}")

    if new_lots:
        _save_json(PORTFOLIO_FILE, new_lots if replace else load_portfolio() + new_lots)
    return {"imported": len(new_lots), "errors": errors[:20], "replaced": bool(replace and new_lots)}

def portfolio_to_csv():
    out = io.StringIO()
    w = csv.writer(out)
    w.writerow(["symbol", "shares", "cost", "bought", "note"])
    for l in load_portfolio():
        w.writerow([l["symbol"], l["shares"], l["cost"], l["bought"], l.get("note", "")])
    return out.getvalue()

def remove_lot(lot_id):
    lots = [l for l in load_portfolio() if l["id"] != lot_id]
    _save_json(PORTFOLIO_FILE, lots)
    return lots

def _holding_quote(symbol):
    t = yf.Ticker(symbol)
    fi = t.fast_info
    q = {"price": _num(fi.last_price), "prev": _num(fi.previous_close), "currency": fi.currency, "dividends": None}
    try:
        divs = t.dividends
        if divs is not None and not divs.empty:
            divs.index = naive_local_index(divs.index)
            q["dividends"] = divs
    except Exception:
        pass
    return q

def get_portfolio_view():
    lots = load_portfolio()
    if not lots:
        return {"base": BASE_CURRENCY, "lots": [], "summary": None, "allocation": []}

    symbols = sorted({l["symbol"] for l in lots})
    with ThreadPoolExecutor(max_workers=min(8, len(symbols))) as pool:
        quotes = dict(zip(symbols, pool.map(_holding_quote, symbols)))

    year_ago = pd.Timestamp.now() - pd.Timedelta(days=365)
    rows, alloc = [], {}
    tot = {"value": 0.0, "cost": 0.0, "day": 0.0, "divs_received": 0.0, "income_ttm": 0.0}
    for lot in lots:
        q = quotes[lot["symbol"]]
        fx = fx_rate(q["currency"])
        price, sh = q["price"], lot["shares"]
        row = dict(lot, price=price, currency=q["currency"], value=None, pnl=None, pnl_pct=None,
                   day_pnl=None, divs_received=None, error=None if price else "No price")
        if price and fx:
            value = price * sh * fx
            cost = lot["cost"] * sh * fx
            row.update(value=round(value, 2), pnl=round(value - cost, 2),
                       pnl_pct=round((price / lot["cost"] - 1) * 100, 2) if lot["cost"] else None)
            tot["value"] += value; tot["cost"] += cost
            alloc[lot["symbol"]] = alloc.get(lot["symbol"], 0) + value
            if q["prev"]:
                row["day_pnl"] = round((price - q["prev"]) * sh * fx, 2)
                tot["day"] += row["day_pnl"]
            divs = q["dividends"]
            if divs is not None:
                received = float(divs[divs.index >= pd.Timestamp(lot["bought"])].sum()) * sh * fx
                row["divs_received"] = round(received, 2)
                tot["divs_received"] += received
                tot["income_ttm"] += float(divs[divs.index >= year_ago].sum()) * sh * fx
        rows.append(row)

    summary = {k: round(v, 2) for k, v in tot.items()}
    summary["pnl"] = round(tot["value"] - tot["cost"], 2)
    summary["pnl_pct"] = round((tot["value"] / tot["cost"] - 1) * 100, 2) if tot["cost"] else None
    prev_value = tot["value"] - tot["day"]
    summary["day_pct"] = round(tot["day"] / prev_value * 100, 2) if prev_value else None
    summary["yield_pct"] = round(tot["income_ttm"] / tot["value"] * 100, 2) if tot["value"] else None
    allocation = sorted(({"symbol": k, "value": round(v, 2),
                          "weight": round(v / tot["value"] * 100, 1) if tot["value"] else 0}
                         for k, v in alloc.items()), key=lambda a: -a["value"])
    rows.sort(key=lambda r: (r["symbol"], r["bought"]))
    return {"base": BASE_CURRENCY, "lots": rows, "summary": summary, "allocation": allocation}


# ── Earnings calendar ────────────────────────────────────────────────────────

def _next_earnings(symbol):
    try:
        cal = yf.Ticker(symbol).calendar or {}
        dates = cal.get("Earnings Date") or []
        if not isinstance(dates, list): dates = [dates]
        dates = sorted(d.date() if isinstance(d, datetime) else d for d in dates if isinstance(d, (date, datetime)))
        upcoming = [d for d in dates if d >= date.today()]
        if not upcoming: return None
        d = upcoming[0]
        return {"symbol": symbol, "date": d.strftime("%Y-%m-%d"), "days": (d - date.today()).days,
                "eps_estimate": _num(cal.get("Earnings Average"))}
    except Exception:
        return None

def get_earnings_calendar():
    """Upcoming earnings for every watchlist and portfolio ticker."""
    watch = {i["symbol"] for i in load_watchlist()}
    held = {l["symbol"] for l in load_portfolio()}
    symbols = sorted(watch | held)
    if not symbols: return []
    with ThreadPoolExecutor(max_workers=min(8, len(symbols))) as pool:
        rows = [r for r in pool.map(_next_earnings, symbols) if r]
    for r in rows:
        r["source"] = " + ".join(x for x, s in (("held", held), ("watch", watch)) if r["symbol"] in s)
    return sorted(rows, key=lambda r: r["date"])


# ── Push notifications for watchlist alerts ─────────────────────────────────

def send_push(title, message, tags="chart_with_upwards_trend"):
    """Send a push notification through ntfy.sh. Needs NTFY_TOPIC set; install the
    ntfy app on your phone and subscribe to the same topic."""
    if not NTFY_TOPIC:
        raise RuntimeError("NTFY_TOPIC is not set")
    req = urllib.request.Request(
        f"https://ntfy.sh/{NTFY_TOPIC}", data=message.encode("utf-8"), method="POST",
        headers={"Title": title, "Tags": tags},
    )
    with urllib.request.urlopen(req, timeout=10) as resp:
        return resp.status == 200

def check_watchlist_alerts(notify=True):
    """Check every target. A push is sent the first time an alert triggers; it
    re-arms once the price moves back past the target. Returns triggered rows."""
    rows = get_watchlist_quotes()
    items = {i["symbol"]: i for i in load_watchlist()}
    newly = []
    for r in rows:
        entry = items.get(r["symbol"])
        if not entry: continue
        if r["alert"] and not entry.get("notified"):
            newly.append(r)
            entry["notified"] = datetime.now().strftime("%Y-%m-%d %H:%M")
        elif not r["alert"] and r["price"] is not None and entry.get("notified"):
            entry.pop("notified")
    if notify and newly and NTFY_TOPIC:
        lines = [f"{r['symbol']} {r['price']} {'≤' if r['direction'] == 'below' else '≥'} {r['target_price']}"
                 + (f"  ({r['note']})" if r.get("note") else "") for r in newly]
        send_push(f"{len(newly)} watchlist alert(s)", "\n".join(lines), tags="bell")
    save_watchlist(list(items.values()))
    return newly


# ── Screener presets ─────────────────────────────────────────────────────────

def load_presets():
    return _load_json(PRESETS_FILE, {})

def save_preset(name, filters):
    name = (name or "").strip()[:40]
    if not name: raise ValueError("Preset name required")
    presets = load_presets()
    presets[name] = {k: _num(v) for k, v in (filters or {}).items()}
    _save_json(PRESETS_FILE, presets)
    return presets

def delete_preset(name):
    presets = load_presets()
    presets.pop(name, None)
    _save_json(PRESETS_FILE, presets)
    return presets


# ── Buffett balance-sheet check ──────────────────────────────────────────────

def _bs_value(bs, names, col):
    """First available value among `names` for one balance-sheet column, or None."""
    for name in names:
        if name in bs.index:
            v = _num(bs.at[name, col])
            if v is not None: return v
    return None

def buffett_balance_sheet_check(bs):
    """Five balance-sheet rules in the style of Warren Buffett's checklist.
    Returns {"date", "rules": [{"rule", "pass": True/False/None, "detail"}], "score", "out_of"}
    or None without data. Values are in the company's reporting currency.

    Lease obligations are taken out of debt and liabilities: Yahoo includes them,
    which makes store/office-heavy companies look far more indebted than they are.
    Rules whose data is missing come back as pass=None and aren't counted."""
    if bs is None or getattr(bs, "empty", True): return None
    cols = sorted(bs.columns, key=lambda c: str(c), reverse=True)  # newest year first
    latest, prev = cols[0], (cols[1] if len(cols) > 1 else None)
    get = lambda names, col=latest: _bs_value(bs, names, col)

    leases = get(["Capital Lease Obligations"]) or 0.0
    cash = get(["Cash Cash Equivalents And Short Term Investments", "Cash And Cash Equivalents"])
    debt = get(["Total Debt"])
    debt_ex_leases = max((debt or 0.0) - leases, 0.0)
    liabilities = get(["Total Liabilities Net Minority Interest", "Total Liabilities"])
    equity = get(["Stockholders Equity", "Total Equity Gross Minority Interest"])
    preferred = get(["Preferred Stock", "Preferred Stock Equity", "Preferred Shares Number"])
    re_now = get(["Retained Earnings"])
    re_prev = get(["Retained Earnings"], prev) if prev is not None else None
    treasury = get(["Treasury Stock", "Treasury Shares Number"])
    shares_now = get(["Ordinary Shares Number", "Share Issued"])
    shares_prev = get(["Ordinary Shares Number", "Share Issued"], prev) if prev is not None else None
    shares_fell = bool(shares_now and shares_prev and shares_now < shares_prev)

    rules = []
    # 1. More cash than debt. No "Total Debt" row usually means no debt.
    rules.append({"rule": "Cash > debt (excl. leases)",
                  "pass": None if cash is None else cash > debt_ex_leases,
                  "values": {"cash": cash, "debt": debt_ex_leases}})
    # 2. Total liabilities / equity below 0.8
    if liabilities is None or equity is None:
        de, ok = None, None
    else:
        de = (liabilities - leases) / equity if equity > 0 else None
        ok = de is not None and de < 0.8   # negative equity is a fail
    rules.append({"rule": "Liabilities / equity < 0.8", "pass": ok, "values": {"ratio": de}})
    # 3. No preferred stock (Yahoo omits the row when there is none)
    rules.append({"rule": "No preferred stock", "pass": not preferred, "values": {"preferred": preferred or 0.0}})
    # 4. Retained earnings positive and growing
    rules.append({"rule": "Retained earnings growing",
                  "pass": None if re_now is None or re_prev is None else (re_now > 0 and re_now > re_prev),
                  "values": {"latest": re_now, "previous": re_prev}})
    # 5. Buybacks: treasury stock on the books, or fewer shares in issue than a year
    #    earlier (companies like Apple cancel repurchased shares, leaving no treasury stock)
    rules.append({"rule": "Has bought back shares", "pass": bool(treasury) or shares_fell,
                  "values": {"treasury": treasury or 0.0, "shares_now": shares_now, "shares_prev": shares_prev}})

    counted = [r for r in rules if r["pass"] is not None]
    return {"date": str(latest)[:10], "rules": rules,
            "score": sum(1 for r in counted if r["pass"]), "out_of": len(counted)}

def cached_buffett_check(symbol):
    path = ticker_file(symbol, "balance_sheet")
    if not os.path.exists(path): return None
    try: return buffett_balance_sheet_check(pd.read_csv(path, index_col=0))
    except Exception: return None
