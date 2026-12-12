import hmac
import math
import os
import json
import threading
from datetime import datetime

import numpy as np
import pandas as pd
import yfinance as yf
from flask import Blueprint, jsonify, request, render_template, Response

import engines.strategy_engine as strategy_engine
import engines.admin_engine as admin_engine

trading_bp = Blueprint("trading", __name__)

ADMIN_SECRET_TOKEN = os.environ.get("ADMIN_SECRET_TOKEN")
if not ADMIN_SECRET_TOKEN:
    raise RuntimeError("CRITICAL ERROR: 'ADMIN_SECRET_TOKEN' environment variable is missing!")

def _token_ok(value):
    """Constant-time comparison so the password can't be guessed from response timing."""
    return isinstance(value, str) and hmac.compare_digest(value.encode(), ADMIN_SECRET_TOKEN.encode())

def _is_admin():
    return _token_ok(request.headers.get("X-Admin-Token"))

TICKERS_FILE = admin_engine.TICKERS_FILE

PERIOD_MAP = {
    "1D":  ("1d",  "5m"),
    "1W":  ("5d",  "30m"),
    "1M":  ("1mo", "1d"),
    "3M":  ("3mo", "1d"),
    "6M":  ("6mo", "1d"),
    "1Y":  ("1y",  "1d"),
    "2Y":  ("2y",  "1wk"),
    "5Y":  ("5y",  "1wk"),
    "All": ("max", "1mo"),
}

QUOTE_KEYS = [
    "longName", "shortName", "sector", "industry", "longBusinessSummary",
    "currentPrice", "previousClose", "open", "dayLow", "dayHigh",
    "fiftyTwoWeekLow", "fiftyTwoWeekHigh", "marketCap", "currency", "symbol",
]

def clean(val):
    if val is None: return None
    if isinstance(val, float) and (math.isnan(val) or math.isinf(val)): return None
    if isinstance(val, np.integer): return int(val)
    if isinstance(val, np.floating):
        v = float(val)
        return None if (math.isnan(v) or math.isinf(v)) else v
    return val

def series_to_json(s: pd.Series, fmt="%Y-%m-%d"):
    labels, values = [], []
    for ts, v in s.items():
        v = clean(v)
        if v is None: continue
        try:
            labels.append(ts.strftime(fmt))
        except Exception: pass
        values.append(v)
    return {"labels": labels, "values": values}

def _build_chart_markers(df, trades):
    labels_all = [ts.strftime("%Y-%m-%d") for ts in df.index]
    label_index = {l: i for i, l in enumerate(labels_all)}
    buy_markers, sell_markers = [], []

    for open_trade, sell_trade, pnl in trades:
        buy_date = open_trade[1].strftime("%Y-%m-%d")
        sell_date = sell_trade[1].strftime("%Y-%m-%d")
        bi = label_index.get(buy_date)
        si = label_index.get(sell_date)
        if bi is not None:
            buy_markers.append({"index": bi, "price": open_trade[2]})
        if si is not None:
            sell_markers.append({"index": si, "price": sell_trade[2], "pnl": pnl})

    return buy_markers, sell_markers

@trading_bp.route("/trading")
def trading_page():
    return render_template("trading.html")

@trading_bp.route("/api/trading/quote/<symbol>")
def get_quote(symbol):
    try:
        info = yf.Ticker(symbol.upper()).info or {}
        if not info.get("currentPrice") and not info.get("regularMarketPrice"):
            return jsonify({"error": f"No data for '{symbol}'"}), 404

        out = {k: clean(info.get(k)) for k in QUOTE_KEYS}
        if out.get("currentPrice") is None:
            out["currentPrice"] = clean(info.get("regularMarketPrice"))
            
        mos = admin_engine.calculate_margin_of_safety(info)
        out["intrinsicValue"] = mos["intrinsic_value"]
        out["marginOfSafety"] = mos["margin_of_safety"]
        return jsonify(out)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@trading_bp.route("/api/trading/history/<symbol>")
def get_history(symbol):
    period = request.args.get("period", "1Y")
    p, i = PERIOD_MAP.get(period, ("1y", "1d"))
    try:
        t = yf.Ticker(symbol.upper())
        df = t.history(period=p, interval=i)
        if df is None or df.empty:
            return jsonify({"error": "No history data"}), 404
        # Intraday intervals (1D / 1W) need the time in the label
        intraday = i.endswith("m")
        fmt = "%Y-%m-%d %H:%M" if intraday else "%Y-%m-%d"
        out = {"close": series_to_json(df["Close"], fmt), "volume": series_to_json(df["Volume"], fmt)}
        if not intraday and request.args.get("sma", "1") != "0":
            out.update(_daily_smas(t, df.index, fmt))
        return jsonify(out)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

def _daily_smas(ticker, index, fmt, windows=(50, 200)):
    """50/200-day moving averages lined up with the chart's dates. They are always
    computed from daily closes (with enough lookback before the window) so weekly
    and monthly charts still show true day-based averages."""
    idx = admin_engine.naive_local_index(index).normalize()
    start = idx[0] - pd.Timedelta(days=int(max(windows) * 1.6))
    daily = ticker.history(start=start.strftime("%Y-%m-%d"), interval="1d")
    out = {}
    if daily is None or daily.empty: return out
    daily.index = admin_engine.naive_local_index(daily.index).normalize()
    for w in windows:
        sma = daily["Close"].rolling(w).mean()
        aligned = sma.reindex(sma.index.union(idx)).ffill().reindex(idx)
        aligned.index = index
        out[f"sma{w}"] = series_to_json_aligned(aligned, fmt)
    return out

def series_to_json_aligned(s, fmt):
    """Like series_to_json, but keeps gaps as null so values stay aligned with labels."""
    return {"labels": [ts.strftime(fmt) for ts in s.index], "values": [clean(v) for v in s.values]}

@trading_bp.route("/api/trading/backtest", methods=["POST"])
def run_backtest():
    try:
        body = request.get_json()
        symbol = body["symbol"].upper()
        period = body.get("period", "2Y")
        capital = float(body.get("capital", 10000))
        sma_fast = int(body.get("sma_fast", 20))
        sma_slow = int(body.get("sma_slow", 50))
        stop_ma = int(body.get("stop_ma", 150))
        transaction_fee = float(body.get("transaction_fee", 0.1)) / 100
        avg_div_yield = float(body.get("dividend_yield", 4.5)) / 100

        p, i = PERIOD_MAP.get(period, ("2y", "1d"))
        df = yf.Ticker(symbol).history(period=p, interval=i)
        if df is None or df.empty:
            return jsonify({"error": "No history data"}), 404

        df.index = admin_engine.naive_local_index(df.index)
        df = df[["Close"]].dropna()

        years_held = (df.index[-1] - df.index[0]).days / 365.25
        if years_held <= 0: years_held = 1.0

        # Run native strategy engine[cite: 6, 7]
        df = strategy_engine.compute_signals(
            df, name=symbol, 
            sma_fast_len=sma_fast, sma_slow_len=sma_slow, stop_ma_len=stop_ma
        )
        trades, final_profit, cap_series = strategy_engine.trade_loop(
            df, starting_capital=capital, position_size=1.0, transaction_fee=transaction_fee
        )
        
        gain, divs, bah_series = strategy_engine.calculate_noalgorithm_trade(
            symbol, df, capital, average_dividend_yield=avg_div_yield, years_held=years_held
        )

        algo_volatility, algo_drawdown, algo_sharpe = strategy_engine.calculate_risk_metrics(cap_series)
        bah_volatility, bah_drawdown, bah_sharpe = strategy_engine.calculate_risk_metrics(bah_series)

        algo_return = (strategy_engine.calculate_yearly_return(cap_series.iloc[-1], capital, years_held) - 1) * 100
        bah_return = (strategy_engine.calculate_yearly_return(bah_series.iloc[-1] + divs, capital, years_held) - 1) * 100

        wins = [t for t in trades if t[2] > 0]
        win_rate = len(wins) / len(trades) * 100 if trades else 0

        stats = {
            "total_trades": len(trades),
            "win_rate": round(win_rate, 1),
            "algo_return": round(algo_return, 2),
            "algo_sharpe": round(algo_sharpe, 2),
            "algo_volatility": round(algo_volatility * 100, 2),
            "algo_drawdown": round(algo_drawdown * 100, 2),
            "bah_return": round(bah_return, 2),
            "bah_sharpe": round(bah_sharpe, 2),
            "bah_volatility": round(bah_volatility * 100, 2),
            "bah_drawdown": round(bah_drawdown * 100, 2),
            "vs_bah": round(algo_return - bah_return, 1),
        }

        buy_markers, sell_markers = _build_chart_markers(df, trades)

        def ms(col):
            return series_to_json(df[col].dropna()) if col in df.columns else {"labels": [], "values": []}

        return jsonify({
            "equity": series_to_json(cap_series),
            "bah": series_to_json(bah_series),
            "sma_fast": ms("sma_fast"),
            "sma_slow": ms("sma_slow"),
            "close": ms("Close"),
            "buy_markers": buy_markers,
            "sell_markers": sell_markers,
            "stats": stats,
            "trades": trades,
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@trading_bp.route("/api/trading/verify_admin", methods=["POST"])
def verify_admin():
    data = request.get_json() or {}
    if _token_ok(data.get("password")):
        return jsonify({"valid": True})
    return jsonify({"valid": False}), 401

@trading_bp.route("/api/trading/insider/<symbol>")
def get_insider(symbol):
    try:
        t = yf.Ticker(symbol.upper())
        transactions = admin_engine.df_to_records(t.get_insider_transactions())
        roster = admin_engine.df_to_records(t.get_insider_roster_holders())
        purchases = admin_engine.df_to_records(t.get_insider_purchases())
        return jsonify({
            "symbol": symbol.upper(),
            "transactions": transactions,
            "roster": roster,
            "purchases": purchases,
            "signal": admin_engine.derive_insider_signal(purchases, transactions),
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@trading_bp.route("/api/trading/tickers", methods=["GET", "POST"])
def manage_tickers():
    if request.method == "GET":
        content = ""
        if os.path.exists(TICKERS_FILE):
            with open(TICKERS_FILE, "r") as f: content = f.read()
        return jsonify({"content": content, "tickers": admin_engine.get_ticker_list()})

    if not _is_admin():
        return jsonify({"error": "Unauthorized admin action"}), 401

    data = request.get_json() or {}
    content = data.get("content", "")
    try:
        with open(TICKERS_FILE, "w") as f: f.write(content)
        updated = admin_engine.get_ticker_list()
        return jsonify({"message": f"Updated {TICKERS_FILE}", "count": len(updated), "tickers": updated})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@trading_bp.route("/api/trading/update_screener_data", methods=["POST"])
def update_screener_data():
    if not _is_admin():
        return jsonify({"error": "Unauthorized"}), 401

    if admin_engine.sync_status["running"]:
        return jsonify({"status": "busy", "message": "Sync currently running."}), 400

    thread = threading.Thread(target=admin_engine.run_sync_in_background)
    thread.daemon = True
    thread.start()
    return jsonify({"status": "started", "message": "Background sync started successfully on the Pi."})

@trading_bp.route("/api/trading/screen", methods=["POST"])
def screen_tickers():
    try:
        body = request.get_json() or {}
        min_gm = float(body.get("min_gm", 30))
        min_roce = float(body.get("min_roce", 15))
        min_fcf = float(body.get("min_fcf", 0.0))
        max_debt_equity = float(body.get("max_debt_equity", 0.5))
        max_pegy = float(body.get("max_pegy", 1.0))
        max_pe = float(body.get("max_pe", 20))
        min_div_yield = float(body.get("min_div_yield", 0.0))
        min_rating = int(body.get("min_rating", 4))
        min_data = int(body.get("min_data", 5))  # fewest metrics a stock must have data for
        hide_trusts = bool(body.get("hide_trusts", False))
        hide_selling = bool(body.get("hide_selling", False))  # insiders net sellers over 6 months
        min_buffett = int(body.get("min_buffett", 0))  # 0 = off
        wiggle_room = float(body.get("wiggle_room", 0))

        w_lower = 1.0 - (wiggle_room / 100.0)
        w_upper = 1.0 + (wiggle_room / 100.0)

        tickers = admin_engine.get_ticker_list()
        results = []

        for symbol in tickers:
            try:
                info_file = admin_engine.ticker_file(symbol, "info")
                if not os.path.exists(info_file): continue
                with open(info_file, "r") as f: info = json.load(f)
                is_trust = admin_engine.is_investment_trust(info)
                if hide_trusts and is_trust: continue

                fin_file = admin_engine.ticker_file(symbol, "financials")
                bs_file = admin_engine.ticker_file(symbol, "balance_sheet")
                fin_df = pd.read_csv(fin_file, index_col=0) if os.path.exists(fin_file) else None
                bs_df = pd.read_csv(bs_file, index_col=0) if os.path.exists(bs_file) else None

                m = admin_engine.compute_metrics(info, fin_df, bs_df)
                m = {k: clean(v) for k, v in m.items()}

                dy_pct = m.get("dividend_yield")  # already a normalised percentage

                # Each check is (label, value, passes). Missing data is left out of the
                # rating rather than counted as a fail, so a stock with no PEGY can still
                # score 6/6 and reach a "7 of 7" filter.
                checks = [
                    ("GM",    m["gross_margin"], lambda v: v >= min_gm * w_lower),
                    ("ROCE",  m["roce"],         lambda v: v >= min_roce * w_lower),
                    ("FCF",   m["fcf"],          lambda v: v >= min_fcf * w_lower),
                    ("D/E",   m["debt_equity"],  lambda v: v <= max_debt_equity * w_upper),
                    ("PEGY",  m["pegy"],         lambda v: v <= max_pegy * w_upper),
                    ("P/E",   m["pe"],           lambda v: 0 < v <= max_pe * w_upper),  # negative P/E = loss-making
                    ("Yield", dy_pct,            lambda v: v >= min_div_yield * w_lower),
                ]
                missing = [label for label, v, _ in checks if v is None]
                available = len(checks) - len(missing)
                if available == 0 or available < min_data: continue
                score = sum(1 for _, v, ok in checks if v is not None and ok(v))
                fails = available - score

                # Missing metrics count as passes for the minimum-rating filter
                if score + len(missing) < min_rating: continue

                insider = admin_engine.load_insider_summary(symbol)
                if hide_selling and insider == "Selling": continue

                # Buffett balance-sheet check: rules without data count as passes too
                buffett = admin_engine.cached_buffett_check(symbol)
                if min_buffett:
                    if not buffett: continue
                    if buffett["score"] + (len(buffett["rules"]) - buffett["out_of"]) < min_buffett: continue

                results.append({
                    "symbol": symbol,
                    "name": info.get("longName", symbol),
                    "rating": f"{score}/{available}",
                    "trust": is_trust,
                    # Sort key: fewest failed checks first, then most data available
                    "rating_rank": available - 10 * fails,
                    "missing": missing,
                    "gross_margin": round(m["gross_margin"], 1) if m["gross_margin"] is not None else "—",
                    "roce": round(m["roce"], 1) if m["roce"] is not None else "—",
                    "fcf": round(m["fcf"], 2) if m["fcf"] is not None else "—",
                    "debt_equity": round(m["debt_equity"], 2) if m["debt_equity"] is not None else "—",
                    "pegy": round(m["pegy"], 2) if m["pegy"] is not None else "—",
                    "pegy_est": m.get("pegy_source"),
                    "pegy_ignored": m.get("pegy_ignored"),
                    "pe_ignored": m.get("pe_ignored"),
                    "pe": round(m["pe"], 1) if m["pe"] is not None else "—",
                    "pe_est": bool(m.get("pe_estimated")),
                    "dividend_yield": round(dy_pct, 2) if dy_pct is not None else "—",
                    "margin_of_safety": round(m["margin_of_safety"], 1) if m["margin_of_safety"] is not None else "—",
                    "insider": insider,
                    **_buffett_cols(buffett),
                    **admin_engine.compute_momentum(symbol),
                })
            except Exception: continue

        results.sort(key=lambda x: x["rating_rank"], reverse=True)
        return jsonify({"results": results})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ── Admin-only: news, analyst snapshot, watchlist, sync status ──────────────

@trading_bp.route("/api/trading/admin/news/<symbol>")
def admin_news(symbol):
    if not _is_admin(): return jsonify({"error": "Unauthorized"}), 401
    try:
        return jsonify({"symbol": symbol.upper(), "news": admin_engine.get_ticker_news(symbol)})
    except Exception as e:
        # yfinance reports any failed news request as "Yahoo Finance is down", even when
        # Yahoo has only moved the endpoint; usually an outdated yfinance is the real cause.
        msg = str(e)
        if "CURRENTLY DOWN" in msg.upper():
            msg = "News request failed. Yahoo may have changed its news API; try updating yfinance (pip install -U yfinance)."
        return jsonify({"error": msg, "news": []}), 502

@trading_bp.route("/api/trading/admin/analyst/<symbol>")
def admin_analyst(symbol):
    if not _is_admin(): return jsonify({"error": "Unauthorized"}), 401
    try:
        snap = admin_engine.get_analyst_snapshot(symbol)
        return jsonify({k: clean(v) for k, v in snap.items()})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@trading_bp.route("/api/trading/admin/watchlist", methods=["GET", "POST", "DELETE"])
def admin_watchlist():
    if not _is_admin(): return jsonify({"error": "Unauthorized"}), 401
    try:
        if request.method == "POST":
            body = request.get_json() or {}
            admin_engine.add_to_watchlist(
                body.get("symbol", ""), body.get("target_price"),
                body.get("direction", "below"), body.get("note", ""),
            )
        elif request.method == "DELETE":
            admin_engine.remove_from_watchlist(request.args.get("symbol", ""))
        rows = [{k: clean(v) for k, v in r.items()} for r in admin_engine.get_watchlist_quotes()]
        return jsonify({"watchlist": rows})
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@trading_bp.route("/api/trading/admin/sync_status")
def admin_sync_status():
    if not _is_admin(): return jsonify({"error": "Unauthorized"}), 401
    return jsonify(admin_engine.get_sync_status())

@trading_bp.route("/api/trading/admin/portfolio", methods=["GET", "POST", "DELETE"])
def admin_portfolio():
    if not _is_admin(): return jsonify({"error": "Unauthorized"}), 401
    try:
        if request.method == "POST":
            b = request.get_json() or {}
            admin_engine.add_lot(b.get("symbol"), b.get("shares"), b.get("cost"), b.get("bought") or None, b.get("note", ""))
        elif request.method == "DELETE":
            admin_engine.remove_lot(request.args.get("id", ""))
        return jsonify(admin_engine.get_portfolio_view())
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    except Exception as e:
        return jsonify({"error": str(e)}), 500

def _buffett_cols(chk):
    """Screener columns for the Buffett check: "4/5", a sort key and a hover summary."""
    if not chk or not chk["out_of"]:
        return {"buffett": "—", "buffett_rank": None, "buffett_detail": ""}
    detail = "; ".join(f"{'✓' if r['pass'] else '✗'} {r['rule']}" for r in chk["rules"] if r["pass"] is not None)
    return {"buffett": f"{chk['score']}/{chk['out_of']}",
            "buffett_rank": chk["score"] - 10 * (chk["out_of"] - chk["score"]),
            "buffett_detail": f"Balance sheet {chk['date']}: {detail}"}

@trading_bp.route("/api/trading/admin/buffett/<symbol>")
def admin_buffett(symbol):
    if not _is_admin(): return jsonify({"error": "Unauthorized"}), 401
    try:
        t = yf.Ticker(symbol.upper())
        chk = admin_engine.buffett_balance_sheet_check(t.balance_sheet)
        if not chk: return jsonify({"error": "No balance sheet data"}), 404
        for r in chk["rules"]:
            r["values"] = {k: clean(v) for k, v in r["values"].items()}
        chk["currency"] = (t.info or {}).get("financialCurrency")
        return jsonify(chk)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@trading_bp.route("/api/trading/admin/portfolio/csv", methods=["GET", "POST"])
def admin_portfolio_csv():
    if not _is_admin(): return jsonify({"error": "Unauthorized"}), 401
    if request.method == "GET":
        return Response(admin_engine.portfolio_to_csv(), mimetype="text/csv",
                        headers={"Content-Disposition": "attachment; filename=portfolio.csv"})
    b = request.get_json() or {}
    text = b.get("csv") or ""
    if len(text) > 1_000_000:
        return jsonify({"error": "File too large (1 MB max)"}), 400
    try:
        result = admin_engine.import_portfolio_csv(text, replace=bool(b.get("replace")))
        return jsonify({**result, **admin_engine.get_portfolio_view()})
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@trading_bp.route("/api/trading/admin/earnings")
def admin_earnings():
    if not _is_admin(): return jsonify({"error": "Unauthorized"}), 401
    try:
        rows = [{k: clean(v) for k, v in r.items()} for r in admin_engine.get_earnings_calendar()]
        return jsonify({"earnings": rows})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@trading_bp.route("/api/trading/admin/alerts/check", methods=["POST"])
def admin_check_alerts():
    if not _is_admin(): return jsonify({"error": "Unauthorized"}), 401
    try:
        if (request.get_json() or {}).get("test"):
            admin_engine.send_push("Test alert", "Watchlist notifications are working.", tags="white_check_mark")
            return jsonify({"message": "Test notification sent"})
        newly = admin_engine.check_watchlist_alerts()
        return jsonify({"message": f"{len(newly)} new alert(s)" + ("" if admin_engine.NTFY_TOPIC else " (NTFY_TOPIC not set, nothing pushed)")})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@trading_bp.route("/api/trading/admin/presets", methods=["GET", "POST", "DELETE"])
def admin_presets():
    if not _is_admin(): return jsonify({"error": "Unauthorized"}), 401
    try:
        if request.method == "POST":
            b = request.get_json() or {}
            return jsonify({"presets": admin_engine.save_preset(b.get("name"), b.get("filters"))})
        if request.method == "DELETE":
            return jsonify({"presets": admin_engine.delete_preset(request.args.get("name", ""))})
        return jsonify({"presets": admin_engine.load_presets()})
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
