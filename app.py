"""Flask server: backtest + live (paper/signal) view for two models on Binance USDT-M futures."""
import time, threading, requests, numpy as np, pandas as pd
from flask import Flask, jsonify, request, send_from_directory
import grid_bt as g, hybrid_bt as h

SYMBOLS = ["BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT", "DOGEUSDT", "NEARUSDT"]  # add your 7th pair here
MODELS = {"grid": "Gated Grid", "trend": "PDH/PDL Sweep-Pullback"}
app = Flask(__name__, static_folder="static")
CACHE, LIVE, BOT = {}, {}, {"running": False, "mode": "paper"}

def clean(o):
    if isinstance(o, dict): return {k: clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [clean(v) for v in o]
    if isinstance(o, (np.bool_, bool)): return bool(o)
    if isinstance(o, (np.integer,)): return int(o)
    if isinstance(o, (float, np.floating)): return None if not np.isfinite(o) else float(o)
    return o

def klines(sym, hours):
    """1h candles from Binance USDT-M futures (public). Falls back to SYNTHETIC data if unreachable."""
    key = (sym, hours)
    if key in CACHE and time.time() - CACHE[key][0] < 300: return CACHE[key][1].copy(), CACHE[key][2]
    try:
        end, out, need = int(time.time() * 1000), [], hours + 30
        while need > 0:
            r = requests.get("https://fapi.binance.com/fapi/v1/klines", timeout=6,
                             params=dict(symbol=sym, interval="1h", limit=min(1500, need), endTime=end))
            r.raise_for_status(); k = r.json()
            if not k: break
            out = k + out; end = k[0][0] - 1; need -= len(k)
        df = pd.DataFrame(out).iloc[:, :5]; df.columns = ["t", "open", "high", "low", "close"]
        df = df.astype(float)
        df = df.iloc[int(np.argmax(((df.t // 3600000) % 24).values == 0)):].reset_index(drop=True)  # align to UTC day
        syn = False
    except Exception:
        d = g.gen_prices("mixed", sum(map(ord, sym)), max(hours, 700) / 8760)
        df = d[["open", "high", "low", "close"]].copy(); syn = True
    CACHE[key] = (time.time(), df, syn)
    return df.copy(), syn

@app.get("/")
def index(): return send_from_directory("static", "index.html")

@app.get("/api/meta")
def meta(): return jsonify(symbols=SYMBOLS, models=MODELS)

@app.post("/api/backtest")
def backtest():
    p = request.get_json(force=True)
    sym, model, yrs = p.get("symbol", "BTCUSDT"), p.get("model", "grid"), float(p.get("years", 1))
    df, syn = klines(sym, int(yrs * 8760)); d = h.indicators2(df)
    risk = float(p.get("risk", 0.02))
    r = h.backtest2(d, cap=float(p.get("capital", 10000)), lev=float(p.get("leverage", 10)),
                    grid_risk=risk, trend_risk=risk / 2, use_grid=(model == "grid"), use_trend=(model == "trend"))
    keys = ["final", "ret", "max_dd", "fees", "grid_pnl", "trend_pnl", "grid_rt", "grid_stops",
            "trend_trades", "trend_stops", "liq", "bh", "equity"]
    return jsonify(clean(dict({k: r[k] for k in keys}, symbol=sym, model=MODELS[model], synthetic=syn, bars=len(df))))

def live_state(sym):
    df, syn = klines(sym, 700); d = h.indicators2(df)
    reg = int(h.regime_series(d)[-1]); a, c = float(d.atr.iloc[-1]), float(d.close.iloc[-1])
    pdh, pdl, hi, lo = float(d.pdh.iloc[-1]), float(d.pdl.iloc[-1]), float(d.high.iloc[-1]), float(d.low.iloc[-1])
    W = 6 * a; n = next((k for k in range(8, 4, -1) if 2 * W / k / c >= 0.0025), None); plan = None
    if n:
        s = 2 * W / n; b = max(a, .5 * s)
        plan = dict(levels=n, spacing=s, low=c - W, high=c + W, stop_lo=c - W - b, stop_hi=c + W + b)
    sig = "No trend: trend model idle"
    if reg in (1, -1):
        lvl = pdh if reg == 1 else pdl
        swept = (hi > lvl + .1 * a) if reg == 1 else (lo < lvl - .1 * a)
        sig = (f"Level swept - wait pullback to {lvl + reg * .15 * a:.4f}, SL {lvl - reg * 2.5 * a:.4f}"
               if swept else f"Trend {'UP' if reg == 1 else 'DOWN'}: waiting for {'PDH' if reg == 1 else 'PDL'} {lvl:.4f} sweep")
    return clean(dict(symbol=sym, price=c, regime={0: "RANGE", 1: "UP", -1: "DOWN", 2: "NEUTRAL"}[reg], atr=a,
                      pdh=pdh, pdl=pdl, grid_gate=(reg == 0 and plan is not None), plan=plan, trend_signal=sig,
                      synthetic=syn, updated=time.strftime("%H:%M:%S")))

def loop():
    while BOT["running"]:
        for s in SYMBOLS:
            try: LIVE[s] = live_state(s)
            except Exception as e: LIVE[s] = dict(symbol=s, error=str(e))
        time.sleep(60)

@app.get("/api/live")
def live():
    if not LIVE:
        for s in SYMBOLS:
            try: LIVE[s] = live_state(s)
            except Exception as e: LIVE[s] = dict(symbol=s, error=str(e))
    return jsonify(bot=BOT, states=list(LIVE.values()))

@app.post("/api/bot")
def bot():
    on = bool(request.get_json(force=True).get("running"))
    if on and not BOT["running"]:
        BOT["running"] = True; threading.Thread(target=loop, daemon=True).start()
    elif not on: BOT["running"] = False
    return jsonify(BOT)

# NOTE: live mode is PAPER/SIGNAL only. To trade for real, add ccxt/Binance order calls where the
# plan and signals are produced (live_state) - with API keys in env vars, testnet first.
if __name__ == "__main__":
    import os
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=False)
