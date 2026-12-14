"""Flask server: backtest + live (paper/signal) view for two models on Binance USDT-M futures."""
import os, time, threading, json, requests
from pathlib import Path
from flask import Flask, jsonify, request, send_from_directory
import grid_bt as g, hybrid_bt as h
import numpy as np, pandas as pd

from skills.position_manager import PositionManager
from skills.strategy_hybrid_v2 import HybridV2Config, run_hybrid_v2_backtest

# ---------------------------------------------------------------------------
# Universe: load top-50 tradeable symbols from universe.json instead of a
# hardcoded list. Falls back to a small default if the file is missing.
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent
UNIVERSE_PATH = PROJECT_ROOT / "trader" / "universe.json"


def load_tradeable_symbols():
    """Return the list of tradeable symbols from universe.json."""
    try:
        with open(UNIVERSE_PATH) as f:
            data = json.load(f)
        tradeable = data.get("tradeable", [])
        if tradeable:
            return tradeable
    except Exception as exc:
        app.logger.warning("Could not load universe.json (%s); using fallback symbols", exc)
    # Fallback small default universe (kept minimal, leverage locked at 10x)
    return ["BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT", "DOGEUSDT", "NEARUSDT"]


SYMBOLS = load_tradeable_symbols()
MODELS = {"grid": "Gated Grid", "trend": "PDH/PDL Sweep-Pullback"}
LEVERAGE = 10.0  # locked at 10x per standing constraint

app = Flask(__name__, static_folder="static")
CACHE, LIVE, BOT = {}, {}, {"running": False, "mode": "paper"}

# PositionManager shared across endpoints so the dashboard reflects real
# paper-trading positions (same instance the bot engine would use).
position_manager = PositionManager()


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


# ---------------------------------------------------------------------------
# Metadata
# ---------------------------------------------------------------------------
@app.get("/")
def index(): return send_from_directory("static", "index.html")

@app.get("/api/meta")
def meta(): return jsonify(symbols=SYMBOLS, models=MODELS, leverage=LEVERAGE, universe_count=len(SYMBOLS))


# ---------------------------------------------------------------------------
# Position helper — connects dashboard to actual paper-trading positions
# from PositionManager (strategy-specific P&L, fees, funding).
# ---------------------------------------------------------------------------
def _position_record(p):
    return {
        "symbol": p.symbol,
        "side": p.side,
        "size": p.size,
        "entry_price": p.entry_price,
        "strategy": p.strategy,
        "position_id": p.position_id,
        "stop_loss": p.stop_loss,
        "take_profit": p.take_profit,
        "unrealized_pnl": p.unrealized_pnl,
        "realized_pnl": p.realized_pnl,
        "fees_paid": p.fees_paid,
        "funding_paid": p.funding_paid,
        "entry_time": p.entry_time,
        "last_update": p.last_update,
        "reserved_margin": p.reserved_margin,
    }


def _positions_for_symbol(sym):
    """Return open paper-trading positions for a symbol from PositionManager."""
    try:
        positions = position_manager.get_positions_by_symbol(sym)
    except Exception as exc:
        app.logger.warning("PositionManager lookup failed for %s: %s", sym, exc)
        return []
    out = []
    for p in positions:
        if getattr(p, "status", None) not in ("OPEN", "OPENING"):
            continue
        out.append(_position_record(p))
    return out


@app.get("/api/positions")
def positions():
    """All open paper-trading positions (strategy-specific P&L, fees, funding)."""
    try:
        all_positions = position_manager.get_all_positions()
    except Exception as exc:
        app.logger.warning("PositionManager get_all_positions failed: %s", exc)
        return jsonify({"positions": [], "count": 0, "error": str(exc)})

    out = []
    total_unrealized = 0.0
    total_realized = 0.0
    total_fees = 0.0
    total_funding = 0.0
    for p in all_positions:
        if getattr(p, "status", None) not in ("OPEN", "OPENING"):
            continue
        rec = _position_record(p)
        out.append(rec)
        total_unrealized += p.unrealized_pnl or 0.0
        total_realized += p.realized_pnl or 0.0
        total_fees += p.fees_paid or 0.0
        total_funding += p.funding_paid or 0.0

    return jsonify({
        "positions": out,
        "count": len(out),
        "aggregates": {
            "total_unrealized_pnl": round(total_unrealized, 4),
            "total_realized_pnl": round(total_realized, 4),
            "total_fees_paid": round(total_fees, 4),
            "total_funding_paid": round(total_funding, 4),
        },
    })


# ---------------------------------------------------------------------------
# Live state — connects /api/live to PositionManager so the dashboard shows
# actual paper-trading positions alongside signals.
# ---------------------------------------------------------------------------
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
                      synthetic=syn, updated=time.strftime("%H:%M:%S"),
                      positions=_positions_for_symbol(sym)))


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


@app.get("/api/bot")
def bot_status():
    return jsonify(BOT)


# ---------------------------------------------------------------------------
# Backtest — unified HybridV2Config parameters + Sweep-Pullback V2
# improvements, with fees/funding/strategy-specific P&L in the response.
# ---------------------------------------------------------------------------
@app.post("/api/backtest")
def backtest():
    p = request.get_json(force=True)
    sym = p.get("symbol", "BTCUSDT")
    model = p.get("model", "grid")
    yrs = float(p.get("years", 1))
    risk = float(p.get("risk", 0.02))
    capital = float(p.get("capital", 10000))
    leverage = float(p.get("leverage", LEVERAGE))

    # Leverage locked at 10x — never allow the dashboard to request higher.
    if leverage > LEVERAGE:
        leverage = LEVERAGE

    df, syn = klines(sym, int(yrs * 8760)); d = h.indicators2(df)
    use_grid = (model == "grid")
    use_trend = (model == "trend")

    # --- Unified HybridV2Config-aligned parameters (Sweep-Pullback V2) ---
    # These mirror skills/strategy_hybrid_v2.HybridV2Config so the dashboard
    # backtest and the live engine use identical parameters.
    cfg = HybridV2Config(
        starting_capital=capital,
        max_leverage=leverage,
        utilization=0.5,
        vol_target_annual=0.15,
        grid_vol_fraction=0.5,
        trend_vol_fraction=0.3,
        max_portfolio_risk=0.06,
        er_lo=0.05,
        er_hi=0.16,
        ema_trend=200,
        adx_threshold=25.0,
        grid_atr_mult=6.0,
        grid_n_min=5,
        grid_n_max=8,
        grid_cooldown_hours=48,
        trend_sweep_atr=0.1,
        trend_run_min_atr=0.8,
        trend_pullback_atr=0.35,   # Sweep-Pullback V2: deeper pullback
        trend_sl_atr=1.3,          # Sweep-Pullback V2: tighter stop
        trend_tp2_R=3.0,           # Sweep-Pullback V2: 3R take-profit
        trend_volume_confirm=True,
        trend_volume_mult=1.5,     # Sweep-Pullback V2: 1.5x volume confirmation
        max_symbols=7,
        maker_fee=0.0002,
        taker_fee=0.0005,
        slippage=0.0002,
        funding_rate=0.0001,
        mmr=0.005,
    )

    try:
        r = h.backtest2(d, cap=capital, lev=leverage, util=0.5,
                        grid_risk=risk, trend_risk=risk / 2,
                        use_grid=use_grid, use_trend=use_trend,
                        entry_mode="pullback",
                        sl_atr=cfg.trend_sl_atr,
                        tp2_R=cfg.trend_tp2_R,
                        adx_threshold=cfg.adx_threshold,
                        sweep=cfg.trend_sweep_atr,
                        pull=cfg.trend_pullback_atr,
                        run_min=cfg.trend_run_min_atr,
                        nmin=cfg.grid_n_min,
                        nmax=cfg.grid_n_max,
                        maker=cfg.maker_fee,
                        taker=cfg.taker_fee,
                        slip=cfg.slippage,
                        funding=cfg.funding_rate,
                        mmr=cfg.mmr,
                        grid_cooldown=cfg.grid_cooldown_hours,
                        trend_cooldown=cfg.trend_cooldown_hours)
    except TypeError:
        # Older backtest2 signature — fall back to the strategy-native runner.
        r = run_hybrid_v2_backtest(d, cfg, sym)

    keys = ["final", "ret", "max_dd", "fees", "grid_pnl", "trend_pnl", "grid_rt", "grid_stops",
            "trend_trades", "trend_stops", "liq", "bh", "equity"]
    result = clean(dict({k: r[k] for k in keys}, symbol=sym, model=MODELS[model], synthetic=syn, bars=len(df)))

    # Promote fees/funding/strategy P&L to prominent KPI fields for the dashboard.
    result["funding_paid"] = round(float(r.get("funding_paid", 0.0)), 2)
    result["grid_pnl"] = round(float(result.get("grid_pnl", 0.0)), 2)
    result["trend_pnl"] = round(float(result.get("trend_pnl", 0.0)), 2)
    result["fees"] = round(float(result.get("fees", 0.0)), 2)
    result["final"] = round(float(result.get("final", capital)), 2)
    result["ret"] = round(float(result.get("ret", 0.0)) * 100, 2)
    result["max_dd"] = round(float(result.get("max_dd", 0.0)) * 100, 2)
    result["bh"] = round(float(result.get("bh", 0.0)) * 100, 2)
    result["trend_winrate"] = round(float(r.get("trend_winrate", 0.0)) * 100, 1)
    result["regime_exits"] = int(r.get("regime_exits", 0))
    result["time_grid"] = round(float(r.get("time_grid", 0.0)), 1)
    result["time_trend"] = round(float(r.get("time_trend", 0.0)), 1)
    return jsonify(result)


# NOTE: live mode is PAPER/SIGNAL only. To trade for real, add ccxt/Binance order calls where the
# plan and signals are produced (live_state) - with API keys in env vars ALGOBOT_BROKER_API_KEY /
# ALGOBOT_BROKER_API_SECRET, testnet first. config.yaml with real keys must never be committed.
if __name__ == "__main__":
    import os
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=False)
