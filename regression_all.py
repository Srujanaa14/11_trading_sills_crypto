"""Regression backtest across all 6 symbols for 2 years using the hybrid strategy."""
import sys, os
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import hybrid_bt as h
from data.binance import BinanceClient

SYMBOLS = ["BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT", "DOGEUSDT", "NEARUSDT"]
DAYS = 730

client = BinanceClient(testnet=False)
rows = []

for sym in SYMBOLS:
    print(f"\n=== {sym} ===")
    try:
        df = client.get_klines_full_history(sym, "1h", days=DAYS)
        print(f"  Fetched {len(df)} bars from {df.index[0]} to {df.index[-1]}")
    except Exception as e:
        print(f"  Data fetch failed: {e}; skipping")
        continue

    df_ind = h.indicators2(df)

    r = h.backtest2(
        df_ind,
        cap=10000.0,
        lev=10.0,
        util=0.5,
        grid_risk=0.005,
        trend_risk=0.01,
        use_grid=False,        # grid disabled — trend-only is the profitable module
        use_trend=True,
        entry_mode="pullback",
        sl_atr=1.3,            # tighter stop vs default 2.5
        pull=0.35,             # deeper pullback vs default 0.15
        run_min=1.0,           # stronger trend confirmation vs default 0.8
        tp2_R=3.0,             # closer TP2 vs default 4.0
        trend_cooldown=12,     # fewer trades vs default 6
        early_exit=True,       # flatten grid on regime change (grid off anyway)
        er_lo=0.08,            # higher ranging threshold vs default 0.05
        adx_threshold=25.0,    # ADX filter skips choppy regimes
    )

    rows.append(dict(
        symbol=sym,
        final=round(r["final"], 2),
        ret_pct=round(r["ret"] * 100, 2),
        max_dd_pct=round(r["max_dd"] * 100, 2),
        bh_pct=round(r["bh"] * 100, 2),
        fees=round(r["fees"], 2),
        grid_pnl=round(r["grid_pnl"], 2),
        grid_rt=r["grid_rt"],
        grid_stops=r["grid_stops"],
        trend_pnl=round(r["trend_pnl"], 2),
        trend_trades=r["trend_trades"],
        trend_wins=r["trend_wins"],
        trend_stopouts=r["trend_stops"],
        trend_winrate=round(r["trend_winrate"] * 100, 1) if pd.notna(r["trend_winrate"]) else None,
        liquidated=r["liq"],
        bars=len(df),
    ))
    print(f"  Final: ${r['final']:,.2f}  Return: {r['ret']*100:.2f}%  MaxDD: {r['max_dd']*100:.2f}%  Buy&Hold: {r['bh']*100:.2f}%")
    print(f"  Grid: PnL ${r['grid_pnl']:,.2f}, RT {r['grid_rt']}, Stops {r['grid_stops']}")
    print(f"  Trend: PnL ${r['trend_pnl']:,.2f}, Trades {r['trend_trades']}, Wins {r['trend_wins']}, WR {r.get('trend_winrate', 0)*100:.1f}%")

out = pd.DataFrame(rows)
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 30)
print("\n" + "=" * 140)
print("REGRESSION SUMMARY — HYBRID STRATEGY (2 years, 1h, $10k cap, 10x lev)")
print("=" * 140)
print(out.to_string(index=False))
out.to_csv("regression_all.csv", index=False)
print(f"\nSaved to regression_all.csv")
total_return = out["ret_pct"].mean() if len(rows) else 0
profitable = sum(1 for r in rows if r["ret_pct"] > 0)
print(f"Profitable symbols: {profitable}/{len(rows)}")
print(f"Mean return: {total_return:.2f}%")
