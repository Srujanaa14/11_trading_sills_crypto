"""Backtest both models and print one table.  Usage: python run_all.py [years] [PAIR]   e.g. python run_all.py 1 BTCUSDT"""
import sys, pandas as pd
import app as A, hybrid_bt as h
years = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
pairs = [sys.argv[2].upper()] if len(sys.argv) > 2 else A.SYMBOLS
rows = []
for sym in pairs:
    df, syn = A.klines(sym, int(years * 8760)); d = h.indicators2(df)
    for key, name in A.MODELS.items():
        r = h.backtest2(d, use_grid=(key == "grid"), use_trend=(key == "trend"))
        rows.append(dict(pair=sym, model=name, data="SYNTHETIC" if syn else "real", return_pct=round(r["ret"] * 100, 1),
                         profit_usd=round(r["final"] - 10000), max_dd_pct=round(r["max_dd"] * 100, 1),
                         buy_hold_pct=round(r["bh"] * 100, 1), trades=r["grid_rt"] + r["trend_trades"], stops=r["grid_stops"] + r["trend_stops"]))
out = pd.DataFrame(rows); pd.set_option("display.width", 200)
print(out.to_string(index=False)); out.to_csv("backtest_all.csv", index=False)
if (out.data == "SYNTHETIC").any(): print("\nWARNING: Binance was unreachable; SYNTHETIC rows are NOT real results.")
