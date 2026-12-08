#!/usr/bin/env python
"""
Run 2-year BTC/USDT backtest using the hybrid strategy (grid + trend-pullback).
Fetches real data from Binance and runs the hybrid_bt.py backtest.
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd
import numpy as np
import hybrid_bt as h
from data.binance import BinanceClient


def main():
    print("=" * 60)
    print("BTC/USDT 2-Year Backtest - Hybrid Strategy")
    print("=" * 60)

    # Initialize Binance client (public data only, no API keys needed)
    client = BinanceClient(testnet=False)

    print("\n[1/3] Fetching 2 years of BTCUSDT 1h data from Binance...")
    print("      This may take 30-60 seconds due to API rate limits...")

    try:
        # Fetch 730 days (2 years) of hourly data
        df = client.get_klines_full_history("BTCUSDT", "1h", days=730)
        print(f"      Fetched {len(df)} bars from {df.index[0]} to {df.index[-1]}")

        # Save to CSV for reference
        df.to_csv("btcusdt_2y_1h.csv")
        print("      Saved to btcusdt_2y_1h.csv")

    except Exception as e:
        print(f"      Error fetching data: {e}")
        print("      Falling back to synthetic data for demonstration...")
        df = h.gen_prices("mixed", 42, 2.0)  # Using grid_bt's generator
        df = df[["open", "high", "low", "close"]].astype(float).reset_index(drop=True)

    print("\n[2/3] Computing indicators and running hybrid backtest...")

    # Compute indicators (ATR, ER, EMA, PDH/PDL)
    df_ind = h.indicators2(df)

    # Run backtest with default parameters
    # Using the hybrid strategy: grid in ranging, trend-pullback in trending
    result = h.backtest2(
        df_ind,
        cap=10000.0,       # Starting capital
        lev=10.0,          # Leverage
        util=0.5,          # Utilization
        grid_risk=0.02,    # 2% risk per grid deployment
        trend_risk=0.01,   # 1% risk per trend trade
        use_grid=True,     # Enable grid module
        use_trend=True,    # Enable trend module
        entry_mode="pullback",  # Pullback entry mode
    )

    print("\n[3/3] Results:")
    print("-" * 60)
    print(f"Final Equity:     ${result['final']:,.2f}")
    print(f"Total Return:     {result['ret']*100:.2f}%")
    print(f"Max Drawdown:     {result['max_dd']*100:.2f}%")
    print(f"Buy & Hold:       {result['bh']*100:.2f}%")
    print(f"Total Fees:       ${result['fees']:,.2f}")
    print(f"Liquidated:       {result['liq']}")
    print()
    print("Grid Module:")
    print(f"  PnL:            ${result['grid_pnl']:,.2f}")
    print(f"  Round Trips:    {result['grid_rt']}")
    print(f"  Stop-outs:      {result['grid_stops']}")
    print(f"  Regime Exits:   {result.get('regime_exits', 0)}")
    print()
    print("Trend Module:")
    print(f"  PnL:            ${result['trend_pnl']:,.2f}")
    print(f"  Trades:         {result['trend_trades']}")
    print(f"  Wins:           {result['trend_wins']}")
    print(f"  Stop-outs:      {result['trend_stops']}")
    print(f"  Win Rate:       {result.get('trend_winrate', 0)*100:.1f}%")
    print()
    print("Time Allocation:")
    print(f"  In Grid:        {result.get('time_grid', 0)*100:.1f}%")
    print(f"  In Trend:       {result.get('time_trend', 0)*100:.1f}%")

    # Save equity curve
    equity_df = pd.DataFrame({
        "equity": result["equity"]
    })
    equity_df.to_csv("btcusdt_2y_equity.csv")
    print("\nEquity curve saved to btcusdt_2y_equity.csv")

    print("\n" + "=" * 60)
    print("Backtest complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()