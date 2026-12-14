# Experimental Sweep-Pullback V2

Review-only signal core, not enabled in main.py or app.py. Existing grid and hybrid strategies are unchanged.

Rules: completed UTC 15m candles; previous complete UTC day high/low; breakout close beyond 0.1 ATR; relative volume 1.5 versus preceding 20 bars; completed 4h EMA50 direction and slope; subsequent retest within 0.25 ATR and directional close; expire after 16 bars or UTC day change; stop beyond retest extreme plus 0.2 ATR; target 2R; planned risk 0.5%. ATR is a simple 14-bar true-range average excluding current bar. Volume and trend gates can be disabled independently for ablation.

Run: python -m unittest test_sweep_pullback_v2 -v

Integration pending: shared dashboard/backtest and engine adapter, completed candle ingestion, next-bar execution with fill-based sizing and target, portfolio risk and leverage caps, fees/funding/slippage, duplicate/open-position protection, historical walk-forward and out-of-sample tests. No live execution or profitability claim. Do not enable alongside existing trend strategy without exposure controls. Review tests and parameter choices before integration.
