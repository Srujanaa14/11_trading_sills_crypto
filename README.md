# Futures Algo Bot (Flask + React)
    pip install -r requirements.txt
    python app.py        # open http://localhost:5000
Models: Gated Grid, PDH/PDL Sweep-Pullback. Backtest uses Binance USDT-M 1h candles (falls back to SYNTHETIC data if unreachable, and says so).
Live tab = TradingView chart + signals/grid plan per pair (paper/signal only; no orders are placed).
Edit SYMBOLS in app.py to change pairs. Real order placement is NOT implemented - add ccxt calls yourself, testnet first.
