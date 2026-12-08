# Hybrid Crypto Futures Trading Bot - Design Document

## Overview
Combine **algobot2** (crypto-native regime-aware grid+trend engine) with **day-trader-skill** (11 modular skills for US equities) to create a best-in-class crypto futures bot for all Binance USDT-M pairs.

---

## Architecture Mapping: 11 Skills → Crypto Futures

| Skill | US Equities (Current) | Crypto Futures (Target) | Status |
|-------|----------------------|------------------------|--------|
| **Scanner** | Yahoo 5m bars, Nasdaq universe, ORB/flags/oversold | Binance 1h/4h klines, all USDT-M pairs, regime-gated setups | 🔄 Adapt |
| **News** | SEC EDGAR, Yahoo headlines, 8-K filings | Crypto news APIs (CryptoPanic, CoinDesk), funding rate alerts, Binance announcements | 🔄 Adapt |
| **Entry** | 5m bars, ORB/level triggers, NYSE session | 1h/4h bars, regime-aware triggers, 24/7 sessions | 🔄 Adapt |
| **Exit** | OR-mid/ATR stops, R-targets, flat-by 15:55 ET | ATR-based stops, R-targets, funding-aware exits, no flat-by (24/7) | 🔄 Adapt |
| **Time Machine** | 10k Monte Carlo + 60-day historical replay | 10k Monte Carlo + historical replay on 1h/4h crypto data | 🔄 Adapt |
| **Risk** | PDT, cash buffer, position %, max loss/trade/day | Futures margin math, leverage caps, funding costs, liquidation buffer | 🔄 Adapt |
| **Budget** | Share sizing from $ risk | Contract sizing from $ risk + leverage | 🔄 Adapt |
| **Broker** | Alpaca paper/live, bracket orders | Binance testnet/live, USDT-M futures orders | 🔄 New |
| **Alerts** | Stop/target/flat-by alerts | Stop/target/funding/liquidation alerts | 🔄 Adapt |
| **Analyst** | SEC XBRL earnings facts | On-chain metrics, funding history, open interest | 🔄 New |
| **Pelosi** | House Clerk PTR disclosures | Whale tracking, large wallet movements | 🔄 New |

---

## Core Integration Points

### 1. Unified Data Layer (`data/`)
```
data/
├── binance.py          # REST + WebSocket for klines, funding, OI, tickers
├── symbols.py          # All liquid USDT-M pairs (auto-discovery)
├── cache.py            # Redis/file cache with TTL
└── regime.py           # Kaufman ER + EMA regime detection (from algobot2)
```

### 2. Regime-Aware Pipeline
```
Scanner (regime-filtered) 
    → News (crypto-specific)
    → Entry (regime-gated: grid entries in RANGE, trend entries in TREND)
    → Exit (ATR-based, funding-aware)
    → Time Machine (crypto Monte Carlo)
    → Budget (futures contract sizing)
    → Risk (futures margin + leverage rules)
    → Broker (Binance USDT-M)
```

### 3. Execution Engine (from algobot2)
- **RANGE regime** → Dynamic Neutral Grid (centered on close, half-width = ATR_mult × ATR(14))
- **TREND regime** → PDH/PDL Sweep-Pullback (break → run → pullback entry → 1R/4R targets)
- **NEUTRAL regime** → No new entries, manage existing

---

## Implementation Phases

### Phase 1: Foundation (Week 1)
- [ ] Unified Binance data layer with all USDT-M pairs
- [ ] Symbol universe auto-discovery (volume/liquidity filters)
- [ ] Regime detection module (ER96 + EMA20/50 with hysteresis)
- [ ] Configuration system (YAML + env vars)

### Phase 2: Core Skills Adaptation (Week 2)
- [ ] Scanner: 1h/4h regime-gated setups (breakout, flag, oversold)
- [ ] News: CryptoPanic + Binance announcements + funding alerts
- [ ] Entry: Regime-aware triggers (grid levels / trend pullbacks)
- [ ] Exit: ATR stops, R-targets, funding-aware TP/SL

### Phase 3: Risk & Execution (Week 3)
- [ ] Risk: Futures margin math, leverage caps, liquidation buffer
- [ ] Budget: Contract sizing with leverage
- [ ] Broker: Binance testnet/live, order management
- [ ] Alerts: Stop, target, funding, liquidation warnings

### Phase 4: Analytics & Backtesting (Week 4)
- [ ] Time Machine: Crypto Monte Carlo + historical replay
- [ ] Analyst: On-chain metrics, funding history, OI analysis
- [ ] Unified backtester (extends hybrid_bt.py)
- [ ] Flask dashboard + live signals

### Phase 5: Production Hardening
- [ ] WebSocket live data
- [ ] Position reconciliation
- [ ] Failover / error handling
- [ ] Logging / monitoring

---

## Key Technical Decisions

| Decision | Choice | Rationale |
|----------|--------|-----------|
| **Timeframes** | 1h primary, 4h confirmation | Matches algobot2, Binance 1h klines are reliable |
| **Regime** | ER96 ≤ 0.05 = RANGE, ER96 ≥ 0.12 + EMA dir = TREND | Proven in algobot2, 3-bar confirmation |
| **Data Source** | Binance fapi REST + WS | Official, free, high rate limits |
| **Universe** | Top 50 USDT-M by 24h volume | Liquidity, funding rate availability |
| **Session** | 24/7, UTC-aligned | Crypto futures trade continuously |
| **Funding** | Every 8h (00:00, 08:00, 16:00 UTC) | Built into PnL, affects grid/trend sizing |
| **Leverage** | Configurable, default 10x, max 20x | Binance supports up to 125x but risk-managed |
| **Paper Trading** | Binance testnet + local simulation | Testnet for API, local for backtest |

---

## File Structure (Target)

```
algo-bot/
├── config.yaml                 # Unified config
├── requirements.txt
├── data/
│   ├── __init__.py
│   ├── binance.py              # Binance REST/WS client
│   ├── symbols.py              # Universe management
│   ├── cache.py                # Caching layer
│   └── regime.py               # Regime detection
├── skills/
│   ├── __init__.py
│   ├── scanner.py              # Regime-gated scanner
│   ├── news.py                 # Crypto news monitor
│   ├── entry.py                # Regime-aware entry timer
│   ├── exit.py                 # Funding-aware exit planner
│   ├── timemachine.py          # Crypto Monte Carlo replay
│   ├── risk.py                 # Futures risk manager
│   ├── budget.py               # Contract sizing
│   ├── broker.py               # Binance order executor
│   ├── alerts.py               # Price/funding/liq alerts
│   ├── analyst.py              # On-chain / funding analyst
│   └── whale.py                # Large wallet tracker
├── engine/
│   ├── __init__.py
│   ├── grid.py                 # Dynamic neutral grid (from grid_bt.py)
│   ├── trend.py                # PDH/PDL sweep-pullback (from hybrid_bt.py)
│   └── hybrid.py               # Combined engine (from hybrid_bt.py)
├── backtest/
│   ├── __init__.py
│   ├── runner.py               # Unified backtest runner
│   └── reporter.py             # Results analysis
├── server/
│   ├── __init__.py
│   ├── app.py                  # Flask server (extends existing)
│   ├── api.py                  # REST endpoints
│   └── ws.py                   # WebSocket for live updates
├── cli/
│   ├── __init__.py
│   └── main.py                 # CLI entry point
├── trader/                     # Runtime state (created at runtime)
│   ├── config.json
│   ├── universe.json
│   ├── watchlist.json
│   ├── entry.json
│   ├── plan.json
│   ├── orders.json
│   ├── portfolio.json
│   ├── prices.json
│   └── state/
│       ├── broker.json
│       └── risk.json
└── tests/
    ├── fixtures/
    └── test_*.py
```

---

## Configuration Schema (config.yaml)

```yaml
# Unified configuration for hybrid crypto futures bot

# --- Exchange ---
exchange:
  name: "binance"
  market: "futures"          # USDT-M futures
  testnet: true
  api_key: ${BINANCE_API_KEY}
  api_secret: ${BINANCE_API_SECRET}

# --- Universe ---
universe:
  quote: "USDT"
  min_24h_volume_usd: 50000000   # $50M minimum
  max_pairs: 50
  auto_refresh_hours: 24

# --- Data ---
data:
  primary_timeframe: "1h"
  confirm_timeframe: "4h"
  lookback_days: 730           # 2 years for backtest
  cache_ttl_seconds: 300
  funding_interval_hours: 8

# --- Regime Detection ---
regime:
  er_window: 96                # ER(96) = 4 days on 1h
  er_low: 0.05                 # RANGE threshold
  er_high: 0.12                # TREND threshold
  confirm_bars: 3              # Hysteresis
  ema_fast: 20
  ema_slow: 50

# --- Grid Module (RANGE regime) ---
grid:
  atr_mult: 6.0
  atr_period: 14
  n_levels_min: 5
  n_levels_max: 8
  min_spacing_pct: 0.0025      # 0.25%
  risk_pct: 0.02               # 2% equity per grid cycle
  max_leverage: 10
  leverage_util: 0.5           # 50% of max leverage
  cooldown_hours: 12
  max_age_hours: 72
  drift_frac: 0.4
  maker_fee: 0.0002
  taker_fee: 0.0005
  slippage: 0.0002
  funding_rate: 0.0001         # 0.01% per 8h estimate
  mmr: 0.005                   # Maintenance margin ratio

# --- Trend Module (TREND regime) ---
trend:
  sweep_atr: 0.1               # Sweep = level + 0.1*ATR
  run_min_atr: 0.8             # Run = 0.8*ATR beyond level
  pull_atr: 0.15               # Pullback entry = level + 0.15*ATR
  sl_atr: 2.5                  # Stop = level - 2.5*ATR
  tp1_r: 1.0                   # TP1 = 1R (50% then BE)
  tp2_r: 4.0                   # TP2 = 4R
  setup_expiry_hours: 24
  cooldown_hours: 6
  time_stop_hours: 120
  risk_pct: 0.01               # 1% equity per trend trade
  entry_mode: "pullback"       # "pullback" or "market"

# --- Risk Management ---
risk:
  max_position_pct: 75         # Max 75% of equity in one position
  max_order_usd: 10000
  min_order_usd: 10
  max_loss_per_trade_usd: 100
  max_daily_loss_usd: 300
  max_trades_per_day: 5
  max_orders_per_day: 20
  min_reward_risk: 1.0
  require_stop: true
  cash_buffer_pct: 10
  allow_margin: true
  allow_short: true            # Futures support short
  pdt_guard: false             # Not applicable to crypto

# --- Session (24/7 but with UTC alignment) ---
session:
  timezone: "UTC"
  funding_times: ["00:00", "08:00", "16:00"]  # UTC
  no_entries_before: null      # No time restriction
  no_entries_after: null       # 24/7 trading

# --- Backtest ---
backtest:
  default_capital: 10000
  default_leverage: 10
  default_years: 1

# --- Server ---
server:
  host: "0.0.0.0"
  port: 5000
  debug: false

# --- Alerts ---
alerts:
  enabled: true
  channels: ["console"]        # Add: "telegram", "discord", "email"
  check_interval_seconds: 30
```

---

## Migration Notes

### From algobot2 → Hybrid
- Keep: `grid_bt.py`, `hybrid_bt.py`, `app.py` logic
- Extend: Multi-symbol support, config-driven parameters
- Add: Skill pipeline, risk/budget/broker modules

### From day-trader-skill → Hybrid
- Replace: Yahoo → Binance, 5m → 1h/4h, NYSE → 24/7 UTC
- Adapt: Risk math for futures margin/leverage
- Add: Funding rate handling, liquidation checks
- Remove: PDT guard, SEC/EDGAR, House Clerk
- Add: Crypto news, on-chain analyst, whale tracker

---

## Success Metrics

1. **Backtest**: >1.5 Sharpe on 2yr BTCUSDT/ETHUSDT, max DD <20%
2. **Live Paper**: 30 days positive PnL across 10+ pairs
3. **Latency**: <100ms signal generation, <500ms order placement
4. **Reliability**: 99.9% uptime, automatic reconnection
5. **Coverage**: All top 50 USDT-M pairs scanned every hour