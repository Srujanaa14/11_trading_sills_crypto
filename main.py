#!/usr/bin/env python
"""
Bot2 - Crypto Futures Trading Bot Entry Point
Integrates all 26 skills with Hybrid v2 strategy (vol-targeted, ADX-gated, EMA200-filtered)
"""
import asyncio
import sys
import os
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from skills import (
    # Config & Logging
    ConfigManager, init_config, get_config,
    setup_logging,
    # Health & Persistence
    HealthMonitor, init_health_monitor,
    PersistenceManager, init_persistence,
    # Data & Broker
    DataManager, init_data_manager,
    BrokerBase, MockBroker,
    # Engine & Strategy
    TradingEngine, EngineConfig, EngineMode, create_engine,
    StrategyBase, StrategyConfig, Signal, SignalAction,
    # Risk & Portfolio
    RiskManager, RiskConfig,
    PortfolioManager, Balance,
    # Alerts
    AlertManager, init_alerts,
    # Backtesting
    BacktestEngine, BacktestConfig, BacktestMode,
    # CLI & Operations
    CLI, OperationsManager,
)
from skills.strategy_hybrid_v2 import HybridV2Strategy, HybridV2Config, run_hybrid_v2_backtest
from data.binance import BinanceClient

import pandas as pd
import numpy as np


# ============================================================
# Configuration
# ============================================================

DEFAULT_CONFIG = {
    "engine": {
        "mode": "paper",
        "symbols": ["BTCUSDT", "ETHUSDT", "BTCUSDC", "ETHUSDC", "SOLUSDT", "ZECUSDT", "XRPUSDT", "SOXLUSDT", "BNBUSDT", "DOGEUSDT", "NEARUSDT"],
        "timeframe": "1h",
        "loop_interval": 60,
        "max_concurrent_strategies": 5,
    },
    "risk": {
        "max_leverage": 10.0,
        "max_position_pct": 0.2,
        "max_drawdown_pct": 0.15,
        "position_sizing_method": "volatility_target",
        "vol_target_annual": 0.15,
    },
    "portfolio": {
        "starting_capital": 10000.0,
        "max_symbols": 7,
        "rebalance_interval": 3600,
    },
    "data": {
        "cache_dir": "data/cache",
        "providers": ["binance"],
        "default_provider": "binance",
    },
    "broker": {
        "type": "mock",  # mock, binance, bybit, okx
        "testnet": True,
    },
    "alerts": {
        "enabled": True,
        "channels": {},
    },
    "logging": {
        "level": "INFO",
        "log_dir": "logs",
        "json_format": True,
    },
    "health": {
        "enabled": True,
        "check_interval": 30,
        "thresholds": {
            "cpu_percent": 80,
            "memory_percent": 85,
            "disk_percent": 90,
        },
    },
    "persistence": {
        "enabled": True,
        "snapshot_dir": "snapshots",
        "interval": 300,
        "max_snapshots": 100,
    },
    "strategies": {
        "hybrid_v2": {
            "enabled": True,
            "symbols": ["BTCUSDT", "ETHUSDT", "BTCUSDC", "ETHUSDC", "SOLUSDT", "ZECUSDT", "XRPUSDT", "SOXLUSDT", "BNBUSDT", "DOGEUSDT", "NEARUSDT"],
            "params": {
                "starting_capital": 10000.0,
                "max_leverage": 10.0,
                "utilization": 0.5,
                "vol_target_annual": 0.15,
                "grid_vol_fraction": 0.5,
                "trend_vol_fraction": 0.3,
                "max_portfolio_risk": 0.06,
                "er_lo": 0.08,
                "er_hi": 0.12,
                "adx_threshold": 25.0,
                "grid_atr_mult": 6.0,
                "grid_cooldown_hours": 48,
                "trend_pullback_atr": 0.35,
                "trend_sl_atr": 1.3,
                "trend_tp2_R": 3.0,
                "trend_cooldown_hours": 12,
                "trend_volume_confirm": True,
                "trend_volume_mult": 1.5,
            }
        }
    }
}


# ============================================================
# Strategy Factory
# ============================================================

class StrategyFactory:
    """Factory for creating strategy instances."""

    @staticmethod
    def create(strategy_name: str, config: dict, symbol: str) -> StrategyBase:
        if strategy_name == "hybrid_v2":
            strat_config = HybridV2Config(**config.get("params", {}))
            return HybridV2Strategy(strat_config, symbol)
        else:
            raise ValueError(f"Unknown strategy: {strategy_name}")


# ============================================================
# Main Bot Class
# ============================================================

class Bot2:
    """Main trading bot orchestrating all components."""

    def __init__(self, config_path: str = None):
        self.config_manager = None
        self.logger = None
        self.health_monitor = None
        self.persistence = None
        self.data_manager = None
        self.broker = None
        self.engine = None
        self.alert_manager = None
        self.operations = None
        self.cli = None
        self.running = False
        self._initialized = False  # R02: double-init guard

    async def initialize(self, config_path: str = None, mode_override: str = None):
        """Initialize all components (exactly once)."""
        if self._initialized:
            self.logger.warning("Bot2 already initialized; skipping duplicate initialize()")
            return
        # 1. Configuration
        self.config_manager = init_config(
            config_dir=config_path or "config",
            defaults=DEFAULT_CONFIG,
            env_prefix="ALGOBOT"
        )
        config = self.config_manager.get_all()

        # Apply mode override from CLI if provided
        if mode_override:
            engine_cfg = config.get("engine", {})
            engine_cfg["mode"] = mode_override
            config["engine"]["mode"] = mode_override

        # 2. Logging
        trading_logger = setup_logging(config.get("logging", {}))
        self.logger = trading_logger.get_logger("bot2")
        self.logger.info("Bot2 initializing...")

        # 3. Health Monitor
        self.health_monitor = init_health_monitor(config.get("health", {}))
        await self.health_monitor.start()

        # 4. Persistence
        self.persistence = init_persistence(config.get("persistence", {}))

        # 5. Data Manager
        self.data_manager = init_data_manager(config.get("data", {}))
        await self.data_manager.start()

        # 6. Broker
        broker_cfg = config.get("broker", {})
        broker_type = broker_cfg.get("type", "mock")
        if broker_type == "mock":
            self.broker = MockBroker(broker_cfg)
        elif broker_type == "binance":
            from skills.broker import create_broker
            self.broker = create_broker("binance", broker_cfg)
        else:
            self.broker = MockBroker(broker_cfg)
        # Connect the shared broker once here; engine Step 5 reuses broker_instance
        await self.broker.connect()

        # Auto-discover top 50 USDT-M perpetuals when symbols == ["*"]
        engine_cfg = config.get("engine", {})
        symbols = engine_cfg.get("symbols", ["BTCUSDT"])
        if symbols == ["*"] or symbols == "*":
            # Let the engine handle auto-discovery via SymbolUniverse.refresh()
            # We just mark it for the engine to handle
            self.logger.info("Auto-discovery enabled - engine will discover top 50 symbols via SymbolUniverse")
            symbols = ["*"]
            engine_cfg["symbols"] = symbols
            config["engine"]["symbols"] = symbols

        # 7. Alert Manager
        self.alert_manager = init_alerts(config.get("alerts", {}))

        # 8. Trading Engine
        engine_cfg = config.get("engine", {})
        mode_str = engine_cfg.get("mode", "paper")
        mode = EngineMode(mode_str) if isinstance(mode_str, str) else mode_str
        broker_cfg = config.get("broker", {})
        self.engine = await create_engine(EngineConfig(
            mode=mode,
            symbols=engine_cfg.get("symbols", ["BTCUSDT"]),
            timeframe=engine_cfg.get("timeframe", "1h"),
            broker_type=broker_cfg.get("type", "mock"),
            broker_config=broker_cfg,
            broker_instance=self.broker,
        ))

        await self.engine.initialize()

        # 9. Add Strategies
        strategies_cfg = config.get("strategies", {})
        engine_symbols = self.engine.config.symbols
        for name, strat_cfg in strategies_cfg.items():
            if strat_cfg.get("enabled", False):
                strat_symbols = strat_cfg.get("symbols", [])
                # If strategy wants all engine symbols
                if strat_symbols == ["*"] or strat_symbols == "*":
                    strat_symbols = engine_symbols

                for symbol in strat_symbols:
                    strategy = StrategyFactory.create(name, strat_cfg, symbol)
                    self.engine.add_strategy(strategy, StrategyConfig(
                        name=f"{name}_{symbol}",
                        symbols=[symbol],
                        timeframe=engine_cfg.get("timeframe", "1h"),
                        parameters=strat_cfg.get("params", {})
                    ))
                    self.logger.info(f"Added strategy: {name} for {symbol}")

        # 10. Operations Manager
        self.operations = OperationsManager(self.engine, self.config_manager)

        # 11. CLI
        self.cli = CLI(self.engine, self.config_manager)

        self.logger.info("Bot2 initialized successfully")
        self._initialized = True

    async def start(self):
        """Start the trading engine."""
        self.logger.info("Starting Bot2...")
        await self.engine.start()
        self.running = True
        self.logger.info("Bot2 running")

    async def stop(self):
        """Stop the trading engine gracefully."""
        self.logger.info("Stopping Bot2...")
        self.running = False
        await self.engine.stop()
        await self.health_monitor.stop()
        await self.data_manager.stop()
        await self.broker.disconnect()
        self.logger.info("Bot2 stopped")

    async def run_backtest(self, symbol: str = "BTCUSDT", days: int = 730):
        """Run backtest on historical data."""
        self.logger.info(f"Running backtest for {symbol} ({days} days)...")

        # Fetch data
        client = BinanceClient(testnet=False)
        df = client.get_klines_full_history(symbol, "1h", days=days)

        # Get strategy config
        strat_cfg = self.config_manager.get("strategies.hybrid_v2", {})
        params = strat_cfg.get("params", {})
        config = HybridV2Config(**params)

        # Run backtest
        result = run_hybrid_v2_backtest(df, config, symbol)

        # Print results
        print("\n" + "=" * 60)
        print(f"BOT2 BACKTEST RESULTS - {symbol} ({days} days)")
        print("=" * 60)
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
        print("=" * 60)

        # Save equity curve
        equity_df = pd.DataFrame({"equity": result["equity"]})
        equity_df.to_csv(f"bot2_{symbol.lower()}_{days}d_equity.csv")
        print(f"\nEquity curve saved to bot2_{symbol.lower()}_{days}d_equity.csv")

        return result


# ============================================================
# Entry Points
# ============================================================

async def run_bot(config_path: str = None, mode: str = None):
    """Run the bot in live/paper mode."""
    bot = Bot2()
    await bot.initialize(config_path, mode_override=mode)
    await bot.start()

    try:
        while bot.running:
            await asyncio.sleep(1)
    except KeyboardInterrupt:
        await bot.stop()


async def run_backtest_cmd(symbol: str = "BTCUSDT", days: int = 730, config_path: str = None):
    """Run backtest command."""
    bot = Bot2()
    # Minimal init: config + logging only
    bot.config_manager = init_config(
        config_dir=config_path or "config",
        defaults=DEFAULT_CONFIG,
        env_prefix="ALGOBOT",
    )
    config = bot.config_manager.get_all()
    trading_logger = setup_logging(config.get("logging", {}))
    bot.logger = trading_logger.get_logger("bot2")
    bot.logger.info("Bot2 initializing...")
    result = await bot.run_backtest(symbol, days)
    return result


def main():
    """Main entry point with CLI."""
    import argparse

    parser = argparse.ArgumentParser(description="Bot2 - Crypto Futures Trading Bot")
    subparsers = parser.add_subparsers(dest="command", help="Commands")

    # Run command
    run_parser = subparsers.add_parser("run", help="Run the bot")
    run_parser.add_argument("--config", "-c", help="Config directory path")
    run_parser.add_argument("--mode", choices=["live", "paper", "backtest"], default=None)

    # Backtest command
    bt_parser = subparsers.add_parser("backtest", help="Run backtest")
    bt_parser.add_argument("--symbol", "-s", default="BTCUSDT", help="Trading symbol")
    bt_parser.add_argument("--days", "-d", type=int, default=730, help="Days of history")
    bt_parser.add_argument("--config", "-c", help="Config directory path")

    # Status command
    status_parser = subparsers.add_parser("status", help="Show bot status")
    status_parser.add_argument("--config", "-c", help="Config directory path")

    args = parser.parse_args()

    if args.command == "run":
        asyncio.run(run_bot(args.config, args.mode))
    elif args.command == "backtest":
        asyncio.run(run_backtest_cmd(args.symbol, args.days, args.config))
    elif args.command == "status":
        # Read latest snapshot file
        import json, glob, os
        snaps = sorted(glob.glob("snapshots/*.json") + glob.glob("data/snapshots/*.json"))
        if snaps:
            with open(snaps[-1]) as f:
                data = json.load(f)
            print(json.dumps(data, indent=2))
        else:
            print("No snapshots yet. Bot may not be running or persistence disabled.")
    else:
        parser.print_help()


if __name__ == "__main__":
    main()