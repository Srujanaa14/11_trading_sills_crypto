"""
CLI Interface for Crypto Futures.
Command-line interface for managing the trading bot.
"""
import logging
import asyncio
import sys
import json
import yaml
from typing import Dict, List, Optional, Any, Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
import click

logger = logging.getLogger(__name__)


@dataclass
class CLICommand:
    """CLI command definition."""
    name: str
    help: str
    callback: Callable
    options: List[Dict] = field(default_factory=list)
    arguments: List[Dict] = field(default_factory=list)


class TradingBotCLI:
    """
    Command-line interface for the trading bot.
    Provides commands for running, monitoring, and managing the bot.
    """

    def __init__(self, engine_factory: Callable, config_manager=None):
        self.engine_factory = engine_factory
        self.config_manager = config_manager
        self.engine = None
        self.commands: Dict[str, CLICommand] = {}
        self._setup_commands()

    def _setup_commands(self):
        """Setup CLI commands."""

        # Run command
        self.add_command(CLICommand(
            name="run",
            help="Run the trading bot",
            callback=self._cmd_run,
            options=[
                {"names": ["--mode"], "type": click.Choice(["live", "paper", "backtest"]), "default": "paper", "help": "Trading mode"},
                {"names": ["--config"], "type": str, "help": "Config file path"},
                {"names": ["--symbols"], "type": str, "help": "Comma-separated symbols"},
                {"names": ["--capital"], "type": float, "help": "Initial capital"},
            ]
        ))

        # Status command
        self.add_command(CLICommand(
            name="status",
            help="Show bot status",
            callback=self._cmd_status,
            options=[
                {"names": ["--watch", "-w"], "is_flag": True, "help": "Watch status continuously"},
                {"names": ["--interval", "-i"], "type": int, "default": 5, "help": "Watch interval (seconds)"},
            ]
        ))

        # Positions command
        self.add_command(CLICommand(
            name="positions",
            help="Show open positions",
            callback=self._cmd_positions,
            options=[
                {"names": ["--symbol", "-s"], "type": str, "help": "Filter by symbol"},
            ]
        ))

        # Orders command
        self.add_command(CLICommand(
            name="orders",
            help="Show active orders",
            callback=self._cmd_orders,
            options=[
                {"names": ["--symbol", "-s"], "type": str, "help": "Filter by symbol"},
            ]
        ))

        # Balance command
        self.add_command(CLICommand(
            name="balance",
            help="Show account balance",
            callback=self._cmd_balance,
            options=[]
        ))

        # Performance command
        self.add_command(CLICommand(
            name="performance",
            help="Show performance metrics",
            callback=self._cmd_performance,
            options=[
                {"names": ["--period", "-p"], "type": click.Choice(["daily", "weekly", "monthly", "all"]), "default": "all"},
            ]
        ))

        # Trades command
        self.add_command(CLICommand(
            name="trades",
            help="Show recent trades",
            callback=self._cmd_trades,
            options=[
                {"names": ["--limit", "-l"], "type": int, "default": 50},
                {"names": ["--symbol", "-s"], "type": str},
            ]
        ))

        # Strategies command
        self.add_command(CLICommand(
            name="strategies",
            help="Manage strategies",
            callback=self._cmd_strategies,
            options=[
                {"names": ["--list"], "is_flag": True, "help": "List strategies"},
                {"names": ["--enable"], "type": str, "help": "Enable strategy"},
                {"names": ["--disable"], "type": str, "help": "Disable strategy"},
            ]
        ))

        # Risk command
        self.add_command(CLICommand(
            name="risk",
            help="Show risk metrics and limits",
            callback=self._cmd_risk,
            options=[]
        ))

        # Config command
        self.add_command(CLICommand(
            name="config",
            help="Manage configuration",
            callback=self._cmd_config,
            options=[
                {"names": ["--show"], "is_flag": True, "help": "Show current config"},
                {"names": ["--set"], "type": str, "help": "Set config value (key=value)"},
                {"names": ["--get"], "type": str, "help": "Get config value"},
            ]
        ))

        # Snapshot command
        self.add_command(CLICommand(
            name="snapshot",
            help="Manage snapshots",
            callback=self._cmd_snapshot,
            options=[
                {"names": ["--create"], "is_flag": True, "help": "Create snapshot"},
                {"names": ["--restore"], "type": str, "help": "Restore from snapshot ID"},
                {"names": ["--list"], "is_flag": True, "help": "List snapshots"},
                {"names": ["--delete"], "type": str, "help": "Delete snapshot"},
            ]
        ))

        # Backtest command
        self.add_command(CLICommand(
            name="backtest",
            help="Run backtest",
            callback=self._cmd_backtest,
            options=[
                {"names": ["--start"], "type": str, "help": "Start date (YYYY-MM-DD)"},
                {"names": ["--end"], "type": str, "help": "End date (YYYY-MM-DD)"},
                {"names": ["--symbols"], "type": str, "help": "Comma-separated symbols"},
                {"names": ["--capital"], "type": float, "default": 100000},
                {"names": ["--strategy"], "type": str, "help": "Strategy to test"},
            ]
        ))

        # Health command
        self.add_command(CLICommand(
            name="health",
            help="Show system health",
            callback=self._cmd_health
        ))

        # Scan command
        self.add_command(CLICommand(
            name="scan",
            help="Run regime-gated scanner manually",
            callback=self._cmd_scan,
            options=[
                {"names": ["--symbols", "-s"], "type": str, "help": "Comma-separated symbols to scan (default: all)"},
                {"names": ["--min-quality", "-q"], "type": click.Choice(["LOW", "MEDIUM", "HIGH"]), "default": "MEDIUM", "help": "Minimum setup quality"},
                {"names": ["--top", "-t"], "type": int, "default": 20, "help": "Show top N setups"},
                {"names": ["--regime", "-r"], "type": click.Choice(["RANGE", "TREND_UP", "TREND_DOWN", "NEUTRAL"]), "help": "Filter by regime"},
                {"names": ["--type", "--setup-type"], "type": click.Choice(["GRID_RANGE", "TREND_BREAKOUT", "TREND_PULLBACK", "OVERSOLD_BOUNCE", "FLAG_CONTINUATION"]), "help": "Filter by setup type"},
            ]
        ))

        # Stop command
        self.add_command(CLICommand(
            name="stop",
            help="Stop the trading bot",
            callback=self._cmd_stop
        ))

    def add_command(self, command: CLICommand):
        """Add a CLI command."""
        self.commands[command.name] = command

    def _build_click_command(self, cmd: CLICommand) -> click.Command:
        """Build Click command from CLICommand."""
        @click.command(name=cmd.name, help=cmd.help)
        @click.pass_context
        def click_callback(ctx, **kwargs):
            return asyncio.run(cmd.callback(**kwargs))

        # Add options
        for opt in cmd.options:
            names = opt.get("names", [opt.get("name")])
            opt_copy = {k: v for k, v in opt.items() if k != "names" and k != "name"}
            click_callback = click.option(*names, **opt_copy)(click_callback)

        # Add arguments
        for arg in cmd.arguments:
            names = arg.get("names", [arg.get("name")])
            arg_copy = {k: v for k, v in arg.items() if k != "names" and k != "name"}
            click_callback = click.argument(*names, **arg_copy)(click_callback)

        return click_callback

    def get_click_group(self) -> click.Group:
        """Get Click command group."""
        @click.group()
        @click.version_option(version="1.0.0")
        @click.option("--verbose", "-v", is_flag=True, help="Verbose output")
        @click.pass_context
        def cli(ctx, verbose):
            if verbose:
                logging.getLogger().setLevel(logging.DEBUG)
            ctx.ensure_object(dict)

        # Add commands
        for cmd in self.commands.values():
            cli.add_command(self._build_click_command(cmd))

        return cli

    async def _initialize_engine(self, **kwargs):
        """Initialize trading engine."""
        if self.engine is not None:
            return self.engine

        # Build config from kwargs
        config = {}
        if self.config_manager:
            config = self.config_manager.all()

        # Override with CLI args
        if kwargs.get("mode"):
            config["mode"] = kwargs["mode"]
        if kwargs.get("symbols"):
            config["symbols"] = [s.strip() for s in kwargs["symbols"].split(",")]
        if kwargs.get("capital"):
            config["initial_capital"] = kwargs["capital"]
        if kwargs.get("config"):
            # Load additional config file
            self.config_manager.load_file(kwargs["config"])
            config = self.config_manager.all()

        # Create engine
        self.engine = await self.engine_factory(config)
        return self.engine

    # Command implementations

    async def _cmd_run(self, mode: str, config: str, symbols: str, capital: float):
        """Run the trading bot."""
        click.echo(f"Starting bot in {mode} mode...")

        try:
            engine = await self._initialize_engine(
                mode=mode, config=config, symbols=symbols, capital=capital
            )

            await engine.start()

            click.echo("Bot started successfully. Press Ctrl+C to stop.")

            # Wait for stop
            while engine.state.value == "running":
                await asyncio.sleep(1)

        except KeyboardInterrupt:
            click.echo("\nStopping bot...")
        except Exception as e:
            click.echo(f"Error: {e}", err=True)
            sys.exit(1)
        finally:
            if self.engine:
                await self.engine.stop()

    async def _cmd_status(self, watch: bool, interval: int):
        """Show bot status."""
        if not self.engine:
            click.echo("Bot not running. Use 'run' command first.")
            return

        def print_status():
            status = self.engine.get_status()
            click.clear()
            click.echo(f"=== {status['name']} Status ===")
            click.echo(f"State: {status['state']}")
            click.echo(f"Mode: {status['mode']}")
            click.echo(f"Uptime: {status['uptime_sec']:.0f}s")
            click.echo(f"Equity: {status['equity']}")
            click.echo(f"Daily PnL: {status['daily_pn']}")
            click.echo(f"Drawdown: {status['drawdown_pct']:.2f}%")
            click.echo(f"Positions: {status['open_positions']}")
            click.echo(f"Active Orders: {status['active_orders']}")
            click.echo(f"Trades: {status['metrics']['trades']}")
            click.echo(f"Errors: {status['metrics']['errors']}")

        if watch:
            try:
                while True:
                    print_status()
                    await asyncio.sleep(interval)
            except KeyboardInterrupt:
                pass
        else:
            print_status()

    async def _cmd_positions(self, symbol: str):
        """Show open positions."""
        if not self.engine or not self.engine.position_manager:
            click.echo("Position manager not available")
            return

        positions = self.engine.position_manager.get_all_positions()

        if symbol:
            positions = [p for p in positions if p.symbol == symbol]

        if not positions:
            click.echo("No open positions")
            return

        click.echo(f"{'Symbol':<12} {'Side':<6} {'Size':>12} {'Entry':>10} {'Mark':>10} {'Unrealized PnL':>15} {'Strategy'}")
        click.echo("-" * 90)

        for p in positions:
            click.echo(f"{p.symbol:<12} {p.side.value:<6} {p.size:>12} {p.entry_price:>10} {p.entry_price:>10} {p.unrealized_pnl:>15} {p.strategy}")

    async def _cmd_orders(self, symbol: str):
        """Show active orders."""
        if not self.engine or not self.engine.order_manager:
            click.echo("Order manager not available")
            return

        orders = self.engine.order_manager.get_active_orders(symbol)

        if not orders:
            click.echo("No active orders")
            return

        click.echo(f"{'Order ID':<20} {'Symbol':<12} {'Side':<6} {'Type':<12} {'Qty':>10} {'Price':>10} {'Filled':>10} {'Status'}")
        click.echo("-" * 100)

        for o in orders:
            click.echo(f"{o.client_order_id:<20} {o.symbol:<12} {o.side.value:<6} {o.type.value:<12} {o.quantity:>10} {str(o.price or '-'):>10} {o.filled_quantity:>10} {o.status.value}")

    async def _cmd_balance(self):
        """Show account balance."""
        if not self.engine or not self.engine.portfolio_manager:
            click.echo("Portfolio manager not available")
            return

        balances = self.engine.portfolio_manager.balances
        equity = self.engine.portfolio_manager.get_total_equity()

        click.echo(f"Total Equity: {equity}")
        click.echo(f"{'Asset':<10} {'Free':>15} {'Locked':>15} {'Total':>15} {'USD Value':>15}")
        click.echo("-" * 75)

        for asset, bal in balances.items():
            if bal.total > 0:
                click.echo(f"{asset:<10} {bal.free:>15} {bal.locked:>15} {bal.total:>15} {bal.usd_value:>15}")

    async def _cmd_performance(self, period: str):
        """Show performance metrics."""
        if not self.engine or not self.engine.reporting_engine:
            click.echo("Reporting engine not available")
            return

        period_map = {
            "daily": "daily",
            "weekly": "weekly",
            "monthly": "monthly",
            "all": "all_time"
        }

        report = self.engine.reporting_engine.generate_report(
            period=period_map[period]
        )

        if "error" in report:
            click.echo(report["error"])
            return

        summary = report["summary"]
        click.echo(f"=== Performance Report ({period}) ===")
        click.echo(f"Total Trades: {summary['total_trades']}")
        click.echo(f"Win Rate: {summary['win_rate_pct']}%")
        click.echo(f"Net Profit: {summary['net_profit']}")
        click.echo(f"Profit Factor: {summary['profit_factor']}")
        click.echo(f"Max Drawdown: {summary['max_drawdown_pct']}%")
        click.echo(f"Sharpe Ratio: {summary['sharpe_ratio']}")
        click.echo(f"Avg Trade Duration: {summary['avg_trade_duration_hours']:.1f}h")

    async def _cmd_trades(self, limit: int, symbol: str):
        """Show recent trades."""
        if not self.engine or not self.engine.reporting_engine:
            click.echo("Reporting engine not available")
            return

        trades = self.engine.reporting_engine.trades

        if symbol:
            trades = [t for t in trades if t.symbol == symbol]

        trades = trades[-limit:]

        if not trades:
            click.echo("No trades found")
            return

        click.echo(f"{'Time':<20} {'Symbol':<10} {'Side':<6} {'Qty':>10} {'Entry':>10} {'Exit':>10} {'PnL':>12} {'Strategy'}")
        click.echo("-" * 100)

        for t in trades:
            time_str = t.exit_time.strftime("%Y-%m-%d %H:%M")
            click.echo(f"{time_str:<20} {t.symbol:<10} {t.side:<6} {t.quantity:>10} {t.entry_price:>10} {t.exit_price:>10} {t.pnl:>12} {t.strategy}")

    async def _cmd_strategies(self, list: bool, enable: str, disable: str):
        """Manage strategies."""
        if not self.engine:
            click.echo("Engine not running")
            return

        if list or (not enable and not disable):
            click.echo("=== Strategies ===")
            for name, strategy in self.engine.strategies.items():
                stats = strategy.get_stats()
                status = "ENABLED" if stats["enabled"] else "DISABLED"
                click.echo(f"  {name}: {status} (trades: {stats['trades']}, pnl: {stats['total_pnl']})")

        if enable:
            if enable in self.engine.strategies:
                self.engine.strategies[enable].enable()
                click.echo(f"Enabled strategy: {enable}")
            else:
                click.echo(f"Strategy not found: {enable}", err=True)

        if disable:
            if disable in self.engine.strategies:
                self.engine.strategies[disable].disable()
                click.echo(f"Disabled strategy: {disable}")
            else:
                click.echo(f"Strategy not found: {disable}", err=True)

    async def _cmd_risk(self):
        """Show risk metrics."""
        if not self.engine or not self.engine.risk_manager:
            click.echo("Risk manager not available")
            return

        # Portfolio risk
        equity = self.engine.portfolio_manager.get_total_equity()
        violations = self.engine.risk_manager.check_all_limits(
            equity,
            self.engine.position_manager.get_all_positions()
        )

        click.echo("=== Risk Metrics ===")
        click.echo(f"Portfolio Equity: {equity}")
        click.echo(f"Daily PnL: {self.engine.portfolio_manager.get_daily_pnl()}")
        click.echo(f"Current Drawdown: {self.engine.portfolio_manager.get_drawdown() * 100:.2f}%")
        click.echo()

        if violations:
            click.echo("VIOLATIONS:")
            for v in violations:
                click.echo(f"  {v['type']}: {v}")
        else:
            click.echo("No risk violations")

        click.echo()
        click.echo("Risk Limits:")
        for name, limit in self.engine.risk_manager.limits.items():
            click.echo(f"  {name}: {limit.limit}")

    async def _cmd_config(self, show: bool, set: str, get: str):
        """Manage configuration."""
        if not self.config_manager:
            click.echo("Config manager not available")
            return

        if show:
            config = self.config_manager.all()
            click.echo(yaml.dump(config, default_flow_style=False))

        if get:
            value = self.config_manager.get(get)
            click.echo(f"{get} = {value}")

        if set:
            if "=" not in set:
                click.echo("Format: key=value", err=True)
                return
            key, value = set.split("=", 1)
            # Try to parse value
            try:
                value = json.loads(value)
            except:
                pass
            self.config_manager.set(key, value, persist=True)
            click.echo(f"Set {key} = {value}")

    async def _cmd_snapshot(self, create: bool, restore: str, list: bool, delete: str):
        """Manage snapshots."""
        if not self.engine or not hasattr(self.engine, 'persistence'):
            click.echo("Persistence not available")
            return

        persistence = self.engine.persistence

        if create:
            meta = await persistence.create_snapshot(tags={"cli": True})
            if meta:
                click.echo(f"Created snapshot: {meta.snapshot_id}")
            else:
                click.echo("Failed to create snapshot", err=True)

        if restore:
            success = await persistence.restore_snapshot(restore)
            if success:
                click.echo(f"Restored snapshot: {restore}")
            else:
                click.echo(f"Failed to restore snapshot: {restore}", err=True)

        if list:
            snapshots = persistence.list_snapshots()
            click.echo("=== Snapshots ===")
            for s in snapshots:
                click.echo(f"  {s.snapshot_id} ({s.snapshot_type.value}) - {s.created_at} - {s.size_bytes} bytes")

        if delete:
            success = persistence.delete_snapshot(delete)
            if success:
                click.echo(f"Deleted snapshot: {delete}")
            else:
                click.echo(f"Snapshot not found: {delete}", err=True)

    async def _cmd_backtest(self, start: str, end: str, symbols: str, capital: float, strategy: str):
        """Run backtest."""
        click.echo("Running backtest...")

        # This would need a backtest runner
        # For now, show placeholder
        click.echo("Backtest functionality requires additional setup")
        click.echo(f"  Period: {start} to {end}")
        click.echo(f"  Symbols: {symbols}")
        click.echo(f"  Capital: {capital}")
        click.echo(f"  Strategy: {strategy}")

    async def _cmd_health(self):
        """Show system health."""
        if not self.engine or not hasattr(self.engine, 'health_monitor'):
            click.echo("Health monitor not available")
            return

        monitor = self.engine.health_monitor
        summary = monitor.get_summary()

        click.echo(f"=== System Health ===")
        click.echo(f"Overall Status: {summary['overall_status'].upper()}")
        click.echo(f"Checks: {summary['checks_total']}")
        click.echo()

        for comp, counts in summary['by_component'].items():
            click.echo(f"  {comp}: {counts}")

        if summary['system_metrics']:
            m = summary['system_metrics']
            click.echo()
            click.echo(f"CPU: {m['cpu_percent']:.1f}%")
            click.echo(f"Memory: {m['memory_percent']:.1f}%")
            click.echo(f"Disk: {m['disk_percent']:.1f}%")

    async def _cmd_scan(self, symbols: str, min_quality: str, top: int, regime: str, type: str):
        """Run regime-gated scanner manually."""
        if not self.engine:
            click.echo("Engine not initialized. Run the bot first or initialize engine.")
            return

        if not self.engine.scanner:
            click.echo("Scanner not initialized. Make sure engine is fully started.")
            return

        try:
            # Parse symbols
            target_symbols = None
            if symbols:
                target_symbols = [s.strip() for s in symbols.split(",")]

            click.echo("Running regime-gated scan...")

            # Run scan
            setups = self.engine.scanner.scan_all(symbols=target_symbols)

            if not setups:
                click.echo("No setups found.")
                return

            # Filter by quality
            from skills.scanner import SetupQuality
            quality_map = {"LOW": SetupQuality.LOW, "MEDIUM": SetupQuality.MEDIUM, "HIGH": SetupQuality.HIGH}
            min_q = quality_map.get(min_quality, SetupQuality.MEDIUM)
            quality_order = {SetupQuality.HIGH: 3, SetupQuality.MEDIUM: 2, SetupQuality.LOW: 1}
            setups = [s for s in setups if quality_order[s.quality] >= quality_order[min_q]]

            # Filter by regime
            if regime:
                from data.regime import Regime
                reg = getattr(Regime, regime, None)
                if reg:
                    setups = [s for s in setups if s.regime == reg]

            # Filter by setup type
            if type:
                from skills.scanner import SetupType
                st = getattr(SetupType, type, None)
                if st:
                    setups = [s for s in setups if s.setup_type == st]

            # Sort and limit
            setups.sort(key=lambda s: (quality_order[s.quality], s.risk_reward), reverse=True)
            setups = setups[:top]

            # Display results
            click.echo(f"\n=== Scan Results ({len(setups)} setups) ===")
            click.echo(f"{'Symbol':<12} {'Type':<20} {'Quality':<8} {'Regime':<12} {'Dir':<6} {'Entry':>10} {'SL':>10} {'TP1':>10} {'TP2':>10} {'RR':>6}")
            click.echo("-" * 120)

            for s in setups:
                dir_str = "LONG" if s.direction == 1 else ("SHORT" if s.direction == -1 else "NEUT")
                click.echo(f"{s.symbol:<12} {s.setup_type.value:<20} {s.quality.name:<8} {s.regime.name_str:<12} {dir_str:<6} {s.entry_price:>10.4f} {s.stop_loss:>10.4f} {s.take_profit_1:>10.4f} {s.take_profit_2:>10.4f} {s.risk_reward:>6.2f}")

            # Show summary
            summary = self.engine.scanner.get_summary()
            click.echo(f"\n=== Scan Summary ===")
            click.echo(f"Total setups found: {summary['total']}")
            click.echo(f"By regime: {summary['by_regime']}")
            click.echo(f"By type: {summary['by_type']}")
            click.echo(f"By quality: {summary['by_quality']}")

            # If entry timer exists, show pending orders
            if self.engine.entry_timer:
                stats = self.engine.entry_timer.get_stats()
                click.echo(f"\n=== Entry Timer Stats ===")
                click.echo(f"Pending orders: {stats['pending_orders']}")
                click.echo(f"Filled orders: {stats['filled_orders']}")
                click.echo(f"By signal: {stats['by_signal']}")
                click.echo(f"Symbols with orders: {stats['symbols_with_orders']}")

        except Exception as e:
            click.echo(f"Scan error: {e}", err=True)
            import traceback
            traceback.print_exc()

    async def _cmd_stop(self):
        """Stop the trading bot."""
        if self.engine:
            await self.engine.stop()
            click.echo("Bot stopped")
        else:
            click.echo("Bot not running")


def create_cli(engine_factory: Callable, config_manager=None) -> click.Group:
    """Create CLI application."""
    cli = TradingBotCLI(engine_factory, config_manager)
    return cli.get_click_group()


# Main entry point
# Backward-compatibility alias
CLI = TradingBotCLI


def main():
    """Main CLI entry point."""
    # This would be called from a script
    # Example:
    # from skills.engine import create_engine
    # from skills.config_manager import init_config
    #
    # config_manager = init_config()
    # cli = create_cli(create_engine, config_manager)
    # cli()
    pass


if __name__ == "__main__":
    main()