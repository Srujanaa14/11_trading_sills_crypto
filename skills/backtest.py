"""
Backtesting Engine for Crypto Futures.
Event-driven backtesting with realistic simulation.
"""
import logging
import asyncio
from typing import Dict, List, Optional, Any, Callable, AsyncGenerator
from dataclasses import dataclass, field
from enum import Enum
from datetime import datetime, timezone, timedelta
from decimal import Decimal
from collections import defaultdict
import pandas as pd
import numpy as np

logger = logging.getLogger(__name__)


class BacktestMode(Enum):
    """Backtest mode."""
    VECTORIZED = "vectorized"  # Fast, pandas-based
    EVENT_DRIVEN = "event_driven"  # Realistic, tick-by-tick


@dataclass
class BacktestConfig:
    """Backtest configuration."""
    # Data
    symbols: List[str] = field(default_factory=list)
    start_date: datetime = field(default_factory=lambda: datetime.now(timezone.utc) - timedelta(days=30))
    end_date: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    timeframe: str = "1h"

    # Capital
    initial_capital: Decimal = Decimal("100000")
    base_currency: str = "USDT"

    # Fees & Slippage
    maker_fee_bps: Decimal = Decimal("2")
    taker_fee_bps: Decimal = Decimal("5")
    slippage_bps: Decimal = Decimal("2")
    slippage_model: str = "linear"  # fixed, linear, sqrt

    # Risk
    max_leverage: Decimal = Decimal("10")
    max_position_size_pct: Decimal = Decimal("0.1")  # 10% per position
    max_total_exposure_pct: Decimal = Decimal("1.0")  # 100%
    maintenance_margin_pct: Decimal = Decimal("0.05")  # 5%

    # Execution
    mode: BacktestMode = BacktestMode.EVENT_DRIVEN
    latency_ms: int = 10  # Simulated exchange latency
    partial_fill_prob: float = 0.1

    # Output
    save_trades: bool = True
    save_equity_curve: bool = True
    save_positions: bool = False
    log_level: str = "INFO"

    # Advanced
    funding_rate_data: bool = True
    liquidation_simulation: bool = True


@dataclass
class BacktestResult:
    """Backtest results."""
    config: BacktestConfig
    start_time: datetime
    end_time: datetime
    duration_sec: float

    # Performance
    initial_capital: Decimal
    final_equity: Decimal
    total_return: Decimal
    total_return_pct: float
    annualized_return: float

    # Trades
    total_trades: int
    winning_trades: int
    losing_trades: int
    win_rate: float
    profit_factor: float
    avg_win: Decimal
    avg_loss: Decimal
    expectancy: Decimal

    # Risk
    max_drawdown: Decimal
    max_drawdown_pct: float
    sharpe_ratio: float
    sortino_ratio: float
    calmar_ratio: float
    volatility: float

    # Details
    trades: List[Dict] = field(default_factory=list)
    equity_curve: List[Dict] = field(default_factory=list)
    daily_returns: List[Dict] = field(default_factory=list)
    monthly_returns: Dict[str, Decimal] = field(default_factory=dict)

    # By strategy/symbol
    by_strategy: Dict = field(default_factory=dict)
    by_symbol: Dict = field(default_factory=dict)

    # Stats
    total_fees: Decimal = Decimal("0")
    total_funding: Decimal = Decimal("0")
    total_slippage: Decimal = Decimal("0")
    max_leverage_used: Decimal = Decimal("0")
    avg_leverage: Decimal = Decimal("0")

    def to_dict(self) -> Dict:
        return {
            "config": self.config.__dict__,
            "start_time": self.start_time.isoformat(),
            "end_time": self.end_time.isoformat(),
            "duration_sec": self.duration_sec,
            "initial_capital": str(self.initial_capital),
            "final_equity": str(self.final_equity),
            "total_return": str(self.total_return),
            "total_return_pct": self.total_return_pct,
            "annualized_return": self.annualized_return,
            "total_trades": self.total_trades,
            "winning_trades": self.winning_trades,
            "losing_trades": self.losing_trades,
            "win_rate": self.win_rate,
            "profit_factor": self.profit_factor,
            "avg_win": str(self.avg_win),
            "avg_loss": str(self.avg_loss),
            "expectancy": str(self.expectancy),
            "max_drawdown": str(self.max_drawdown),
            "max_drawdown_pct": self.max_drawdown_pct,
            "sharpe_ratio": self.sharpe_ratio,
            "sortino_ratio": self.sortino_ratio,
            "calmar_ratio": self.calmar_ratio,
            "volatility": self.volatility,
            "trades": self.trades,
            "equity_curve": self.equity_curve,
            "daily_returns": self.daily_returns,
            "monthly_returns": {k: str(v) for k, v in self.monthly_returns.items()},
            "by_strategy": self.by_strategy,
            "by_symbol": self.by_symbol,
            "total_fees": str(self.total_fees),
            "total_funding": str(self.total_funding),
            "total_slippage": str(self.total_slippage),
            "max_leverage_used": str(self.max_leverage_used),
            "avg_leverage": str(self.avg_leverage)
        }


class BacktestEngine:
    """
    Event-driven backtesting engine.
    Simulates realistic trading with fees, slippage, funding, liquidations.
    """

    def __init__(
        self,
        config: BacktestConfig,
        data_provider: Callable,
        strategy_factory: Callable,
        risk_manager=None,
        position_manager=None,
        portfolio_manager=None
    ):
        self.config = config
        self.data_provider = data_provider  # Async function to get historical data
        self.strategy_factory = strategy_factory  # Function to create strategy instances
        self.risk_manager = risk_manager
        self.position_manager = position_manager
        self.portfolio_manager = portfolio_manager

        # State
        self.current_time: Optional[datetime] = None
        self.equity: Decimal = config.initial_capital
        self.positions: Dict[str, Any] = {}  # position_id -> position
        self.orders: Dict[str, Any] = {}
        self.trades: List[Dict] = []
        self.equity_curve: List[Dict] = []
        self.daily_returns: List[Dict] = []

        # Metrics
        self.total_fees = Decimal("0")
        self.total_funding = Decimal("0")
        self.total_slippage = Decimal("0")
        self.peak_equity = config.initial_capital
        self.max_drawdown = Decimal("0")

        # Strategies
        self.strategies: Dict[str, Any] = {}

        # Data
        self.market_data: Dict[str, pd.DataFrame] = {}
        self.funding_data: Dict[str, pd.DataFrame] = {}

        # Callbacks
        self.on_bar: Optional[Callable] = None
        self.on_trade: Optional[Callable] = None
        self.on_order: Optional[Callable] = None

    async def run(self) -> BacktestResult:
        """Run backtest."""
        start_time = datetime.now(timezone.utc)
        logger.info(f"Starting backtest: {self.config.start_date} to {self.config.end_date}")

        # Load data
        await self._load_data()

        # Initialize strategies
        await self._init_strategies()

        # Initialize equity curve
        self.equity_curve.append({
            "timestamp": self.config.start_date.isoformat(),
            "equity": str(self.equity),
            "drawdown": "0"
        })

        # Run simulation
        if self.config.mode == BacktestMode.VECTORIZED:
            await self._run_vectorized()
        else:
            await self._run_event_driven()

        # Calculate results
        end_time = datetime.now(timezone.utc)
        result = self._calculate_results(start_time, end_time)

        logger.info(f"Backtest completed in {result.duration_sec:.2f}s")
        logger.info(f"Return: {result.total_return_pct:.2f}%, Trades: {result.total_trades}, DD: {result.max_drawdown_pct:.2f}%")

        return result

    async def _load_data(self):
        """Load historical market data."""
        for symbol in self.config.symbols:
            logger.info(f"Loading data for {symbol}")

            # Get OHLCV data
            df = await self.data_provider(symbol, self.config.timeframe, self.config.start_date, self.config.end_date)
            if df is not None and len(df) > 0:
                self.market_data[symbol] = df

            # Get funding rates if enabled
            if self.config.funding_rate_data:
                funding_df = await self.data_provider(symbol, "funding", self.config.start_date, self.config.end_date)
                if funding_df is not None and len(funding_df) > 0:
                    self.funding_data[symbol] = funding_df

        # Align timestamps across symbols
        self._align_data()

    def _align_data(self):
        """Align data timestamps across symbols."""
        # Find common time range
        all_times = set()
        for df in self.market_data.values():
            all_times.update(df.index)

        common_times = sorted(all_times)

        # Reindex all dataframes
        for symbol, df in self.market_data.items():
            self.market_data[symbol] = df.reindex(common_times).ffill()

    async def _init_strategies(self):
        """Initialize strategy instances."""
        for symbol in self.config.symbols:
            strategy = self.strategy_factory(symbol, self.config)
            self.strategies[symbol] = strategy
            if hasattr(strategy, 'initialize'):
                await strategy.initialize()

    async def _run_event_driven(self):
        """Run event-driven simulation."""
        # Get aligned timestamps
        if not self.market_data:
            return

        first_symbol = self.config.symbols[0]
        timestamps = self.market_data[first_symbol].index

        last_day = None
        daily_start_equity = self.equity

        for i, timestamp in enumerate(timestamps):
            self.current_time = timestamp

            # Get current bar data for all symbols
            bar_data = {}
            for symbol in self.config.symbols:
                if symbol in self.market_data and timestamp in self.market_data[symbol].index:
                    bar_data[symbol] = self.market_data[symbol].loc[timestamp]

            if not bar_data:
                continue

            # Process funding
            if self.config.funding_rate_data:
                await self._process_funding(bar_data)

            # Update positions
            await self._update_positions(bar_data)

            # Check liquidations
            if self.config.liquidation_simulation:
                await self._check_liquidations(bar_data)

            # Generate signals
            await self._generate_signals(bar_data)

            # Execute orders
            await self._execute_orders(bar_data)

            # Update equity
            self._update_equity(bar_data)

            # Record equity curve
            if self.config.save_equity_curve:
                self._record_equity_point()

            # Daily returns
            current_day = timestamp.date()
            if last_day is not None and current_day != last_day:
                daily_return = (self.equity - daily_start_equity) / daily_start_equity
                self.daily_returns.append({
                    "date": last_day.isoformat(),
                    "return": str(daily_return)
                })
                daily_start_equity = self.equity
            last_day = current_day

            # Callback
            if self.on_bar:
                await self.on_bar(timestamp, bar_data, self.equity)

            # Progress log
            if i % 1000 == 0:
                logger.debug(f"Processed {i}/{len(timestamps)} bars, Equity: {self.equity}")

    async def _run_vectorized(self):
        """Run vectorized backtest (fast, for simple strategies)."""
        # This is a simplified vectorized approach
        # In practice, you'd implement full vectorized backtesting here
        logger.warning("Vectorized mode not fully implemented, falling back to event-driven")
        await self._run_event_driven()

    async def _process_funding(self, bar_data: Dict):
        """Process funding payments."""
        for symbol, bar in bar_data.items():
            if symbol in self.funding_data and self.current_time in self.funding_data[symbol].index:
                funding_rate = Decimal(str(self.funding_data[symbol].loc[self.current_time, "funding_rate"]))

                # Find positions for this symbol
                for pos_id, position in list(self.positions.items()):
                    if position.symbol == symbol:
                        notional = position.size * position.entry_price
                        funding_pnl = notional * funding_rate
                        position.funding_paid += funding_pnl
                        self.total_funding += funding_pnl
                        self.equity += funding_pnl

    async def _update_positions(self, bar_data: Dict):
        """Update position PnL."""
        for pos_id, position in self.positions.items():
            symbol = position.symbol
            if symbol not in bar_data:
                continue

            bar = bar_data[symbol]
            current_price = Decimal(str(bar["close"]))

            # Calculate unrealized PnL
            if position.side == "long":
                position.unrealized_pnl = (current_price - position.entry_price) * position.size
            else:
                position.unrealized_pnl = (position.entry_price - current_price) * position.size

            # Update trailing stop
            if position.trailing_stop and not position.trailing_activated:
                if position.side == "long":
                    if current_price >= position.entry_price + position.trailing_stop:
                        position.trailing_activated = True
                        position.stop_loss = max(position.stop_loss or Decimal("0"), current_price - position.trailing_stop)
                else:
                    if current_price <= position.entry_price - position.trailing_stop:
                        position.trailing_activated = True
                        position.stop_loss = min(position.stop_loss or Decimal("Infinity"), current_price + position.trailing_stop)

            elif position.trailing_stop and position.trailing_activated:
                if position.side == "long":
                    position.stop_loss = max(position.stop_loss or Decimal("0"), current_price - position.trailing_stop)
                else:
                    position.stop_loss = min(position.stop_loss or Decimal("Infinity"), current_price + position.trailing_stop)

    async def _check_liquidations(self, bar_data: Dict):
        """Check for liquidations."""
        for pos_id, position in list(self.positions.items()):
            symbol = position.symbol
            if symbol not in bar_data:
                continue

            bar = bar_data[symbol]
            current_price = Decimal(str(bar["close"]))

            # Check stop loss
            if position.stop_loss:
                if position.side == "long" and current_price <= position.stop_loss:
                    await self._liquidate_position(pos_id, position.stop_loss, "stop_loss", bar_data)
                elif position.side == "short" and current_price >= position.stop_loss:
                    await self._liquidate_position(pos_id, position.stop_loss, "stop_loss", bar_data)

            # Check take profit
            if position.take_profit:
                if position.side == "long" and current_price >= position.take_profit:
                    await self._liquidate_position(pos_id, position.take_profit, "take_profit", bar_data)
                elif position.side == "short" and current_price <= position.take_profit:
                    await self._liquidate_position(pos_id, position.take_profit, "take_profit", bar_data)

            # Check margin
            notional = position.size * current_price
            margin_ratio = (position.size * position.entry_price + position.unrealized_pnl) / notional
            if margin_ratio < self.config.maintenance_margin_pct:
                await self._liquidate_position(pos_id, current_price, "liquidation", bar_data)

    async def _liquidate_position(self, pos_id: str, price: Decimal, reason: str, bar_data: Dict):
        """Liquidate a position."""
        position = self.positions.pop(pos_id, None)
        if not position:
            return

        # Calculate PnL
        if position.side == "long":
            pnl = (price - position.entry_price) * position.size
        else:
            pnl = (position.entry_price - price) * position.size

        # Fees
        fees = position.size * price * self.config.taker_fee_bps / Decimal("10000")
        pnl -= fees

        # Update equity
        self.equity += pnl - fees
        self.total_fees += fees

        # Record trade
        trade = {
            "trade_id": f"trade_{pos_id}",
            "symbol": position.symbol,
            "side": "sell" if position.side == "long" else "buy",
            "quantity": str(position.size),
            "entry_price": str(position.entry_price),
            "exit_price": str(price),
            "entry_time": position.entry_time.isoformat() if hasattr(position, 'entry_time') else self.current_time.isoformat(),
            "exit_time": self.current_time.isoformat(),
            "pnl": str(pnl),
            "fees": str(fees),
            "strategy": position.strategy,
            "exit_reason": reason,
            "duration_sec": int((self.current_time - position.entry_time).total_seconds()) if hasattr(position, 'entry_time') else 0
        }

        self.trades.append(trade)

        if self.on_trade:
            await self.on_trade(trade)

    async def _generate_signals(self, bar_data: Dict):
        """Generate trading signals from strategies."""
        for symbol, strategy in self.strategies.items():
            if symbol not in bar_data:
                continue

            bar = bar_data[symbol]

            # Get signal from strategy
            if hasattr(strategy, 'on_bar'):
                signal = await strategy.on_bar(bar, self.current_time)
            elif hasattr(strategy, 'generate_signal'):
                signal = await strategy.generate_signal(bar, self.current_time)
            else:
                continue

            if signal:
                await self._process_signal(symbol, signal, bar)

    async def _process_signal(self, symbol: str, signal: Dict, bar: pd.Series):
        """Process a trading signal."""
        action = signal.get("action")  # "open", "close", "reduce", "increase"
        side = signal.get("side")  # "long", "short"
        size = Decimal(str(signal.get("size", 0)))
        price = Decimal(str(signal.get("price", bar["close"])))
        stop_loss = Decimal(str(signal["stop_loss"])) if signal.get("stop_loss") else None
        take_profit = Decimal(str(signal["take_profit"])) if signal.get("take_profit") else None
        trailing_stop = Decimal(str(signal["trailing_stop"])) if signal.get("trailing_stop") else None
        strategy_name = signal.get("strategy", "unknown")

        # Apply slippage
        slippage = self._calculate_slippage(size, price, side)
        if side == "long" and action in ["open", "increase"]:
            price *= (Decimal("1") + slippage / Decimal("10000"))
        elif side == "short" and action in ["open", "increase"]:
            price *= (Decimal("1") - slippage / Decimal("10000"))

        self.total_slippage += size * price * slippage / Decimal("10000")

        # Risk check
        if self.risk_manager:
            allowed, reason = await self.risk_manager.check_order(
                symbol, side, size, price, self.equity, self.positions
            )
            if not allowed:
                logger.debug(f"Order rejected by risk: {reason}")
                return

        if action == "open":
            await self._open_position(symbol, side, size, price, strategy_name, stop_loss, take_profit, trailing_stop)
        elif action == "close":
            await self._close_position(symbol, price, strategy_name)
        elif action == "reduce":
            await self._reduce_position(symbol, size, price, strategy_name)
        elif action == "increase":
            await self._increase_position(symbol, side, size, price, strategy_name)

    async def _open_position(self, symbol: str, side: str, size: Decimal, price: Decimal,
                            strategy: str, stop_loss: Optional[Decimal], take_profit: Optional[Decimal],
                            trailing_stop: Optional[Decimal]):
        """Open new position."""
        # Check max position size
        notional = size * price
        max_notional = self.equity * self.config.max_position_size_pct
        if notional > max_notional:
            size = max_notional / price
            notional = max_notional
            if size <= 0:
                return

        # Check total exposure
        total_exposure = sum(p.size * p.entry_price for p in self.positions.values())
        max_exposure = self.equity * self.config.max_total_exposure_pct
        if total_exposure + notional > max_exposure:
            return

        # Fees
        fees = notional * self.config.taker_fee_bps / Decimal("10000")
        self.total_fees += fees
        self.equity -= fees

        # Create position
        position_id = f"pos_{symbol}_{strategy}_{self.current_time.timestamp()}"
        position = type('Position', (), {
            'position_id': position_id,
            'symbol': symbol,
            'side': side,
            'size': size,
            'entry_price': price,
            'strategy': strategy,
            'entry_time': self.current_time,
            'stop_loss': stop_loss,
            'take_profit': take_profit,
            'trailing_stop': trailing_stop,
            'trailing_activated': False,
            'unrealized_pnl': Decimal("0"),
            'funding_paid': Decimal("0"),
            'fees_paid': fees
        })()

        self.positions[position_id] = position

        if self.on_order:
            await self.on_order({
                "action": "open",
                "position_id": position_id,
                "symbol": symbol,
                "side": side,
                "size": str(size),
                "price": str(price)
            })

    async def _close_position(self, symbol: str, price: Decimal, strategy: str):
        """Close all positions for symbol/strategy."""
        for pos_id, position in list(self.positions.items()):
            if position.symbol == symbol and position.strategy == strategy:
                await self._liquidate_position(pos_id, price, "signal_close", {symbol: type('Bar', (), {'close': str(price)})()})

    async def _reduce_position(self, symbol: str, size: Decimal, price: Decimal, strategy: str):
        """Reduce position size."""
        for pos_id, position in list(self.positions.items()):
            if position.symbol == symbol and position.strategy == strategy:
                reduce_size = min(size, position.size)
                # Partially close
                await self._liquidate_position(pos_id, price, "signal_reduce", {symbol: type('Bar', (), {'close': str(price)})()})
                # Re-open remaining (simplified)
                break

    async def _increase_position(self, symbol: str, side: str, size: Decimal, price: Decimal, strategy: str):
        """Increase position size."""
        # Find existing position
        for pos_id, position in self.positions.items():
            if position.symbol == symbol and position.strategy == strategy and position.side == side:
                # Average entry price
                total_value = position.entry_price * position.size + price * size
                position.entry_price = total_value / (position.size + size)
                position.size += size

                # Fees
                fees = size * price * self.config.taker_fee_bps / Decimal("10000")
                self.total_fees += fees
                self.equity -= fees
                break

    async def _execute_orders(self, bar_data: Dict):
        """Execute pending orders (for limit/stop orders)."""
        # In a full implementation, this would handle limit/stop orders
        # For now, we only handle market orders via signals
        pass

    def _calculate_slippage(self, size: Decimal, price: Decimal, side: str) -> Decimal:
        """Calculate slippage in basis points."""
        notional = size * price

        if self.config.slippage_model == "fixed":
            return self.config.slippage_bps
        elif self.config.slippage_model == "linear":
            # Estimate ADV from data (simplified)
            adv = Decimal("1000000")  # $1M daily volume
            participation = notional / adv
            return self.config.slippage_bps * (Decimal("1") + participation * Decimal("100"))
        elif self.config.slippage_model == "sqrt":
            adv = Decimal("1000000")
            participation = notional / adv
            return self.config.slippage_bps * (Decimal("1") + participation.sqrt() * Decimal("10"))

        return self.config.slippage_bps

    def _update_equity(self, bar_data: Dict):
        """Update total equity."""
        # Equity = cash + unrealized PnL
        unrealized = sum(p.unrealized_pnl for p in self.positions.values())
        # Simplified: equity tracks total value
        self.equity = self.config.initial_capital + sum(
            float(t.get("pnl", 0)) for t in self.trades
        ) - float(self.total_fees) + float(self.total_funding) + float(unrealized)
        self.equity = Decimal(str(self.equity))

        # Update drawdown
        if self.equity > self.peak_equity:
            self.peak_equity = self.equity
        dd = self.peak_equity - self.equity
        if dd > self.max_drawdown:
            self.max_drawdown = dd

    def _record_equity_point(self):
        """Record equity curve point."""
        dd = self.peak_equity - self.equity
        dd_pct = float(dd / self.peak_equity) if self.peak_equity > 0 else 0

        self.equity_curve.append({
            "timestamp": self.current_time.isoformat(),
            "equity": str(self.equity),
            "drawdown": str(dd),
            "drawdown_pct": dd_pct
        })

    def _calculate_results(self, start_time: datetime, end_time: datetime) -> BacktestResult:
        """Calculate final backtest results."""
        duration = (end_time - start_time).total_seconds()

        # Basic metrics
        total_return = self.equity - self.config.initial_capital
        total_return_pct = float(total_return / self.config.initial_capital * 100)

        # Annualized return
        days = (self.config.end_date - self.config.start_date).days
        if days > 0:
            annualized_return = float(total_return / self.config.initial_capital) * 365 / days * 100
        else:
            annualized_return = 0

        # Trade metrics
        winning = [t for t in self.trades if Decimal(t["pnl"]) > 0]
        losing = [t for t in self.trades if Decimal(t["pnl"]) < 0]

        total_trades = len(self.trades)
        winning_trades = len(winning)
        losing_trades = len(losing)
        win_rate = winning_trades / total_trades if total_trades > 0 else 0

        gross_profit = sum(Decimal(t["pnl"]) for t in winning)
        gross_loss = abs(sum(Decimal(t["pnl"]) for t in losing))
        profit_factor = float(gross_profit / gross_loss) if gross_loss > 0 else float('inf')

        avg_win = gross_profit / winning_trades if winning_trades > 0 else Decimal("0")
        avg_loss = gross_loss / losing_trades if losing_trades > 0 else Decimal("0")
        expectancy = (gross_profit - gross_loss) / total_trades if total_trades > 0 else Decimal("0")

        # Risk metrics
        max_drawdown_pct = float(self.max_drawdown / self.peak_equity * 100) if self.peak_equity > 0 else 0

        # Sharpe/Sortino from daily returns
        sharpe = 0
        sortino = 0
        calmar = 0
        volatility = 0

        if self.daily_returns:
            returns = [float(r["return"]) for r in self.daily_returns]
            if len(returns) > 1:
                avg_ret = np.mean(returns)
                std_ret = np.std(returns)
                volatility = std_ret * np.sqrt(252) * 100

                if std_ret > 0:
                    sharpe = avg_ret / std_ret * np.sqrt(252)

                downside = [r for r in returns if r < 0]
                if len(downside) > 1:
                    downside_std = np.std(downside)
                    if downside_std > 0:
                        sortino = avg_ret / downside_std * np.sqrt(252)

                if max_drawdown_pct > 0:
                    calmar = (avg_ret * 252) / (max_drawdown_pct / 100)

        # Leverage
        max_leverage = Decimal("0")
        avg_leverage = Decimal("0")
        if self.positions:
            leverages = []
            for p in self.positions.values():
                notional = p.size * p.entry_price
                lev = notional / self.equity if self.equity > 0 else Decimal("0")
                leverages.append(lev)
            max_leverage = max(leverages) if leverages else Decimal("0")
            avg_leverage = sum(leverages) / len(leverages) if leverages else Decimal("0")

        # Monthly returns
        monthly = defaultdict(Decimal)
        for t in self.trades:
            exit_time = datetime.fromisoformat(t["exit_time"])
            month_key = exit_time.strftime("%Y-%m")
            monthly[month_key] += Decimal(t["pnl"])

        # By strategy/symbol
        by_strategy = defaultdict(lambda: {"trades": 0, "pnl": Decimal("0")})
        by_symbol = defaultdict(lambda: {"trades": 0, "pnl": Decimal("0")})

        for t in self.trades:
            by_strategy[t["strategy"]]["trades"] += 1
            by_strategy[t["strategy"]]["pnl"] += Decimal(t["pnl"])
            by_symbol[t["symbol"]]["trades"] += 1
            by_symbol[t["symbol"]]["pnl"] += Decimal(t["pnl"])

        return BacktestResult(
            config=self.config,
            start_time=start_time,
            end_time=end_time,
            duration_sec=duration,
            initial_capital=self.config.initial_capital,
            final_equity=self.equity,
            total_return=total_return,
            total_return_pct=total_return_pct,
            annualized_return=annualized_return,
            total_trades=total_trades,
            winning_trades=winning_trades,
            losing_trades=losing_trades,
            win_rate=win_rate,
            profit_factor=profit_factor,
            avg_win=avg_win,
            avg_loss=avg_loss,
            expectancy=expectancy,
            max_drawdown=self.max_drawdown,
            max_drawdown_pct=max_drawdown_pct,
            sharpe_ratio=sharpe,
            sortino_ratio=sortino,
            calmar_ratio=calmar,
            volatility=volatility,
            trades=self.trades if self.config.save_trades else [],
            equity_curve=self.equity_curve if self.config.save_equity_curve else [],
            daily_returns=self.daily_returns,
            monthly_returns=dict(monthly),
            by_strategy={k: {"trades": v["trades"], "pnl": str(v["pnl"])} for k, v in by_strategy.items()},
            by_symbol={k: {"trades": v["trades"], "pnl": str(v["pnl"])} for k, v in by_symbol.items()},
            total_fees=self.total_fees,
            total_funding=self.total_funding,
            total_slippage=self.total_slippage,
            max_leverage_used=max_leverage,
            avg_leverage=avg_leverage
        )


async def run_backtest(
    config: BacktestConfig,
    data_provider: Callable,
    strategy_factory: Callable,
    **kwargs
) -> BacktestResult:
    """Convenience function to run backtest."""
    engine = BacktestEngine(config, data_provider, strategy_factory, **kwargs)
    return await engine.run()