"""
Strategy Base Classes for Crypto Futures.
Base classes and interfaces for trading strategies.
"""
import logging
from typing import Dict, List, Optional, Any, Callable
from dataclasses import dataclass, field
from enum import Enum
from datetime import datetime, timezone
from decimal import Decimal
from abc import ABC, abstractmethod
import uuid

logger = logging.getLogger(__name__)


class SignalAction(Enum):
    """Signal action types."""
    OPEN_LONG = "open_long"
    OPEN_SHORT = "open_short"
    CLOSE_LONG = "close_long"
    CLOSE_SHORT = "close_short"
    REDUCE_LONG = "reduce_long"
    REDUCE_SHORT = "reduce_short"
    INCREASE_LONG = "increase_long"
    INCREASE_SHORT = "increase_short"
    NO_ACTION = "no_action"


class SignalStrength(Enum):
    """Signal strength."""
    WEAK = 1
    MODERATE = 2
    STRONG = 3
    VERY_STRONG = 4


@dataclass
class Signal:
    """Trading signal."""
    action: SignalAction
    symbol: str
    strategy: str
    strength: SignalStrength = SignalStrength.MODERATE
    size: Optional[Decimal] = None  # If None, use risk manager sizing
    price: Optional[Decimal] = None  # If None, use market price
    stop_loss: Optional[Decimal] = None
    take_profit: Optional[Decimal] = None
    trailing_stop: Optional[Decimal] = None
    reduce_only: bool = False
    post_only: bool = False
    time_in_force: str = "gtc"
    metadata: Dict = field(default_factory=dict)
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    signal_id: str = field(default_factory=lambda: f"sig_{uuid.uuid4().hex[:12]}")

    def to_dict(self) -> Dict:
        return {
            "signal_id": self.signal_id,
            "action": self.action.value,
            "symbol": self.symbol,
            "strategy": self.strategy,
            "strength": self.strength.value,
            "size": str(self.size) if self.size else None,
            "price": str(self.price) if self.price else None,
            "stop_loss": str(self.stop_loss) if self.stop_loss else None,
            "take_profit": str(self.take_profit) if self.take_profit else None,
            "trailing_stop": str(self.trailing_stop) if self.trailing_stop else None,
            "reduce_only": self.reduce_only,
            "post_only": self.post_only,
            "time_in_force": self.time_in_force,
            "metadata": self.metadata,
            "timestamp": self.timestamp.isoformat()
        }

    @classmethod
    def open_long(cls, symbol: str, strategy: str, **kwargs) -> "Signal":
        return cls(action=SignalAction.OPEN_LONG, symbol=symbol, strategy=strategy, **kwargs)

    @classmethod
    def open_short(cls, symbol: str, strategy: str, **kwargs) -> "Signal":
        return cls(action=SignalAction.OPEN_SHORT, symbol=symbol, strategy=strategy, **kwargs)

    @classmethod
    def close_long(cls, symbol: str, strategy: str, **kwargs) -> "Signal":
        return cls(action=SignalAction.CLOSE_LONG, symbol=symbol, strategy=strategy, reduce_only=True, **kwargs)

    @classmethod
    def close_short(cls, symbol: str, strategy: str, **kwargs) -> "Signal":
        return cls(action=SignalAction.CLOSE_SHORT, symbol=symbol, strategy=strategy, reduce_only=True, **kwargs)

    @classmethod
    def no_action(cls, symbol: str, strategy: str, **kwargs) -> "Signal":
        return cls(action=SignalAction.NO_ACTION, symbol=symbol, strategy=strategy, **kwargs)


@dataclass
class MarketData:
    """Market data snapshot."""
    symbol: str
    timestamp: datetime
    open: Decimal
    high: Decimal
    low: Decimal
    close: Decimal
    volume: Decimal
    bid: Optional[Decimal] = None
    ask: Optional[Decimal] = None
    bid_size: Optional[Decimal] = None
    ask_size: Optional[Decimal] = None
    funding_rate: Optional[Decimal] = None
    open_interest: Optional[Decimal] = None
    metadata: Dict = field(default_factory=dict)

    @property
    def mid(self) -> Decimal:
        if self.bid and self.ask:
            return (self.bid + self.ask) / 2
        return self.close

    @property
    def spread(self) -> Decimal:
        if self.bid and self.ask:
            return self.ask - self.bid
        return Decimal("0")

    def to_dict(self) -> Dict:
        return {
            "symbol": self.symbol,
            "timestamp": self.timestamp.isoformat(),
            "open": str(self.open),
            "high": str(self.high),
            "low": str(self.low),
            "close": str(self.close),
            "volume": str(self.volume),
            "bid": str(self.bid) if self.bid else None,
            "ask": str(self.ask) if self.ask else None,
            "bid_size": str(self.bid_size) if self.bid_size else None,
            "ask_size": str(self.ask_size) if self.ask_size else None,
            "funding_rate": str(self.funding_rate) if self.funding_rate else None,
            "open_interest": str(self.open_interest) if self.open_interest else None,
            "metadata": self.metadata
        }


@dataclass
class StrategyConfig:
    """Strategy configuration."""
    name: str
    symbols: List[str]
    timeframe: str = "1h"

    # Position sizing
    max_position_size_pct: Decimal = Decimal("0.1")
    max_leverage: Decimal = Decimal("10")

    # Risk
    stop_loss_pct: Optional[Decimal] = None
    take_profit_pct: Optional[Decimal] = None
    trailing_stop_pct: Optional[Decimal] = None

    # Filters
    min_volume: Decimal = Decimal("0")
    max_spread_bps: Decimal = Decimal("50")
    allowed_sessions: List[str] = field(default_factory=list)  # e.g., ["asia", "europe", "us"]

    # Parameters (strategy-specific)
    parameters: Dict = field(default_factory=dict)

    # State
    enabled: bool = True
    paper_trading: bool = True


class StrategyBase(ABC):
    """
    Base class for all trading strategies.
    """

    def __init__(self, config: StrategyConfig):
        self.config = config
        self.name = config.name
        self.symbols = config.symbols
        self.enabled = config.enabled
        self.paper_trading = config.paper_trading

        # State
        self.current_positions: Dict[str, Any] = {}  # symbol -> position info
        self.pending_signals: List[Signal] = []
        self.last_signal_time: Dict[str, datetime] = {}

        # Data
        self.market_data: Dict[str, MarketData] = {}
        self.indicators: Dict[str, Any] = {}

        # Performance
        self.trades_count = 0
        self.wins = 0
        self.losses = 0
        self.total_pnl = Decimal("0")

        # Callbacks
        self.on_signal: Optional[Callable] = None
        self.on_position_open: Optional[Callable] = None
        self.on_position_close: Optional[Callable] = None

    @abstractmethod
    async def initialize(self):
        """Initialize strategy (load data, calculate indicators, etc.)."""
        pass

    @abstractmethod
    async def on_bar(self, market_data: MarketData) -> Optional[Signal]:
        """Process new bar data and return signal if any."""
        pass

    @abstractmethod
    async def on_tick(self, market_data: MarketData) -> Optional[Signal]:
        """Process tick data (optional, for high-frequency strategies)."""
        pass

    async def on_funding(self, symbol: str, funding_rate: Decimal):
        """Handle funding rate update."""
        pass

    async def on_order_fill(self, signal: Signal, fill_price: Decimal, fill_size: Decimal):
        """Handle order fill notification."""
        pass

    async def on_position_update(self, symbol: str, position: Any):
        """Handle position update."""
        self.current_positions[symbol] = position

    def update_market_data(self, market_data: MarketData):
        """Update internal market data."""
        self.market_data[market_data.symbol] = market_data

    def get_market_data(self, symbol: str) -> Optional[MarketData]:
        """Get latest market data for symbol."""
        return self.market_data.get(symbol)

    def get_position(self, symbol: str) -> Optional[Any]:
        """Get current position for symbol."""
        return self.current_positions.get(symbol)

    def has_position(self, symbol: str) -> bool:
        """Check if strategy has position in symbol."""
        return symbol in self.current_positions

    def get_position_side(self, symbol: str) -> Optional[str]:
        """Get position side for symbol."""
        pos = self.current_positions.get(symbol)
        if pos:
            return getattr(pos, 'side', None)
        return None

    def can_open_position(self, symbol: str) -> bool:
        """Check if strategy can open new position."""
        if not self.enabled:
            return False
        if self.has_position(symbol):
            return False
        return True

    def get_signal_cooldown(self, symbol: str, cooldown_sec: int = 60) -> bool:
        """Check if enough time passed since last signal."""
        last_time = self.last_signal_time.get(symbol)
        if last_time:
            elapsed = (datetime.now(timezone.utc) - last_time).total_seconds()
            return elapsed >= cooldown_sec
        return True

    def record_signal(self, signal: Signal):
        """Record signal timestamp."""
        self.last_signal_time[signal.symbol] = signal.timestamp
        self.pending_signals.append(signal)

    def clear_pending_signals(self):
        """Clear pending signals."""
        self.pending_signals.clear()

    def get_pending_signals(self) -> List[Signal]:
        """Get pending signals."""
        return self.pending_signals.copy()

    def record_trade(self, pnl: Decimal):
        """Record trade result."""
        self.trades_count += 1
        self.total_pnl += pnl
        if pnl > 0:
            self.wins += 1
        else:
            self.losses += 1

    def get_stats(self) -> Dict:
        """Get strategy statistics."""
        win_rate = self.wins / self.trades_count if self.trades_count > 0 else 0
        return {
            "name": self.name,
            "enabled": self.enabled,
            "trades": self.trades_count,
            "wins": self.wins,
            "losses": self.losses,
            "win_rate": win_rate,
            "total_pnl": str(self.total_pnl),
            "symbols": self.symbols,
            "current_positions": list(self.current_positions.keys())
        }

    def enable(self):
        """Enable strategy."""
        self.enabled = True

    def disable(self):
        """Disable strategy."""
        self.enabled = False

    def update_config(self, **kwargs):
        """Update strategy configuration."""
        for key, value in kwargs.items():
            if hasattr(self.config, key):
                setattr(self.config, key, value)
            if key in self.config.parameters:
                self.config.parameters[key] = value


class MultiSymbolStrategy(StrategyBase):
    """
    Base class for strategies that trade multiple symbols simultaneously.
    """

    def __init__(self, config: StrategyConfig):
        super().__init__(config)
        self.symbol_states: Dict[str, Dict] = {}

    async def initialize(self):
        for symbol in self.symbols:
            self.symbol_states[symbol] = {}
        await self._initialize_all()

    @abstractmethod
    async def _initialize_all(self):
        """Initialize all symbols."""
        pass

    async def on_bar(self, market_data: MarketData) -> Optional[Signal]:
        symbol = market_data.symbol
        self.update_market_data(market_data)

        # Update symbol state
        await self._update_symbol_state(symbol, market_data)

        # Generate signal for this symbol
        signal = await self._generate_signal(symbol, market_data)

        return signal

    @abstractmethod
    async def _update_symbol_state(self, symbol: str, market_data: MarketData):
        """Update internal state for a symbol."""
        pass

    @abstractmethod
    async def _generate_signal(self, symbol: str, market_data: MarketData) -> Optional[Signal]:
        """Generate signal for a symbol."""
        pass

    def get_symbol_state(self, symbol: str) -> Dict:
        """Get state for a symbol."""
        return self.symbol_states.get(symbol, {})


class IndicatorMixin:
    """Mixin for technical indicator calculations."""

    def sma(self, prices: List[Decimal], period: int) -> List[Optional[Decimal]]:
        """Simple Moving Average."""
        if len(prices) < period:
            return [None] * len(prices)

        result = [None] * (period - 1)
        for i in range(period - 1, len(prices)):
            result.append(sum(prices[i-period+1:i+1]) / period)
        return result

    def ema(self, prices: List[Decimal], period: int) -> List[Optional[Decimal]]:
        """Exponential Moving Average."""
        if len(prices) < period:
            return [None] * len(prices)

        multiplier = Decimal("2") / (period + 1)
        result = [None] * (period - 1)

        # First EMA is SMA
        first_ema = sum(prices[:period]) / period
        result.append(first_ema)

        for i in range(period, len(prices)):
            ema = prices[i] * multiplier + result[-1] * (Decimal("1") - multiplier)
            result.append(ema)

        return result

    def rsi(self, prices: List[Decimal], period: int = 14) -> List[Optional[Decimal]]:
        """Relative Strength Index."""
        if len(prices) < period + 1:
            return [None] * len(prices)

        gains = []
        losses = []

        for i in range(1, len(prices)):
            change = prices[i] - prices[i-1]
            gains.append(max(change, Decimal("0")))
            losses.append(max(-change, Decimal("0")))

        result = [None] * period

        # First average
        avg_gain = sum(gains[:period]) / period
        avg_loss = sum(losses[:period]) / period

        if avg_loss == 0:
            result.append(Decimal("100"))
        else:
            rs = avg_gain / avg_loss
            result.append(Decimal("100") - Decimal("100") / (Decimal("1") + rs))

        # Subsequent values
        for i in range(period, len(gains)):
            avg_gain = (avg_gain * (period - 1) + gains[i]) / period
            avg_loss = (avg_loss * (period - 1) + losses[i]) / period

            if avg_loss == 0:
                result.append(Decimal("100"))
            else:
                rs = avg_gain / avg_loss
                result.append(Decimal("100") - Decimal("100") / (Decimal("1") + rs))

        return result

    def macd(self, prices: List[Decimal], fast: int = 12, slow: int = 26, signal: int = 9) -> Dict:
        """MACD indicator."""
        ema_fast = self.ema(prices, fast)
        ema_slow = self.ema(prices, slow)

        macd_line = []
        for i in range(len(prices)):
            if ema_fast[i] is not None and ema_slow[i] is not None:
                macd_line.append(ema_fast[i] - ema_slow[i])
            else:
                macd_line.append(None)

        signal_line = self.ema([m for m in macd_line if m is not None], signal)
        # Pad signal line
        signal_line = [None] * (len(macd_line) - len(signal_line)) + signal_line

        histogram = []
        for i in range(len(macd_line)):
            if macd_line[i] is not None and signal_line[i] is not None:
                histogram.append(macd_line[i] - signal_line[i])
            else:
                histogram.append(None)

        return {
            "macd": macd_line,
            "signal": signal_line,
            "histogram": histogram
        }

    def bollinger_bands(self, prices: List[Decimal], period: int = 20, std_dev: int = 2) -> Dict:
        """Bollinger Bands."""
        sma = self.sma(prices, period)

        upper = []
        lower = []

        for i in range(len(prices)):
            if i < period - 1:
                upper.append(None)
                lower.append(None)
            else:
                window = prices[i-period+1:i+1]
                mean = sum(window) / period
                variance = sum((p - mean) ** 2 for p in window) / period
                std = variance.sqrt()

                upper.append(mean + std * std_dev)
                lower.append(mean - std * std_dev)

        return {
            "upper": upper,
            "middle": sma,
            "lower": lower
        }

    def atr(self, highs: List[Decimal], lows: List[Decimal], closes: List[Decimal], period: int = 14) -> List[Optional[Decimal]]:
        """Average True Range."""
        if len(highs) < period + 1:
            return [None] * len(highs)

        tr_values = [None]  # First TR is undefined

        for i in range(1, len(highs)):
            tr1 = highs[i] - lows[i]
            tr2 = abs(highs[i] - closes[i-1])
            tr3 = abs(lows[i] - closes[i-1])
            tr_values.append(max(tr1, tr2, tr3))

        # SMA of TR
        atr = [None] * period
        first_atr = sum(tr_values[1:period+1]) / period
        atr.append(first_atr)

        for i in range(period + 1, len(tr_values)):
            atr_val = (atr[-1] * (period - 1) + tr_values[i]) / period
            atr.append(atr_val)

        return atr

    def stoch_rsi(self, prices: List[Decimal], period: int = 14, smooth_k: int = 3, smooth_d: int = 3) -> Dict:
        """Stochastic RSI."""
        rsi_values = self.rsi(prices, period)

        stoch_k = []
        stoch_d = []

        for i in range(len(rsi_values)):
            if i < period:
                stoch_k.append(None)
                stoch_d.append(None)
            else:
                window = [r for r in rsi_values[i-period:i+1] if r is not None]
                if window:
                    min_rsi = min(window)
                    max_rsi = max(window)
                    if max_rsi != min_rsi:
                        k = (rsi_values[i] - min_rsi) / (max_rsi - min_rsi) * 100
                    else:
                        k = Decimal("50")
                    stoch_k.append(k)
                else:
                    stoch_k.append(None)

        # Smooth K
        stoch_k_smooth = self.sma([k for k in stoch_k if k is not None], smooth_k)
        stoch_k_smooth = [None] * (len(stoch_k) - len(stoch_k_smooth)) + stoch_k_smooth

        # Smooth D
        stoch_d = self.sma([d for d in stoch_k_smooth if d is not None], smooth_d)
        stoch_d = [None] * (len(stoch_k) - len(stoch_d)) + stoch_d

        return {
            "k": stoch_k_smooth,
            "d": stoch_d
        }


# Convenience function for creating strategies
def create_strategy(strategy_class: type, config: StrategyConfig, **kwargs) -> StrategyBase:
    """Factory function to create strategy instance."""
    return strategy_class(config, **kwargs)