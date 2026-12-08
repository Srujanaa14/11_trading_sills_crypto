"""
Funding-Aware Exit Planner for Crypto Futures.
Adapted from day-trader-skill's trader-exit.
Handles ATR-based stops, R-targets, funding-aware TP/SL adjustments.
"""
import logging
from typing import List, Dict, Optional, Any, Tuple
from dataclasses import dataclass, field
from enum import Enum
import pandas as pd
import numpy as np
from datetime import datetime, timezone, timedelta

from data.regime import Regime
from data.symbols import SymbolInfo
from skills.entry import EntryOrder, EntrySignal

logger = logging.getLogger(__name__)


class ExitSignal(Enum):
    """Exit signal types."""
    STOP_LOSS = "stop_loss"
    TAKE_PROFIT_1 = "take_profit_1"
    TAKE_PROFIT_2 = "take_profit_2"
    TRAILING_STOP = "trailing_stop"
    REGIME_CHANGE = "regime_change"
    FUNDING_AVOIDANCE = "funding_avoidance"
    TIME_EXIT = "time_exit"
    MANUAL = "manual"


class ExitStatus(Enum):
    """Exit order status."""
    PENDING = "pending"
    FILLED = "filled"
    CANCELLED = "cancelled"
    EXPIRED = "expired"


@dataclass
class ExitOrder:
    """An exit order for a position."""
    id: str
    symbol: str
    entry_order_id: str
    signal: ExitSignal
    direction: int  # 1 long, -1 short
    exit_price: float
    quantity: float
    status: ExitStatus = ExitStatus.PENDING
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    filled_at: Optional[datetime] = None
    filled_price: Optional[float] = None
    metadata: Dict = field(default_factory=dict)

    def to_dict(self) -> Dict:
        return {
            "id": self.id,
            "symbol": self.symbol,
            "entry_order_id": self.entry_order_id,
            "signal": self.signal.value,
            "direction": "LONG" if self.direction == 1 else "SHORT",
            "exit_price": self.exit_price,
            "quantity": self.quantity,
            "status": self.status.value,
            "created_at": self.created_at.isoformat(),
            "filled_at": self.filled_at.isoformat() if self.filled_at else None,
            "filled_price": self.filled_price,
            "metadata": self.metadata
        }


@dataclass
class Position:
    """Active position with exit management."""
    entry_order: EntryOrder
    entry_price: float
    entry_time: datetime
    quantity: float
    leverage: int
    direction: int

    # Exit levels
    stop_loss: float
    take_profit_1: float
    take_profit_2: float
    trailing_stop: Optional[float] = None

    # State
    tp1_filled: bool = False
    tp2_filled: bool = False
    breakeven_moved: bool = False
    highest_price: float = 0
    lowest_price: float = float('inf')

    # Funding
    next_funding_time: Optional[datetime] = None
    funding_rate: float = 0.0

    def unrealized_pnl(self, current_price: float) -> float:
        """Calculate unrealized PnL."""
        if self.direction == 1:
            return (current_price - self.entry_price) * self.quantity
        else:
            return (self.entry_price - current_price) * self.quantity

    def unrealized_pnl_pct(self, current_price: float) -> float:
        """Calculate unrealized PnL as percentage of margin."""
        margin = self.entry_price * self.quantity / self.leverage
        if margin == 0:
            return 0
        return self.unrealized_pnl(current_price) / margin

    def r_multiple(self, current_price: float) -> float:
        """Current R-multiple."""
        R = abs(self.entry_price - self.stop_loss)
        if R == 0:
            return 0
        return self.unrealized_pnl(current_price) / (R * self.quantity)


@dataclass
class ExitConfig:
    """Configuration for exit planner."""
    # Stop loss
    atr_sl_mult: float = 2.5
    min_sl_distance_pct: float = 0.001

    # Take profits
    tp1_r: float = 1.0
    tp2_r: float = 4.0
    tp1_close_pct: float = 0.5  # Close 50% at TP1

    # Trailing stop
    trail_atr_mult: float = 1.5
    trail_activation_r: float = 1.0  # Activate trailing after 1R profit

    # Breakeven
    breakeven_trigger_r: float = 1.0  # Move SL to breakeven at 1R
    breakeven_offset_bps: int = 10  # Small offset for fees

    # Funding avoidance
    avoid_funding_minutes: int = 30  # Close before funding if near
    max_funding_rate_pct: float = 0.05  # 5% funding = avoid

    # Regime change
    flatten_on_regime_change: bool = True
    regime_change_grace_bars: int = 3

    # Time-based
    max_hold_hours: int = 168  # 1 week max
    trend_max_hold_hours: int = 72  # 3 days for trend
    range_max_hold_hours: int = 24  # 1 day for grid

    # Order management
    exit_limit_offset_bps: int = 5
    order_expiry_hours: int = 2

    # Risk
    max_loss_pct: float = 0.02  # 2% max loss per position


class FundingAwareExitPlanner:
    """
    Manages exits for active positions.
    Features:
    - ATR-based initial stops
    - R-target take profits (TP1 at 1R, TP2 at 4R)
    - Breakeven stop move after TP1
    - Trailing stop after 1R profit
    - Funding rate avoidance (close before extreme funding)
    - Regime change flattening
    - Time-based exits
    """

    def __init__(
        self,
        client,  # BinanceClient
        universe,  # SymbolUniverse
        regime_detector: Any,
        config: Optional[ExitConfig] = None,
        risk_manager=None  # FuturesRiskManager
    ):
        self.client = client
        self.universe = universe
        self.regime_detector = regime_detector
        self.config = config or ExitConfig()
        self.risk_manager = risk_manager

        # State
        self._positions: Dict[str, Position] = {}  # symbol -> position
        self._exit_orders: Dict[str, List[ExitOrder]] = {}  # symbol -> orders
        self._closed_positions: List[Position] = []
        self._exit_counter = 0

        # Callbacks
        self._exit_callbacks: List[callable] = []
        self._tp1_callbacks: List[callable] = []
        self._stop_callbacks: List[callable] = []

    def add_exit_callback(self, callback: callable):
        """Add callback for exits: callback(exit_order, position)."""
        self._exit_callbacks.append(callback)

    def add_tp1_callback(self, callback: callable):
        """Add callback for TP1 hit: callback(position)."""
        self._tp1_callbacks.append(callback)

    def add_stop_callback(self, callback: callable):
        """Add callback for stop hit: callback(position)."""
        self._stop_callbacks.append(callback)

    def _generate_exit_id(self) -> str:
        """Generate unique exit order ID."""
        self._exit_counter += 1
        return f"exit_{self._exit_counter}_{int(datetime.now(timezone.utc).timestamp())}"

    # === Position Management ===

    def open_position(self, entry_order: EntryOrder, fill_price: float, fill_time: datetime):
        """Register a new position from filled entry order."""
        symbol = entry_order.symbol
        direction = entry_order.direction

        # Calculate initial stops and targets
        R = abs(fill_price - entry_order.stop_loss)
        tp1 = entry_order.take_profit_1
        tp2 = entry_order.take_profit_2

        # Get funding info
        next_funding = None
        funding_rate = 0.0
        try:
            premium = self.client.get_premium_index(symbol)
            funding_rate = float(premium.get("lastFundingRate", 0))
            next_funding_ts = int(premium.get("nextFundingTime", 0))
            if next_funding_ts > 0:
                next_funding = datetime.fromtimestamp(next_funding_ts / 1000, tz=timezone.utc)
        except Exception:
            pass

        pos = Position(
            entry_order=entry_order,
            entry_price=fill_price,
            entry_time=fill_time,
            quantity=entry_order.quantity,
            leverage=entry_order.leverage,
            direction=direction,
            stop_loss=entry_order.stop_loss,
            take_profit_1=tp1,
            take_profit_2=tp2,
            highest_price=fill_price if direction == 1 else fill_price,
            lowest_price=fill_price if direction == -1 else fill_price,
            next_funding_time=next_funding,
            funding_rate=funding_rate
        )

        self._positions[symbol] = pos

        # Create initial exit orders
        self._create_exit_orders(pos)

        logger.info(f"Opened position: {symbol} {direction} @ {fill_price}, SL={entry_order.stop_loss}, TP1={tp1}, TP2={tp2}")

    def _create_exit_orders(self, pos: Position):
        """Create exit orders for a position."""
        symbol = pos.entry_order.symbol
        info = self.universe.get_info(symbol)
        if not info:
            return

        orders = []
        direction = pos.direction
        offset = self.config.exit_limit_offset_bps / 10000

        # Stop loss order
        sl_price = pos.stop_loss * (1 + direction * offset)  # Stop market would be better but using limit for simulation
        sl_price = round(sl_price / 10**(-info.price_precision)) * 10**(-info.price_precision)

        orders.append(ExitOrder(
            id=self._generate_exit_id(),
            symbol=symbol,
            entry_order_id=pos.entry_order.id,
            signal=ExitSignal.STOP_LOSS,
            direction=-direction,  # Opposite to close
            exit_price=sl_price,
            quantity=pos.quantity,
            metadata={"type": "initial_stop"}
        ))

        # TP1 order (partial close)
        tp1_price = pos.take_profit_1 * (1 - direction * offset)
        tp1_price = round(tp1_price / 10**(-info.price_precision)) * 10**(-info.price_precision)
        tp1_qty = pos.quantity * self.config.tp1_close_pct
        tp1_qty = round(tp1_qty / info.step_size) * info.step_size
        tp1_qty = max(tp1_qty, info.min_qty)

        orders.append(ExitOrder(
            id=self._generate_exit_id(),
            symbol=symbol,
            entry_order_id=pos.entry_order.id,
            signal=ExitSignal.TAKE_PROFIT_1,
            direction=-direction,
            exit_price=tp1_price,
            quantity=tp1_qty,
            metadata={"type": "tp1", "close_pct": self.config.tp1_close_pct}
        ))

        # TP2 order (remaining)
        tp2_price = pos.take_profit_2 * (1 - direction * offset)
        tp2_price = round(tp2_price / 10**(-info.price_precision)) * 10**(-info.price_precision)
        tp2_qty = pos.quantity - tp1_qty
        tp2_qty = round(tp2_qty / info.step_size) * info.step_size
        tp2_qty = max(tp2_qty, info.min_qty)

        orders.append(ExitOrder(
            id=self._generate_exit_id(),
            symbol=symbol,
            entry_order_id=pos.entry_order.id,
            signal=ExitSignal.TAKE_PROFIT_2,
            direction=-direction,
            exit_price=tp2_price,
            quantity=tp2_qty,
            metadata={"type": "tp2"}
        ))

        self._exit_orders[symbol] = orders

    def update_position(self, symbol: str, current_price: float, high: float, low: float) -> List[ExitOrder]:
        """Update position with new price data, check exits."""
        if symbol not in self._positions:
            return []

        pos = self._positions[symbol]
        filled_exits = []

        # Update high/low for trailing
        if pos.direction == 1:
            pos.highest_price = max(pos.highest_price, high)
        else:
            pos.lowest_price = min(pos.lowest_price, low)

        # Check exit orders
        if symbol in self._exit_orders:
            remaining_orders = []
            for order in self._exit_orders[symbol]:
                if order.status != ExitStatus.PENDING:
                    remaining_orders.append(order)
                    continue

                # Check fill (pessimistic model)
                is_filled = False
                if order.direction == 1:  # Buy to close short
                    if low <= order.exit_price:
                        is_filled = True
                else:  # Sell to close long
                    if high >= order.exit_price:
                        is_filled = True

                if is_filled:
                    order.status = ExitStatus.FILLED
                    order.filled_at = datetime.now(timezone.utc)
                    order.filled_price = order.exit_price
                    filled_exits.append(order)
                    self._handle_exit_fill(pos, order)
                else:
                    remaining_orders.append(order)

            self._exit_orders[symbol] = remaining_orders

        # Check dynamic exits (trailing, breakeven, funding, regime, time)
        dynamic_exits = self._check_dynamic_exits(pos, current_price, high, low)
        filled_exits.extend(dynamic_exits)

        # Check if position fully closed
        if self._is_position_closed(pos):
            self._close_position(symbol)

        return filled_exits

    def _handle_exit_fill(self, pos: Position, order: ExitOrder):
        """Handle exit order fill."""
        if order.signal == ExitSignal.TAKE_PROFIT_1:
            pos.tp1_filled = True
            self._trigger_tp1(pos)

            # Move stop to breakeven
            if not pos.breakeven_moved:
                self._move_to_breakeven(pos)

        elif order.signal == ExitSignal.TAKE_PROFIT_2:
            pos.tp2_filled = True

        elif order.signal == ExitSignal.STOP_LOSS:
            self._trigger_stop(pos)

        # Trigger general exit callback
        for cb in self._exit_callbacks:
            try:
                cb(order, pos)
            except Exception as e:
                logger.error(f"Exit callback error: {e}")

        logger.info(f"Exit filled: {order.symbol} {order.signal.value} @ {order.filled_price}")

    def _move_to_breakeven(self, pos: Position):
        """Move stop loss to breakeven + offset."""
        offset = self.config.breakeven_offset_bps / 10000
        new_sl = pos.entry_price * (1 + pos.direction * offset)

        info = self.universe.get_info(pos.symbol)
        if info:
            new_sl = round(new_sl / 10**(-info.price_precision)) * 10**(-info.price_precision)

        # Only move if it improves the stop
        if pos.direction == 1 and new_sl > pos.stop_loss:
            pos.stop_loss = new_sl
            pos.breakeven_moved = True
            self._update_stop_order(pos, new_sl)
        elif pos.direction == -1 and new_sl < pos.stop_loss:
            pos.stop_loss = new_sl
            pos.breakeven_moved = True
            self._update_stop_order(pos, new_sl)

        logger.info(f"Moved SL to breakeven: {pos.symbol} @ {new_sl}")

    def _update_stop_order(self, pos: Position, new_sl: float):
        """Update the stop loss order."""
        if pos.symbol in self._exit_orders:
            for order in self._exit_orders[pos.symbol]:
                if order.signal == ExitSignal.STOP_LOSS and order.status == ExitStatus.PENDING:
                    order.exit_price = new_sl
                    order.metadata["updated"] = True
                    order.metadata["breakeven"] = True

    def _check_dynamic_exits(
        self,
        pos: Position,
        current_price: float,
        high: float,
        low: float
    ) -> List[ExitOrder]:
        """Check dynamic exit conditions."""
        filled = []

        # 1. Trailing stop
        if pos.tp1_filled and not pos.tp2_filled:
            trail_price = self._calculate_trailing_stop(pos)
            if trail_price is not None:
                # Check if trailing stop hit
                if pos.direction == 1 and low <= trail_price:
                    filled.append(self._create_market_exit(pos, ExitSignal.TRAILING_STOP, trail_price))
                elif pos.direction == -1 and high >= trail_price:
                    filled.append(self._create_market_exit(pos, ExitSignal.TRAILING_STOP, trail_price))

        # 2. Funding avoidance
        if pos.next_funding_time:
            time_to_funding = (pos.next_funding_time - datetime.now(timezone.utc)).total_seconds() / 60
            if (0 < time_to_funding <= self.config.avoid_funding_minutes and
                abs(pos.funding_rate) > self.config.max_funding_rate_pct):
                filled.append(self._create_market_exit(pos, ExitSignal.FUNDING_AVOIDANCE, current_price))

        # 3. Regime change
        if self.config.flatten_on_regime_change:
            regime = self._get_current_regime(pos.symbol)
            entry_regime = self._get_entry_regime(pos)
            if regime != entry_regime and regime != Regime.NEUTRAL:
                # Check grace period
                bars_since_change = self._bars_since_regime_change(pos.symbol)
                if bars_since_change >= self.config.regime_change_grace_bars:
                    filled.append(self._create_market_exit(pos, ExitSignal.REGIME_CHANGE, current_price))

        # 4. Time-based exit
        hold_hours = (datetime.now(timezone.utc) - pos.entry_time).total_seconds() / 3600
        max_hold = self.config.max_hold_hours

        if pos.entry_order.signal in (EntrySignal.TREND_PULLBACK, EntrySignal.TREND_BREAKOUT, EntrySignal.FLAG_BREAK):
            max_hold = self.config.trend_max_hold_hours
        elif pos.entry_order.signal == EntrySignal.GRID_LEVEL:
            max_hold = self.config.range_max_hold_hours

        if hold_hours >= max_hold:
            filled.append(self._create_market_exit(pos, ExitSignal.TIME_EXIT, current_price))

        # 5. Max loss protection
        pnl_pct = pos.unrealized_pnl_pct(current_price)
        if pnl_pct < -self.config.max_loss_pct:
            filled.append(self._create_market_exit(pos, ExitSignal.STOP_LOSS, current_price))

        return filled

    def _calculate_trailing_stop(self, pos: Position) -> Optional[float]:
        """Calculate trailing stop price."""
        if pos.direction == 1:
            # Trail from highest price
            trail_dist = pos.trailing_stop if pos.trailing_stop else 0
            if trail_dist == 0:
                # Initialize trailing distance
                atr = self._get_atr(pos.symbol)
                trail_dist = self.config.trail_atr_mult * atr
                pos.trailing_stop = trail_dist

            return pos.highest_price - trail_dist
        else:
            # Trail from lowest price
            trail_dist = pos.trailing_stop if pos.trailing_stop else 0
            if trail_dist == 0:
                atr = self._get_atr(pos.symbol)
                trail_dist = self.config.trail_atr_mult * atr
                pos.trailing_stop = trail_dist

            return pos.lowest_price + trail_dist

    def _get_atr(self, symbol: str) -> float:
        """Get current ATR for symbol."""
        try:
            df = self.client.get_klines_df(symbol, "1h", limit=100)
            if len(df) >= 14:
                h = df["high"]
                l = df["low"]
                c = df["close"]
                pc = c.shift(1)
                tr = pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
                return tr.rolling(14).mean().iloc[-1]
        except Exception:
            pass
        return 0.01  # Default fallback

    def _get_current_regime(self, symbol: str) -> Regime:
        """Get current regime for symbol."""
        try:
            df = self.client.get_klines_df(symbol, "1h", limit=200)
            df = self.regime_detector.process(df)
            return Regime(df["regime"].iloc[-1])
        except Exception:
            return Regime.NEUTRAL

    def _get_entry_regime(self, pos: Position) -> Regime:
        """Get regime at entry time (stored in entry order metadata)."""
        setup = pos.entry_order.setup
        return setup.regime if setup else Regime.NEUTRAL

    def _bars_since_regime_change(self, symbol: str) -> int:
        """Get bars since last regime change."""
        try:
            df = self.client.get_klines_df(symbol, "1h", limit=50)
            df = self.regime_detector.process(df)
            regimes = df["regime"].values
            current = regimes[-1]
            for i in range(len(regimes) - 2, -1, -1):
                if regimes[i] != current:
                    return len(regimes) - 1 - i
        except Exception:
            pass
        return 999

    def _create_market_exit(self, pos: Position, signal: ExitSignal, price: float) -> ExitOrder:
        """Create a market exit order (simulated as limit at current price)."""
        info = self.universe.get_info(pos.symbol)
        offset = self.config.exit_limit_offset_bps / 10000

        exit_price = price * (1 - pos.direction * offset)
        if info:
            exit_price = round(exit_price / 10**(-info.price_precision)) * 10**(-info.price_precision)

        return ExitOrder(
            id=self._generate_exit_id(),
            symbol=pos.symbol,
            entry_order_id=pos.entry_order.id,
            signal=signal,
            direction=-pos.direction,
            exit_price=exit_price,
            quantity=pos.quantity,
            status=ExitStatus.FILLED,  # Immediate fill for market
            filled_at=datetime.now(timezone.utc),
            filled_price=exit_price,
            metadata={"type": "dynamic", "trigger": signal.value}
        )

    def _is_position_closed(self, pos: Position) -> bool:
        """Check if position is fully closed."""
        return pos.tp1_filled and pos.tp2_filled

    def _close_position(self, symbol: str):
        """Close position and move to history."""
        if symbol in self._positions:
            pos = self._positions.pop(symbol)
            self._closed_positions.append(pos)

            # Clean up exit orders
            if symbol in self._exit_orders:
                del self._exit_orders[symbol]

            logger.info(f"Position closed: {symbol}")

    def close_position_manual(self, symbol: str, current_price: float) -> Optional[ExitOrder]:
        """Manually close a position."""
        if symbol not in self._positions:
            return None

        pos = self._positions[symbol]
        exit_order = self._create_market_exit(pos, ExitSignal.MANUAL, current_price)
        self._handle_exit_fill(pos, exit_order)
        self._close_position(symbol)
        return exit_order

    def update_all_positions(self, prices: Dict[str, Dict]) -> List[ExitOrder]:
        """Update all positions with price data."""
        all_filled = []
        for symbol, data in prices.items():
            filled = self.update_position(symbol, data.get("close", 0), data.get("high", 0), data.get("low", 0))
            all_filled.extend(filled)
        return all_filled

    # === Query Methods ===

    def get_position(self, symbol: str) -> Optional[Position]:
        """Get position for symbol."""
        return self._positions.get(symbol)

    def get_all_positions(self) -> Dict[str, Position]:
        """Get all active positions."""
        return self._positions.copy()

    def get_exit_orders(self, symbol: Optional[str] = None) -> List[ExitOrder]:
        """Get pending exit orders."""
        if symbol:
            return self._exit_orders.get(symbol, [])
        all_orders = []
        for orders in self._exit_orders.values():
            all_orders.extend(orders)
        return all_orders

    def get_closed_positions(self, since: Optional[datetime] = None) -> List[Position]:
        """Get closed positions."""
        if since:
            return [p for p in self._closed_positions if p.entry_time >= since]
        return self._closed_positions

    def get_position_pnl(self, symbol: str, current_price: float) -> Dict:
        """Get PnL info for a position."""
        if symbol not in self._positions:
            return {}

        pos = self._positions[symbol]
        pnl = pos.unrealized_pnl(current_price)
        pnl_pct = pos.unrealized_pnl_pct(current_price)
        r_mult = pos.r_multiple(current_price)

        return {
            "symbol": symbol,
            "direction": "LONG" if pos.direction == 1 else "SHORT",
            "entry_price": pos.entry_price,
            "current_price": current_price,
            "quantity": pos.quantity,
            "leverage": pos.leverage,
            "unrealized_pnl": pnl,
            "unrealized_pnl_pct": pnl_pct,
            "r_multiple": r_mult,
            "stop_loss": pos.stop_loss,
            "tp1": pos.take_profit_1,
            "tp2": pos.take_profit_2,
            "tp1_filled": pos.tp1_filled,
            "tp2_filled": pos.tp2_filled,
            "breakeven": pos.breakeven_moved,
            "hold_hours": (datetime.now(timezone.utc) - pos.entry_time).total_seconds() / 3600
        }

    def get_stats(self) -> Dict:
        """Get exit planner statistics."""
        total_positions = len(self._positions)
        total_closed = len(self._closed_positions)

        pnl_sum = sum(p.unrealized_pnl(0) for p in self._positions.values())  # Simplified

        return {
            "active_positions": total_positions,
            "closed_positions": total_closed,
            "pending_exit_orders": sum(len(o) for o in self._exit_orders.values()),
            "total_unrealized_pnl": pnl_sum
        }


def create_exit_planner_from_config(
    client,
    universe,
    regime_detector,
    risk_manager,
    config: Dict
) -> FundingAwareExitPlanner:
    """Factory function to create exit planner from config."""
    exit_cfg = config.get("exit", {})
    cfg = ExitConfig(
        atr_sl_mult=exit_cfg.get("atr_sl_mult", 2.5),
        min_sl_distance_pct=exit_cfg.get("min_sl_distance_pct", 0.001),
        tp1_r=exit_cfg.get("tp1_r", 1.0),
        tp2_r=exit_cfg.get("tp2_r", 4.0),
        tp1_close_pct=exit_cfg.get("tp1_close_pct", 0.5),
        trail_atr_mult=exit_cfg.get("trail_atr_mult", 1.5),
        trail_activation_r=exit_cfg.get("trail_activation_r", 1.0),
        breakeven_trigger_r=exit_cfg.get("breakeven_trigger_r", 1.0),
        breakeven_offset_bps=exit_cfg.get("breakeven_offset_bps", 10),
        avoid_funding_minutes=exit_cfg.get("avoid_funding_minutes", 30),
        max_funding_rate_pct=exit_cfg.get("max_funding_rate_pct", 0.05),
        flatten_on_regime_change=exit_cfg.get("flatten_on_regime_change", True),
        regime_change_grace_bars=exit_cfg.get("regime_change_grace_bars", 3),
        max_hold_hours=exit_cfg.get("max_hold_hours", 168),
        trend_max_hold_hours=exit_cfg.get("trend_max_hold_hours", 72),
        range_max_hold_hours=exit_cfg.get("range_max_hold_hours", 24),
        exit_limit_offset_bps=exit_cfg.get("exit_limit_offset_bps", 5),
        order_expiry_hours=exit_cfg.get("order_expiry_hours", 2),
        max_loss_pct=exit_cfg.get("max_loss_pct", 0.02)
    )
    return FundingAwareExitPlanner(client, universe, regime_detector, cfg, risk_manager)


# Backward-compatibility aliases for legacy imports
ExitManager = FundingAwareExitPlanner
ExitRule = None
ExitType = None
ExitTrigger = None
StopLossType = None

create_exit_manager_from_config = create_exit_planner_from_config