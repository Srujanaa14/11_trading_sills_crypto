"""
Regime-Aware Entry Timer for Crypto Futures.
Adapted from day-trader-skill's trader-entry.
Handles grid entries (RANGE) and trend pullback entries (TREND).
"""
import logging
from typing import List, Dict, Optional, Any, Tuple, Callable, Awaitable
from dataclasses import dataclass, field
from enum import Enum
import pandas as pd
import numpy as np
from datetime import datetime, timezone, timedelta
import asyncio

from data.regime import Regime, RegimeDetector
from data.symbols import SymbolInfo
from skills.scanner import TradeSetup, SetupType, SetupQuality, RegimeGatedScanner

logger = logging.getLogger(__name__)


class EntrySignal(Enum):
    """Entry signal types."""
    GRID_LEVEL = "grid_level"           # Hit a grid level
    GRID_REBALANCE = "grid_rebalance"   # Rebalance grid after regime change
    TREND_PULLBACK = "trend_pullback"   # Pullback to level after sweep/run
    TREND_BREAKOUT = "trend_breakout"   # Breakout confirmation
    OVERSOLD_BOUNCE = "oversold_bounce" # Mean reversion bounce
    FLAG_BREAK = "flag_break"           # Flag pattern breakout


class EntryStatus(Enum):
    """Entry order status."""
    PENDING = "pending"
    FILLED = "filled"
    CANCELLED = "cancelled"
    EXPIRED = "expired"
    REJECTED = "rejected"


@dataclass
class EntryOrder:
    """An entry order waiting to be filled."""
    id: str
    symbol: str
    signal: EntrySignal
    direction: int  # 1 long, -1 short
    entry_price: float
    stop_loss: float
    take_profit_1: float
    take_profit_2: float
    quantity: float
    leverage: int
    setup: TradeSetup
    status: EntryStatus = EntryStatus.PENDING
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    filled_at: Optional[datetime] = None
    filled_price: Optional[float] = None
    expiry: Optional[datetime] = None
    metadata: Dict = field(default_factory=dict)

    def to_dict(self) -> Dict:
        return {
            "id": self.id,
            "symbol": self.symbol,
            "signal": self.signal.value,
            "direction": "LONG" if self.direction == 1 else "SHORT",
            "entry_price": self.entry_price,
            "stop_loss": self.stop_loss,
            "take_profit_1": self.take_profit_1,
            "take_profit_2": self.take_profit_2,
            "quantity": self.quantity,
            "leverage": self.leverage,
            "status": self.status.value,
            "created_at": self.created_at.isoformat(),
            "filled_at": self.filled_at.isoformat() if self.filled_at else None,
            "filled_price": self.filled_price,
            "expiry": self.expiry.isoformat() if self.expiry else None,
            "metadata": self.metadata
        }


@dataclass
class EntryConfig:
    """Configuration for entry timer."""
    # Grid parameters
    grid_atr_mult: float = 6.0
    grid_atr_period: int = 14
    grid_n_levels_min: int = 5
    grid_n_levels_max: int = 8
    grid_min_spacing_pct: float = 0.0025
    grid_max_position_pct: float = 0.02  # 2% equity per grid cycle
    grid_max_leverage_pct: float = 0.5   # 50% leverage utilization

    # Trend parameters
    trend_sweep_atr: float = 0.1
    trend_run_min_atr: float = 0.8
    trend_pull_atr: float = 0.15
    trend_sl_atr: float = 2.5
    trend_tp1_r: float = 1.0
    trend_tp2_r: float = 4.0
    trend_setup_expiry_hours: int = 24

    # Risk sizing
    max_risk_per_trade: float = 0.01  # 1% equity per trade
    max_leverage: int = 10
    default_leverage: int = 10

    # Order management
    entry_limit_offset_bps: int = 5  # Limit order offset in basis points
    order_expiry_hours: int = 4
    max_pending_orders_per_symbol: int = 3

    # Filters
    min_risk_reward: float = 1.5
    max_spread_pct: float = 0.001
    min_volume_usd: float = 50_000_000


class RegimeAwareEntryTimer:
    """
    Manages entry orders based on regime and setups.
    RANGE regime: places grid limit orders at calculated levels.
    TREND regime: places pullback limit orders at PDH/PDL + offset.
    """

    def __init__(
        self,
        scanner: RegimeGatedScanner,
        universe,  # SymbolUniverse
        client,  # BinanceClient
        config: Optional[EntryConfig] = None,
        risk_manager=None  # FuturesRiskManager
    ):
        self.scanner = scanner
        self.universe = universe
        self.client = client
        self.config = config or EntryConfig()
        self.risk_manager = risk_manager

        # Regime detector from scanner
        self.regime_detector = scanner.regime_detector

        # State
        self._pending_orders: Dict[str, List[EntryOrder]] = {}  # symbol -> orders
        self._filled_orders: List[EntryOrder] = []
        self._order_counter = 0

        # Callbacks
        self._fill_callbacks: List[callable] = []
        self._reject_callbacks: List[callable] = []

    def add_fill_callback(self, callback: callable):
        """Add callback for filled orders: callback(entry_order)."""
        self._fill_callbacks.append(callback)

    def add_reject_callback(self, callback: callable):
        """Add callback for rejected orders: callback(entry_order, reason)."""
        self._reject_callbacks.append(callback)

    def _generate_order_id(self) -> str:
        """Generate unique order ID."""
        self._order_counter += 1
        return f"entry_{self._order_counter}_{int(datetime.now(timezone.utc).timestamp())}"

    # === Grid Entry Logic (RANGE Regime) ===

    def calculate_grid_levels(
        self,
        symbol: str,
        close: float,
        atr: float,
        ema_slow: float
    ) -> Dict:
        """
        Calculate grid levels for a symbol in RANGE regime.
        Returns dict with levels, spacing, stops.
        """
        W = self.config.grid_atr_mult * atr

        # Find optimal number of levels
        n_levels = None
        for n in range(self.config.grid_n_levels_max, self.config.grid_n_levels_min - 1, -1):
            spacing = 2 * W / n
            if spacing / close >= self.config.grid_min_spacing_pct:
                n_levels = n
                break

        if n_levels is None:
            return {"valid": False}

        spacing = 2 * W / n_levels
        nl = ns = n_levels // 2

        # Odd level goes toward EMA50 (mean reversion bias)
        if n_levels % 2:
            if close > ema_slow:
                ns += 1
            else:
                nl += 1

        buf = max(atr, 0.5 * spacing)
        stop_lo = close - nl * spacing - buf
        stop_hi = close + ns * spacing + buf

        # Generate levels
        levels = []
        for i in range(-nl, ns + 1):
            level_price = close + i * spacing
            if level_price <= 0:
                continue
            levels.append({
                "index": i,
                "price": level_price,
                "side": "buy" if i < 0 else ("sell" if i > 0 else "center")
            })

        return {
            "valid": True,
            "center": close,
            "width": 2 * W,
            "n_levels": n_levels,
            "spacing": spacing,
            "nl": nl,
            "ns": ns,
            "stop_lo": stop_lo,
            "stop_hi": stop_hi,
            "buf": buf,
            "levels": levels
        }

    def create_grid_orders(
        self,
        symbol: str,
        setup: TradeSetup,
        equity: float,
        current_price: float
    ) -> List[EntryOrder]:
        """Create grid limit orders from a GRID_RANGE setup."""
        orders = []
        meta = setup.metadata

        if not meta.get("valid", True):
            return orders

        levels = meta.get("levels", [])
        spacing = meta.get("spacing", 0)
        center = meta.get("center", current_price)

        # Calculate position size per grid level
        # Risk per grid cycle = 2% equity
        risk_per_cycle = equity * self.config.grid_max_position_pct
        # Risk per level = risk_per_cycle / n_levels (simplified)
        risk_per_level = risk_per_cycle / max(meta.get("n_levels", 1), 1)

        # Get symbol info for precision
        info = self.universe.get_info(symbol)
        if not info:
            return orders

        for level in levels:
            if level["side"] == "center":
                continue

            price = level["price"]
            side = level["side"]
            direction = 1 if side == "buy" else -1

            # Calculate quantity based on risk
            # SL distance from entry
            sl = meta["stop_lo"] if direction == 1 else meta["stop_hi"]
            sl_distance = abs(price - sl)

            if sl_distance <= 0:
                continue

            # Notional value for this level
            notional = risk_per_level * (sl_distance / spacing) if spacing > 0 else risk_per_level

            # Apply leverage
            leverage = min(self.config.default_leverage, self.config.max_leverage)
            margin = notional / leverage

            # Quantity in contracts
            qty = notional / price

            # Round to step size
            qty = round(qty / info.step_size) * info.step_size
            qty = max(qty, info.min_qty)
            qty = min(qty, info.max_qty)

            # Check min notional
            if qty * price < info.min_notional:
                continue

            # Limit price with offset
            offset_bps = self.config.entry_limit_offset_bps / 10000
            limit_price = price * (1 - direction * offset_bps)
            limit_price = round(limit_price / 10**(-info.price_precision)) * 10**(-info.price_precision)

            # Stop loss and take profits
            R = sl_distance
            tp1 = limit_price + direction * self.config.grid_atr_mult * 0.5 * R  # Simplified
            tp2 = limit_price + direction * self.config.grid_atr_mult * R

            order = EntryOrder(
                id=self._generate_order_id(),
                symbol=symbol,
                signal=EntrySignal.GRID_LEVEL,
                direction=direction,
                entry_price=limit_price,
                stop_loss=sl,
                take_profit_1=tp1,
                take_profit_2=tp2,
                quantity=qty,
                leverage=leverage,
                setup=setup,
                expiry=datetime.now(timezone.utc) + timedelta(hours=self.config.order_expiry_hours),
                metadata={"level_index": level["index"], "grid_center": center}
            )
            orders.append(order)

        return orders

    # === Trend Entry Logic (TREND Regime) ===

    def create_trend_pullback_order(
        self,
        symbol: str,
        setup: TradeSetup,
        equity: float,
        current_price: float
    ) -> Optional[EntryOrder]:
        """Create pullback limit order for TREND regime."""
        if setup.setup_type not in (SetupType.TREND_PULLBACK, SetupType.TREND_BREAKOUT, SetupType.FLAG_CONTINUATION):
            return None

        info = self.universe.get_info(symbol)
        if not info:
            return None

        direction = setup.direction
        entry = setup.entry_price
        sl = setup.stop_loss
        tp1 = setup.take_profit_1
        tp2 = setup.take_profit_2

        # Risk-based sizing
        R = abs(entry - sl)
        if R <= 0:
            return None

        # Max risk per trade
        max_risk = equity * self.config.max_risk_per_trade
        notional = max_risk * (self.config.grid_atr_mult / 2.5)  # Adjust for trend SL distance

        # Leverage
        leverage = min(self.config.default_leverage, self.config.max_leverage)

        # Quantity
        qty = notional / entry
        qty = round(qty / info.step_size) * info.step_size
        qty = max(qty, info.min_qty)
        qty = min(qty, info.max_qty)

        if qty * entry < info.min_notional:
            return None

        # Limit price with offset
        offset_bps = self.config.entry_limit_offset_bps / 10000
        limit_price = entry * (1 - direction * offset_bps)
        limit_price = round(limit_price / 10**(-info.price_precision)) * 10**(-info.price_precision)

        # Expiry
        expiry_hours = self.config.trend_setup_expiry_hours
        if setup.setup_type == SetupType.TREND_BREAKOUT:
            expiry_hours = 4  # Shorter expiry for breakout

        order = EntryOrder(
            id=self._generate_order_id(),
            symbol=symbol,
            signal=EntrySignal.TREND_PULLBACK if setup.setup_type == SetupType.TREND_PULLBACK else
                   EntrySignal.TREND_BREAKOUT if setup.setup_type == SetupType.TREND_BREAKOUT else
                   EntrySignal.FLAG_BREAK,
            direction=direction,
            entry_price=limit_price,
            stop_loss=sl,
            take_profit_1=tp1,
            take_profit_2=tp2,
            quantity=qty,
            leverage=leverage,
            setup=setup,
            expiry=datetime.now(timezone.utc) + timedelta(hours=expiry_hours),
            metadata={"level": setup.metadata.get("level"), "pullback_level": setup.metadata.get("pullback_level")}
        )

        return order

    def create_oversold_order(
        self,
        symbol: str,
        setup: TradeSetup,
        equity: float,
        current_price: float
    ) -> Optional[EntryOrder]:
        """Create mean reversion order for NEUTRAL regime."""
        if setup.setup_type != SetupType.OVERSOLD_BOUNCE:
            return None

        return self.create_trend_pullback_order(symbol, setup, equity, current_price)

    # === Main Entry Processing ===

    def process_setups(
        self,
        setups: List[TradeSetup],
        equity: float
    ) -> List[EntryOrder]:
        """Process setups and create entry orders."""
        all_orders = []

        for setup in setups:
            symbol = setup.symbol
            info = self.universe.get_info(symbol)
            if not info:
                continue

            current_price = info.last_price

            # Check max pending orders per symbol
            pending_count = len(self._pending_orders.get(symbol, []))
            if pending_count >= self.config.max_pending_orders_per_symbol:
                logger.debug(f"Max pending orders reached for {symbol}")
                continue

            orders = []

            if setup.setup_type == SetupType.GRID_RANGE:
                orders = self.create_grid_orders(symbol, setup, equity, current_price)
            elif setup.setup_type in (SetupType.TREND_PULLBACK, SetupType.TREND_BREAKOUT, SetupType.FLAG_CONTINUATION):
                order = self.create_trend_pullback_order(symbol, setup, equity, current_price)
                if order:
                    orders = [order]
            elif setup.setup_type == SetupType.OVERSOLD_BOUNCE:
                order = self.create_oversold_order(symbol, setup, equity, current_price)
                if order:
                    orders = [order]

            # Validate orders through risk manager
            if self.risk_manager:
                validated = []
                for order in orders:
                    if self.risk_manager.validate_entry(order, equity):
                        validated.append(order)
                    else:
                        self._trigger_reject(order, "Risk validation failed")
                orders = validated

            # Add to pending
            for order in orders:
                if symbol not in self._pending_orders:
                    self._pending_orders[symbol] = []
                self._pending_orders[symbol].append(order)
                all_orders.append(order)
                logger.info(f"Created entry order: {order.id} {symbol} {order.signal.value} @ {order.entry_price}")

        return all_orders

    def check_fills(self, symbol: str, current_price: float, high: float, low: float) -> List[EntryOrder]:
        """
        Check if any pending orders for symbol are filled.
        Uses pessimistic fill model: limit buy fills if low <= limit, limit sell fills if high >= limit.
        """
        if symbol not in self._pending_orders:
            return []

        filled = []
        remaining = []

        for order in self._pending_orders[symbol]:
            if order.status != EntryStatus.PENDING:
                remaining.append(order)
                continue

            # Check expiry
            if order.expiry and datetime.now(timezone.utc) >= order.expiry:
                order.status = EntryStatus.EXPIRED
                self._trigger_reject(order, "Order expired")
                continue

            # Check fill
            is_filled = False
            if order.direction == 1:  # Long (buy limit)
                if low <= order.entry_price:
                    is_filled = True
            else:  # Short (sell limit)
                if high >= order.entry_price:
                    is_filled = True

            if is_filled:
                order.status = EntryStatus.FILLED
                order.filled_at = datetime.now(timezone.utc)
                order.filled_price = order.entry_price  # Simplified: fill at limit
                filled.append(order)
                self._filled_orders.append(order)
                self._trigger_fill(order)
            else:
                remaining.append(order)

        self._pending_orders[symbol] = remaining
        return filled

    def check_all_fills(self, prices: Dict[str, Dict]) -> List[EntryOrder]:
        """Check fills for all symbols with price data."""
        all_filled = []
        for symbol, data in prices.items():
            filled = self.check_fills(symbol, data.get("close", 0), data.get("high", 0), data.get("low", 0))
            all_filled.extend(filled)
        return all_filled

    def cancel_order(self, order_id: str) -> bool:
        """Cancel a pending order."""
        for symbol, orders in self._pending_orders.items():
            for order in orders:
                if order.id == order_id and order.status == EntryStatus.PENDING:
                    order.status = EntryStatus.CANCELLED
                    logger.info(f"Cancelled order: {order_id}")
                    return True
        return False

    def cancel_symbol_orders(self, symbol: str) -> int:
        """Cancel all pending orders for a symbol."""
        count = 0
        if symbol in self._pending_orders:
            for order in self._pending_orders[symbol]:
                if order.status == EntryStatus.PENDING:
                    order.status = EntryStatus.CANCELLED
                    count += 1
            self._pending_orders[symbol] = [o for o in self._pending_orders[symbol] if o.status != EntryStatus.CANCELLED]
        return count

    def cancel_all_orders(self) -> int:
        """Cancel all pending orders."""
        count = 0
        for symbol in list(self._pending_orders.keys()):
            count += self.cancel_symbol_orders(symbol)
        return count

    def _trigger_fill(self, order: EntryOrder):
        """Trigger fill callbacks, scheduling async ones on the running loop."""
        for cb in self._fill_callbacks:
            try:
                result = cb(order)
                if asyncio.iscoroutine(result):
                    try:
                        asyncio.get_running_loop().create_task(result)
                    except RuntimeError:
                        # No running loop here (sync/test context): close the
                        # coroutine so the caller at least sees the failure
                        # than silently dropping the fill.
                        result.close()
                        raise
            except Exception as e:
                logger.error(f"Fill callback error: {e}")

    def _trigger_reject(self, order: EntryOrder, reason: str):
        """Trigger reject callbacks, scheduling async ones on the running loop."""
        for cb in self._reject_callbacks:
            try:
                result = cb(order, reason)
                if asyncio.iscoroutine(result):
                    try:
                        asyncio.get_running_loop().create_task(result)
                    except RuntimeError:
                        result.close()
                        raise
            except Exception as e:
                logger.error(f"Reject callback error: {e}")

    # === Query Methods ===

    def get_pending_orders(self, symbol: Optional[str] = None) -> List[EntryOrder]:
        """Get pending orders."""
        if symbol:
            return self._pending_orders.get(symbol, [])
        all_orders = []
        for orders in self._pending_orders.values():
            all_orders.extend(orders)
        return all_orders

    def get_filled_orders(self, since: Optional[datetime] = None) -> List[EntryOrder]:
        """Get filled orders."""
        if since:
            return [o for o in self._filled_orders if o.filled_at and o.filled_at >= since]
        return self._filled_orders

    def get_order(self, order_id: str) -> Optional[EntryOrder]:
        """Get order by ID."""
        for orders in self._pending_orders.values():
            for o in orders:
                if o.id == order_id:
                    return o
        for o in self._filled_orders:
            if o.id == order_id:
                return o
        return None

    def get_stats(self) -> Dict:
        """Get entry timer statistics."""
        total_pending = sum(len(o) for o in self._pending_orders.values())
        total_filled = len(self._filled_orders)

        by_signal = {}
        for orders in self._pending_orders.values():
            for o in orders:
                by_signal[o.signal.value] = by_signal.get(o.signal.value, 0) + 1

        return {
            "pending_orders": total_pending,
            "filled_orders": total_filled,
            "by_signal": by_signal,
            "symbols_with_orders": len(self._pending_orders)
        }


def create_entry_timer_from_config(
    scanner: RegimeGatedScanner,
    universe,
    client,
    risk_manager,
    config: Dict
) -> RegimeAwareEntryTimer:
    """Factory function to create entry timer from config."""
    entry_cfg = config.get("entry", {})
    cfg = EntryConfig(
        grid_atr_mult=entry_cfg.get("grid_atr_mult", 6.0),
        grid_atr_period=entry_cfg.get("grid_atr_period", 14),
        grid_n_levels_min=entry_cfg.get("grid_n_levels_min", 5),
        grid_n_levels_max=entry_cfg.get("grid_n_levels_max", 8),
        grid_min_spacing_pct=entry_cfg.get("grid_min_spacing_pct", 0.0025),
        grid_max_position_pct=entry_cfg.get("grid_max_position_pct", 0.02),
        grid_max_leverage_pct=entry_cfg.get("grid_max_leverage_pct", 0.5),
        trend_sweep_atr=entry_cfg.get("trend_sweep_atr", 0.1),
        trend_run_min_atr=entry_cfg.get("trend_run_min_atr", 0.8),
        trend_pull_atr=entry_cfg.get("trend_pull_atr", 0.15),
        trend_sl_atr=entry_cfg.get("trend_sl_atr", 2.5),
        trend_tp1_r=entry_cfg.get("trend_tp1_r", 1.0),
        trend_tp2_r=entry_cfg.get("trend_tp2_r", 4.0),
        trend_setup_expiry_hours=entry_cfg.get("trend_setup_expiry_hours", 24),
        max_risk_per_trade=entry_cfg.get("max_risk_per_trade", 0.01),
        max_leverage=entry_cfg.get("max_leverage", 10),
        default_leverage=entry_cfg.get("default_leverage", 10),
        entry_limit_offset_bps=entry_cfg.get("entry_limit_offset_bps", 5),
        order_expiry_hours=entry_cfg.get("order_expiry_hours", 4),
        max_pending_orders_per_symbol=entry_cfg.get("max_pending_orders_per_symbol", 3),
        min_risk_reward=entry_cfg.get("min_risk_reward", 1.5),
        max_spread_pct=entry_cfg.get("max_spread_pct", 0.001),
        min_volume_usd=entry_cfg.get("min_volume_usd", 50_000_000)
    )
    return RegimeAwareEntryTimer(scanner, universe, client, cfg, risk_manager)