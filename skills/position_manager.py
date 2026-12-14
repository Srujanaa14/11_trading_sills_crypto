"""
Position Manager for Crypto Futures.
Manages position lifecycle, tracking, and state.
"""
import logging
from typing import Dict, List, Optional, Any
from dataclasses import dataclass, field
from enum import Enum
from datetime import datetime, timezone
from decimal import Decimal
import json

logger = logging.getLogger(__name__)


class PositionSide(Enum):
    """Position side."""
    LONG = "long"
    SHORT = "short"
    FLAT = "flat"


class PositionStatus(Enum):
    """Position status."""
    OPENING = "opening"
    OPEN = "open"
    CLOSING = "closing"
    CLOSED = "closed"
    REDUCING = "reducing"
    INCREASING = "increasing"


@dataclass
class Position:
    """Position data class."""
    symbol: str
    side: PositionSide
    size: Decimal
    entry_price: Decimal
    strategy: str
    position_id: str
    status: PositionStatus = PositionStatus.OPEN

    # Risk management
    stop_loss: Optional[Decimal] = None
    take_profit: Optional[Decimal] = None
    trailing_stop: Optional[Decimal] = None
    trailing_activated: bool = False

    # PnL tracking
    unrealized_pnl: Decimal = Decimal("0")
    realized_pnl: Decimal = Decimal("0")
    fees_paid: Decimal = Decimal("0")
    funding_paid: Decimal = Decimal("0")

    # Metadata
    entry_time: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    last_update: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    metadata: Dict = field(default_factory=dict)

    # Exit tracking
    exit_price: Optional[Decimal] = None
    exit_time: Optional[datetime] = None
    exit_reason: Optional[str] = None

    # Funding tracking (Stage D PT13)
    funding_last_applied: Optional[datetime] = None
    reserved_margin: Optional[Decimal] = None

    def to_dict(self) -> Dict:
        return {
            "symbol": self.symbol,
            "side": self.side.value,
            "size": str(self.size),
            "entry_price": str(self.entry_price),
            "strategy": self.strategy,
            "position_id": self.position_id,
            "status": self.status.value,
            "stop_loss": str(self.stop_loss) if self.stop_loss else None,
            "take_profit": str(self.take_profit) if self.take_profit else None,
            "trailing_stop": str(self.trailing_stop) if self.trailing_stop else None,
            "trailing_activated": self.trailing_activated,
            "unrealized_pnl": str(self.unrealized_pnl),
            "realized_pnl": str(self.realized_pnl),
            "fees_paid": str(self.fees_paid),
            "funding_paid": str(self.funding_paid),
            "entry_time": self.entry_time.isoformat(),
            "last_update": self.last_update.isoformat(),
            "metadata": self.metadata,
            "exit_price": str(self.exit_price) if self.exit_price else None,
            "exit_time": self.exit_time.isoformat() if self.exit_time else None,
            "exit_reason": self.exit_reason
        }

    @classmethod
    def from_dict(cls, data: Dict) -> "Position":
        pos = cls(
            symbol=data["symbol"],
            side=PositionSide(data["side"]),
            size=Decimal(data["size"]),
            entry_price=Decimal(data["entry_price"]),
            strategy=data["strategy"],
            position_id=data["position_id"],
            status=PositionStatus(data["status"])
        )
        pos.stop_loss = Decimal(data["stop_loss"]) if data.get("stop_loss") else None
        pos.take_profit = Decimal(data["take_profit"]) if data.get("take_profit") else None
        pos.trailing_stop = Decimal(data["trailing_stop"]) if data.get("trailing_stop") else None
        pos.trailing_activated = data.get("trailing_activated", False)
        pos.unrealized_pnl = Decimal(data.get("unrealized_pnl", "0"))
        pos.realized_pnl = Decimal(data.get("realized_pnl", "0"))
        pos.fees_paid = Decimal(data.get("fees_paid", "0"))
        pos.funding_paid = Decimal(data.get("funding_paid", "0"))
        pos.entry_time = datetime.fromisoformat(data["entry_time"])
        pos.last_update = datetime.fromisoformat(data["last_update"])
        pos.metadata = data.get("metadata", {})
        pos.exit_price = Decimal(data["exit_price"]) if data.get("exit_price") else None
        pos.exit_time = datetime.fromisoformat(data["exit_time"]) if data.get("exit_time") else None
        pos.exit_reason = data.get("exit_reason")
        return pos


class PositionManager:
    """
    Manages positions lifecycle.
    Tracks open positions, updates PnL, handles exits.
    """

    def __init__(self, config: Optional[Dict] = None):
        self.config = config or {}
        self.positions: Dict[str, Position] = {}  # position_id -> Position
        self.symbol_positions: Dict[str, List[str]] = {}  # symbol -> [position_ids]
        self.strategy_positions: Dict[str, List[str]] = {}  # strategy -> [position_ids]
        self.closed_positions: List[Position] = []
        self.max_closed_history = self.config.get("max_closed_history", 1000)

        # Callbacks
        self.on_position_open: Optional[callable] = None
        self.on_position_close: Optional[callable] = None
        self.on_position_update: Optional[callable] = None
        self.on_stop_loss_hit: Optional[callable] = None
        self.on_take_profit_hit: Optional[callable] = None

    def open_position(
        self,
        symbol: str,
        side: PositionSide,
        size: Decimal,
        entry_price: Decimal,
        strategy: str,
        position_id: Optional[str] = None,
        stop_loss: Optional[Decimal] = None,
        take_profit: Optional[Decimal] = None,
        trailing_stop: Optional[Decimal] = None,
        metadata: Optional[Dict] = None
    ) -> Position:
        """Open a new position with duplicate prevention (R05)."""
        # R05: Duplicate prevention - check for existing open/pending/reserved positions
        existing = self.get_positions_by_symbol(symbol)
        for pos in existing:
            if pos.status in (PositionStatus.OPENING, PositionStatus.OPEN):
                if pos.side == side:
                    raise ValueError(f"Duplicate position: {symbol} {side.value} already open/opening (id={pos.position_id})")
                # Opposing signal policy: reject (grid strategies should handle via separate logic)
                raise ValueError(f"Opposing position exists: {symbol} {pos.side.value} open, cannot open {side.value}")

        if position_id is None:
            position_id = f"{symbol}_{strategy}_{datetime.now(timezone.utc).timestamp()}"

        position = Position(
            symbol=symbol,
            side=side,
            size=size,
            entry_price=entry_price,
            strategy=strategy,
            position_id=position_id,
            stop_loss=stop_loss,
            take_profit=take_profit,
            trailing_stop=trailing_stop,
            metadata=metadata or {}
        )

        # Store position
        self.positions[position_id] = position

        # Index by symbol
        if symbol not in self.symbol_positions:
            self.symbol_positions[symbol] = []
        self.symbol_positions[symbol].append(position_id)

        # Index by strategy
        if strategy not in self.strategy_positions:
            self.strategy_positions[strategy] = []
        self.strategy_positions[strategy].append(position_id)

        logger.info(f"Opened position: {position_id} {side.value} {size} {symbol} @ {entry_price}")

        if self.on_position_open:
            self.on_position_open(position)

        return position

    def close_position(
        self,
        position_id: str,
        exit_price: Decimal,
        exit_reason: str = "manual",
        fees: Decimal = Decimal("0")
    ) -> Optional[Position]:
        """Close a position.

        PT13: realized_pnl = price_pnl - total_fees_paid (entry + exit) - funding_paid
        """
        position = self.positions.get(position_id)
        if not position:
            logger.warning(f"Position not found: {position_id}")
            return None

        if position.status == PositionStatus.CLOSED:
            logger.warning(f"Position already closed: {position_id}")
            return position

        # Calculate price PnL
        if position.side == PositionSide.LONG:
            price_pnl = (exit_price - position.entry_price) * position.size
        else:
            price_pnl = (position.entry_price - exit_price) * position.size

        # PT13: Total fees = entry fees_paid (seeded at open) + exit fees (passed now)
        total_fees = position.fees_paid + fees

        # PT13: realized PnL = price PnL - total fees - funding paid
        position.realized_pnl = price_pnl - total_fees - position.funding_paid
        position.fees_paid = total_fees  # Update to cumulative total
        position.exit_price = exit_price
        position.exit_time = datetime.now(timezone.utc)
        position.exit_reason = exit_reason
        position.status = PositionStatus.CLOSED
        position.last_update = position.exit_time

        # Move to closed
        self.closed_positions.append(position)
        if len(self.closed_positions) > self.max_closed_history:
            self.closed_positions.pop(0)

        # Remove from active
        del self.positions[position_id]

        # Clean up indices
        if position_id in self.symbol_positions.get(position.symbol, []):
            self.symbol_positions[position.symbol].remove(position_id)
        if position_id in self.strategy_positions.get(position.strategy, []):
            self.strategy_positions[position.strategy].remove(position_id)

        logger.info(f"Closed position: {position_id} @ {exit_price} | PnL: {position.realized_pnl}")

        if self.on_position_close:
            self.on_position_close(position)

        return position

    def update_position(
        self,
        position_id: str,
        current_price: Decimal,
        funding_rate: Optional[Decimal] = None
    ) -> Optional[Position]:
        """Update position with current market price."""
        position = self.positions.get(position_id)
        if not position:
            return None

        # Calculate unrealized PnL
        if position.side == PositionSide.LONG:
            position.unrealized_pnl = (current_price - position.entry_price) * position.size
        else:
            position.unrealized_pnl = (position.entry_price - current_price) * position.size

        # Check stop loss
        if position.stop_loss and not position.trailing_activated:
            if position.side == PositionSide.LONG and current_price <= position.stop_loss:
                if self.on_stop_loss_hit:
                    self.on_stop_loss_hit(position, current_price)
            elif position.side == PositionSide.SHORT and current_price >= position.stop_loss:
                if self.on_stop_loss_hit:
                    self.on_stop_loss_hit(position, current_price)

        # Check take profit
        if position.take_profit:
            if position.side == PositionSide.LONG and current_price >= position.take_profit:
                if self.on_take_profit_hit:
                    self.on_take_profit_hit(position, current_price)
            elif position.side == PositionSide.SHORT and current_price <= position.take_profit:
                if self.on_take_profit_hit:
                    self.on_take_profit_hit(position, current_price)

        # Update trailing stop
        if position.trailing_stop:
            self._update_trailing_stop(position, current_price)

        # Handle funding - apply every 8h at 00/08/16 UTC (Binance schedule)
        if funding_rate is not None:
            now = datetime.now(timezone.utc)
            last = position.funding_last_applied

            # Check if we've crossed an 8-hour boundary since last application
            should_apply = False
            if last is None:
                should_apply = True
            else:
                # Binance funding times: 00:00, 08:00, 16:00 UTC
                last_h8 = (last.hour // 8) * 8
                now_h8 = (now.hour // 8) * 8
                # Check if we moved to a new 8-hour window
                if now.date() > last.date() or now_h8 > last_h8:
                    should_apply = True

            if should_apply:
                # Funding payment = notional * rate
                # Long pays when rate > 0 (funding_paid increases = cost)
                # Short receives when rate > 0 (funding_paid decreases = income)
                notional = position.size * current_price
                funding_payment = notional * funding_rate

                if position.side == PositionSide.LONG:
                    # Long pays positive rate, receives negative rate
                    position.funding_paid += funding_payment
                else:
                    # Short receives positive rate (negative cost), pays negative rate
                    position.funding_paid -= funding_payment

                position.unrealized_pnl -= funding_payment
                position.funding_last_applied = now

                # Notify portfolio for tracking total funding cash flow
                if self.on_position_update and hasattr(self, '_portfolio_ref') and self._portfolio_ref:
                    # Record funding as a cash flow (positive = cost for long, income for short)
                    self._portfolio_ref.record_funding(funding_payment if position.side == PositionSide.LONG else -funding_payment)

        position.last_update = datetime.now(timezone.utc)

        if self.on_position_update:
            self.on_position_update(position, current_price)

        return position

    def _update_trailing_stop(self, position: Position, current_price: Decimal):
        """Update trailing stop loss."""
        if position.side == PositionSide.LONG:
            new_trailing = current_price - position.trailing_stop
            if not position.trailing_activated:
                # Activate when price moves in favor by trailing amount
                if current_price >= position.entry_price + position.trailing_stop:
                    position.trailing_activated = True
                    position.stop_loss = max(position.stop_loss or Decimal("0"), new_trailing)
            elif position.trailing_activated:
                # Only move stop loss up
                if position.stop_loss:
                    position.stop_loss = max(position.stop_loss, new_trailing)
                else:
                    position.stop_loss = new_trailing
        else:  # SHORT
            new_trailing = current_price + position.trailing_stop
            if not position.trailing_activated:
                if current_price <= position.entry_price - position.trailing_stop:
                    position.trailing_activated = True
                    position.stop_loss = min(position.stop_loss or Decimal("Infinity"), new_trailing)
            elif position.trailing_activated:
                if position.stop_loss:
                    position.stop_loss = min(position.stop_loss, new_trailing)
                else:
                    position.stop_loss = new_trailing

    def add_to_position(
        self,
        position_id: str,
        size: Decimal,
        price: Decimal,
        fees: Decimal = Decimal("0")
    ) -> Optional[Position]:
        """Add to existing position (average down/up)."""
        position = self.positions.get(position_id)
        if not position:
            return None

        if position.side == PositionSide.LONG:
            # Weighted average entry price
            total_value = position.entry_price * position.size + price * size
            position.entry_price = total_value / (position.size + size)
        else:
            total_value = position.entry_price * position.size + price * size
            position.entry_price = total_value / (position.size + size)

        position.size += size
        position.fees_paid += fees
        position.last_update = datetime.now(timezone.utc)
        position.status = PositionStatus.INCREASING

        logger.info(f"Added to position: {position_id} +{size} @ {price}, new avg: {position.entry_price}")

        return position

    def reduce_position(
        self,
        position_id: str,
        size: Decimal,
        price: Decimal,
        fees: Decimal = Decimal("0")
    ) -> Optional[Position]:
        """Reduce position size."""
        position = self.positions.get(position_id)
        if not position:
            return None

        if size >= position.size:
            # Close entirely
            return self.close_position(position_id, price, "reduce_full", fees)

        # PT13: Realized PnL for reduced portion = price_pnl - exit_fees - proportional funding/fees
        # Entry fees are proportional to size reduced; funding is proportional too
        if position.side == PositionSide.LONG:
            price_pnl = (price - position.entry_price) * size
        else:
            price_pnl = (position.entry_price - price) * size

        # Calculate proportional entry fees and funding for the reduced portion
        total_size = position.size
        proportional_entry_fees = (position.fees_paid * size / total_size) if total_size > 0 else Decimal("0")
        proportional_funding = (position.funding_paid * size / total_size) if total_size > 0 else Decimal("0")

        # Realized PnL = price PnL - exit fees - proportional entry fees - proportional funding
        position.realized_pnl += price_pnl - fees - proportional_entry_fees - proportional_funding

        # Update cumulative tracking: add exit fees, subtract proportional amounts (now realized)
        position.fees_paid += fees - proportional_entry_fees
        position.funding_paid -= proportional_funding

        # PRORATE reserved margin (Stage D: release proportional margin on reduce)
        if position.reserved_margin:
            released_margin = position.reserved_margin * size / total_size
            if hasattr(self, '_portfolio_ref') and self._portfolio_ref:
                self._portfolio_ref.release_margin(released_margin)
            position.reserved_margin -= released_margin
            logger.debug(f"Released prorated margin {released_margin} on reduce, remaining: {position.reserved_margin}")

        position.size -= size
        position.last_update = datetime.now(timezone.utc)
        position.status = PositionStatus.REDUCING

        logger.info(f"Reduced position: {position_id} -{size} @ {price}, remaining: {position.size}")

        return position

    def get_position(self, position_id: str) -> Optional[Position]:
        """Get position by ID."""
        return self.positions.get(position_id)

    def get_positions_by_symbol(self, symbol: str) -> List[Position]:
        """Get all open positions for a symbol."""
        position_ids = self.symbol_positions.get(symbol, [])
        return [self.positions[pid] for pid in position_ids if pid in self.positions]

    def get_positions_by_strategy(self, strategy: str) -> List[Position]:
        """Get all open positions for a strategy."""
        position_ids = self.strategy_positions.get(strategy, [])
        return [self.positions[pid] for pid in position_ids if pid in self.positions]

    def get_all_positions(self) -> List[Position]:
        """Get all open positions."""
        return list(self.positions.values())

    def get_total_exposure(self, symbol: Optional[str] = None) -> Decimal:
        """Get total position exposure (notional)."""
        positions = self.get_positions_by_symbol(symbol) if symbol else self.get_all_positions()
        return sum(p.size * p.entry_price for p in positions)

    def get_net_exposure(self, symbol: Optional[str] = None) -> Decimal:
        """Get net exposure (long - short)."""
        positions = self.get_positions_by_symbol(symbol) if symbol else self.get_all_positions()
        long_exposure = sum(p.size * p.entry_price for p in positions if p.side == PositionSide.LONG)
        short_exposure = sum(p.size * p.entry_price for p in positions if p.side == PositionSide.SHORT)
        return long_exposure - short_exposure

    def get_total_unrealized_pnl(self, symbol: Optional[str] = None) -> Decimal:
        """Get total unrealized PnL."""
        positions = self.get_positions_by_symbol(symbol) if symbol else self.get_all_positions()
        return sum(p.unrealized_pnl for p in positions)

    def get_total_realized_pnl(self, strategy: Optional[str] = None, since: Optional[datetime] = None) -> Decimal:
        """Get total realized PnL."""
        positions = self.closed_positions
        if strategy:
            positions = [p for p in positions if p.strategy == strategy]
        if since:
            positions = [p for p in positions if p.exit_time and p.exit_time >= since]
        return sum(p.realized_pnl for p in positions)

    def get_position_summary(self) -> Dict:
        """Get summary of all positions."""
        positions = self.get_all_positions()

        by_symbol = {}
        by_strategy = {}
        by_side = {PositionSide.LONG: Decimal("0"), PositionSide.SHORT: Decimal("0")}

        for p in positions:
            notional = p.size * p.entry_price
            by_symbol[p.symbol] = by_symbol.get(p.symbol, Decimal("0")) + notional
            by_strategy[p.strategy] = by_strategy.get(p.strategy, Decimal("0")) + notional
            by_side[p.side] += notional

        return {
            "total_positions": len(positions),
            "total_exposure": sum(p.size * p.entry_price for p in positions),
            "net_exposure": by_side[PositionSide.LONG] - by_side[PositionSide.SHORT],
            "total_unrealized_pnl": self.get_total_unrealized_pnl(),
            "by_symbol": {k: str(v) for k, v in by_symbol.items()},
            "by_strategy": {k: str(v) for k, v in by_strategy.items()},
            "by_side": {k.value: str(v) for k, v in by_side.items()}
        }

    def check_risk_limits(self, risk_limits: Dict) -> List[Dict]:
        """Check positions against risk limits."""
        violations = []

        # Max positions per symbol
        max_per_symbol = risk_limits.get("max_positions_per_symbol", 5)
        for symbol, pids in self.symbol_positions.items():
            if len(pids) > max_per_symbol:
                violations.append({
                    "type": "max_positions_per_symbol",
                    "symbol": symbol,
                    "current": len(pids),
                    "limit": max_per_symbol
                })

        # Max exposure per symbol
        max_exposure = risk_limits.get("max_exposure_per_symbol", Decimal("100000"))
        for symbol in self.symbol_positions:
            exposure = self.get_total_exposure(symbol)
            if exposure > max_exposure:
                violations.append({
                    "type": "max_exposure_per_symbol",
                    "symbol": symbol,
                    "current": str(exposure),
                    "limit": str(max_exposure)
                })

        # Max total exposure
        max_total = risk_limits.get("max_total_exposure", Decimal("500000"))
        total = self.get_total_exposure()
        if total > max_total:
            violations.append({
                "type": "max_total_exposure",
                "current": str(total),
                "limit": str(max_total)
            })

        # Max drawdown per position
        max_dd = risk_limits.get("max_drawdown_per_position", Decimal("0.10"))
        for p in self.get_all_positions():
            if p.entry_price > 0:
                dd = abs(p.unrealized_pnl) / (p.size * p.entry_price)
                if dd > max_dd:
                    violations.append({
                        "type": "max_drawdown_per_position",
                        "position_id": p.position_id,
                        "symbol": p.symbol,
                        "drawdown": str(dd),
                        "limit": str(max_dd)
                    })

        return violations

    def to_dict(self) -> Dict:
        """Serialize position manager state."""
        return {
            "positions": {pid: p.to_dict() for pid, p in self.positions.items()},
            "closed_positions": [p.to_dict() for p in self.closed_positions]
        }

    @classmethod
    def from_dict(cls, data: Dict, config: Optional[Dict] = None) -> "PositionManager":
        """Deserialize position manager state."""
        pm = cls(config)
        for pid, pdata in data.get("positions", {}).items():
            pm.positions[pid] = Position.from_dict(pdata)
            # Rebuild indices
            symbol = pdata["symbol"]
            strategy = pdata["strategy"]
            if symbol not in pm.symbol_positions:
                pm.symbol_positions[symbol] = []
            pm.symbol_positions[symbol].append(pid)
            if strategy not in pm.strategy_positions:
                pm.strategy_positions[strategy] = []
            pm.strategy_positions[strategy].append(pid)

        for pdata in data.get("closed_positions", []):
            pm.closed_positions.append(Position.from_dict(pdata))

        return pm