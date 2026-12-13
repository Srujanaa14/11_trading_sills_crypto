"""
Typed event contracts for the trading pipeline (Phase 2).

Every component boundary speaks in events:

    SetupDetected -> EntryOrderCreated -> EntryFilled -> SignalGenerated
    -> RiskApproved / RiskRejected -> OrderPlaced -> OrderFilled
    -> PositionOpened -> PositionClosed

Events are immutable value objects: they carry their payload by reference
(the originating domain object) plus the envelope fields (event_id,
timestamp, correlation_id, source). They never mutate state themselves —
the event bus (``skills.event_bus``) and the trade state machine
(``skills.trade_state``) consume them.

Correlation: one trade keeps the same ``correlation_id`` from SetupDetected
through PositionClosed, so any subscriber (alerts, reporting, persistence)
can follow a single trade end-to-end. ``trade_id`` is the ScannerUpdate
trade identity (setup/entry id) once one exists.
"""
from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from decimal import Decimal
from enum import Enum
from typing import Any, Dict, Optional, TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover - typing only, avoids import cycles
    from .entry import EntryOrder, EntrySignal, EntryStatus
    from .order_manager import Order, OrderStatus
    from .risk import PositionRisk
    from .scanner import SetupQuality, SetupType, TradeSetup
    from .strategy_base import Signal


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _event_id() -> str:
    return f"evt_{uuid.uuid4().hex[:12]}"


class EventType(str, Enum):
    """Canonical event names (wire format / bus topics)."""

    SETUP_DETECTED = "setup.detected"
    ENTRY_CREATED = "entry.created"
    ENTRY_FILLED = "entry.filled"
    ENTRY_EXPIRED = "entry.expired"
    ENTRY_CANCELLED = "entry.cancelled"
    ENTRY_REJECTED = "entry.rejected"
    SIGNAL_GENERATED = "signal.generated"
    RISK_APPROVED = "risk.approved"
    RISK_REJECTED = "risk.rejected"
    ORDER_PLACED = "order.placed"
    ORDER_FILLED = "order.filled"
    ORDER_CANCELLED = "order.cancelled"
    ORDER_REJECTED = "order.rejected"
    POSITION_OPENED = "position.opened"
    POSITION_CLOSED = "position.closed"
    REGIME_CHANGED = "regime.changed"


@dataclass(frozen=True)
class Event:
    """Base envelope every event carries."""

    event_type: EventType
    source: str
    timestamp: datetime = field(default_factory=_now)
    event_id: str = field(default_factory=_event_id)
    correlation_id: Optional[str] = None
    trade_id: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "event_type": self.event_type.value,
            "event_id": self.event_id,
            "timestamp": self.timestamp.isoformat(),
            "source": self.source,
            "correlation_id": self.correlation_id,
            "trade_id": self.trade_id,
        }


# ----------------------------------------------------------------------
# Scanner / regime
# ----------------------------------------------------------------------

@dataclass(frozen=True)
class SetupDetectedEvent(Event):
    """Scanner found a trade setup worth handing to the entry timer."""

    setup: Optional["TradeSetup"] = None

    def __init__(
        self,
        setup: "TradeSetup",
        source: str = "scanner",
        correlation_id: Optional[str] = None,
        trade_id: Optional[str] = None,
        **envelope: Any,
    ) -> None:
        super().__init__(
            event_type=EventType.SETUP_DETECTED,
            source=source,
            correlation_id=correlation_id or f"setup_{setup.symbol}_{setup.setup_type.value}",
            trade_id=trade_id or setup.symbol,
            **envelope,
        )
        object.__setattr__(self, "setup", setup)

    @property
    def symbol(self) -> str:
        return self.setup.symbol if self.setup else ""

    @property
    def setup_type(self) -> Optional["SetupType"]:
        return self.setup.setup_type if self.setup else None

    @property
    def quality(self) -> Optional["SetupQuality"]:
        return self.setup.quality if self.setup else None

    def to_dict(self) -> Dict[str, Any]:
        data = super().to_dict()
        if self.setup is not None:
            data["setup"] = self.setup.to_dict()
        return data


@dataclass(frozen=True)
class RegimeChangedEvent(Event):
    """Detected regime for a symbol flipped since the last scan."""

    symbol: str = ""
    previous_regime: Optional[str] = None
    regime: Optional[str] = None

    def __init__(
        self,
        symbol: str,
        regime: Any,
        previous_regime: Any = None,
        source: str = "regime",
        correlation_id: Optional[str] = None,
        trade_id: Optional[str] = None,
        **envelope: Any,
    ) -> None:
        super().__init__(
            event_type=EventType.REGIME_CHANGED,
            source=source,
            correlation_id=correlation_id or f"regime_{symbol}",
            trade_id=trade_id or symbol,
            **envelope,
        )
        object.__setattr__(self, "symbol", symbol)
        object.__setattr__(self, "regime", getattr(regime, "name_str", str(regime)))
        object.__setattr__(
            self, "previous_regime",
            getattr(previous_regime, "name_str", str(previous_regime)) if previous_regime is not None else None,
        )

    def to_dict(self) -> Dict[str, Any]:
        data = super().to_dict()
        data.update({"symbol": self.symbol, "regime": self.regime, "previous_regime": self.previous_regime})
        return data


# ----------------------------------------------------------------------
# Entry timer
# ----------------------------------------------------------------------

@dataclass(frozen=True)
class EntryOrderCreatedEvent(Event):
    """Entry timer placed (or refreshed) a pending entry order."""

    entry_order: Optional["EntryOrder"] = None

    def __init__(
        self,
        entry_order: "EntryOrder",
        source: str = "entry_timer",
        correlation_id: Optional[str] = None,
        trade_id: Optional[str] = None,
        **envelope: Any,
    ) -> None:
        super().__init__(
            event_type=EventType.ENTRY_CREATED,
            source=source,
            correlation_id=correlation_id,
            trade_id=trade_id or entry_order.id,
            **envelope,
        )
        object.__setattr__(self, "entry_order", entry_order)

    @property
    def symbol(self) -> str:
        return self.entry_order.symbol if self.entry_order else ""

    @property
    def entry_signal(self) -> Optional["EntrySignal"]:
        return self.entry_order.signal if self.entry_order else None

    @property
    def status(self) -> Optional["EntryStatus"]:
        return self.entry_order.status if self.entry_order else None

    def to_dict(self) -> Dict[str, Any]:
        data = super().to_dict()
        if self.entry_order is not None:
            data["entry_order"] = self.entry_order.to_dict()
        return data


@dataclass(frozen=True)
class EntryFilledEvent(Event):
    """Pending entry order filled at a price — engine converts to a Signal."""

    entry_order: Optional["EntryOrder"] = None

    def __init__(
        self,
        entry_order: "EntryOrder",
        source: str = "entry_timer",
        correlation_id: Optional[str] = None,
        trade_id: Optional[str] = None,
        **envelope: Any,
    ) -> None:
        super().__init__(
            event_type=EventType.ENTRY_FILLED,
            source=source,
            correlation_id=correlation_id,
            trade_id=trade_id or entry_order.id,
            **envelope,
        )
        object.__setattr__(self, "entry_order", entry_order)

    @property
    def symbol(self) -> str:
        return self.entry_order.symbol if self.entry_order else ""

    @property
    def fill_price(self) -> Optional[float]:
        return self.entry_order.filled_price if self.entry_order else None

    def to_dict(self) -> Dict[str, Any]:
        data = super().to_dict()
        if self.entry_order is not None:
            data["entry_order"] = self.entry_order.to_dict()
        return data


@dataclass(frozen=True)
class EntryTerminatedEvent(Event):
    """Entry order ended without a fill: expired, cancelled, or rejected."""

    entry_order: Optional["EntryOrder"] = None
    reason: str = ""

    def __init__(
        self,
        entry_order: "EntryOrder",
        event_type: EventType,
        reason: str = "",
        source: str = "entry_timer",
        correlation_id: Optional[str] = None,
        trade_id: Optional[str] = None,
        **envelope: Any,
    ) -> None:
        if event_type not in (EventType.ENTRY_EXPIRED, EventType.ENTRY_CANCELLED, EventType.ENTRY_REJECTED):
            raise ValueError(f"EntryTerminatedEvent requires an entry terminal type, got {event_type}")
        super().__init__(
            event_type=event_type,
            source=source,
            correlation_id=correlation_id,
            trade_id=trade_id or entry_order.id,
            **envelope,
        )
        object.__setattr__(self, "entry_order", entry_order)
        object.__setattr__(self, "reason", reason)

    @property
    def symbol(self) -> str:
        return self.entry_order.symbol if self.entry_order else ""

    def to_dict(self) -> Dict[str, Any]:
        data = super().to_dict()
        data["reason"] = self.reason
        if self.entry_order is not None:
            data["entry_order"] = self.entry_order.to_dict()
        return data


# ----------------------------------------------------------------------
# Strategy signal
# ----------------------------------------------------------------------

@dataclass(frozen=True)
class SignalGeneratedEvent(Event):
    """A strategy (or entry-fill bridge) produced a Signal for the engine."""

    signal: Optional["Signal"] = None

    def __init__(
        self,
        signal: "Signal",
        source: str = "strategy",
        correlation_id: Optional[str] = None,
        trade_id: Optional[str] = None,
        **envelope: Any,
    ) -> None:
        super().__init__(
            event_type=EventType.SIGNAL_GENERATED,
            source=source,
            correlation_id=correlation_id,
            trade_id=trade_id or signal.signal_id,
            **envelope,
        )
        object.__setattr__(self, "signal", signal)

    @property
    def symbol(self) -> str:
        return self.signal.symbol if self.signal else ""

    def to_dict(self) -> Dict[str, Any]:
        data = super().to_dict()
        if self.signal is not None:
            data["signal"] = self.signal.to_dict()
        return data


# ----------------------------------------------------------------------
# Risk gate
# ----------------------------------------------------------------------

@dataclass(frozen=True)
class RiskDecisionEvent(Event):
    """Outcome of the centralized risk gate in ``engine._process_signal``."""

    risk: Optional["PositionRisk"] = None
    signal_id: Optional[str] = None

    def __init__(
        self,
        risk: "PositionRisk",
        approved: bool,
        signal_id: Optional[str] = None,
        source: str = "risk_manager",
        correlation_id: Optional[str] = None,
        trade_id: Optional[str] = None,
        **envelope: Any,
    ) -> None:
        super().__init__(
            event_type=EventType.RISK_APPROVED if approved else EventType.RISK_REJECTED,
            source=source,
            correlation_id=correlation_id,
            trade_id=trade_id or signal_id,
            **envelope,
        )
        object.__setattr__(self, "risk", risk)
        object.__setattr__(self, "signal_id", signal_id)

    @property
    def symbol(self) -> str:
        return self.risk.symbol if self.risk else ""

    @property
    def approved(self) -> bool:
        return self.event_type is EventType.RISK_APPROVED

    def to_dict(self) -> Dict[str, Any]:
        data = super().to_dict()
        data["signal_id"] = self.signal_id
        if self.risk is not None:
            data["risk"] = {
                "symbol": self.risk.symbol,
                "action": self.risk.action.value,
                "max_quantity": self.risk.max_quantity,
                "recommended_leverage": self.risk.recommended_leverage,
                "risk_pct": self.risk.risk_pct,
                "margin_required": self.risk.margin_required,
                "reason": self.risk.reason,
                "warnings": list(self.risk.warnings),
            }
        return data


# ----------------------------------------------------------------------
# Orders / positions
# ----------------------------------------------------------------------

@dataclass(frozen=True)
class OrderEvent(Event):
    """Lifecycle event for an ``Order`` (placed / filled / cancelled / rejected)."""

    order: Optional["Order"] = None

    def __init__(
        self,
        order: "Order",
        event_type: EventType,
        source: str = "order_manager",
        correlation_id: Optional[str] = None,
        trade_id: Optional[str] = None,
        **envelope: Any,
    ) -> None:
        if event_type not in (EventType.ORDER_PLACED, EventType.ORDER_FILLED, EventType.ORDER_CANCELLED, EventType.ORDER_REJECTED):
            raise ValueError(f"OrderEvent requires an order lifecycle type, got {event_type}")
        super().__init__(
            event_type=event_type,
            source=source,
            correlation_id=correlation_id,
            trade_id=trade_id or order.client_order_id,
            **envelope,
        )
        object.__setattr__(self, "order", order)

    @property
    def symbol(self) -> str:
        return self.order.symbol if self.order else ""

    @property
    def status(self) -> Optional["OrderStatus"]:
        return self.order.status if self.order else None

    def to_dict(self) -> Dict[str, Any]:
        data = super().to_dict()
        if self.order is not None:
            data["order"] = self.order.to_dict()
        return data


@dataclass(frozen=True)
class PositionEvent(Event):
    """Position lifecycle event (opened / closed) with realized PnL on close."""

    symbol: str = ""
    side: str = ""
    entry_price: Optional[Decimal] = None
    exit_price: Optional[Decimal] = None
    quantity: Optional[Decimal] = None
    leverage: int = 10
    realized_pnl: Optional[Decimal] = None
    reason: str = ""

    def __init__(
        self,
        symbol: str,
        event_type: EventType,
        side: str = "",
        entry_price: Optional[Decimal] = None,
        exit_price: Optional[Decimal] = None,
        quantity: Optional[Decimal] = None,
        leverage: int = 10,
        realized_pnl: Optional[Decimal] = None,
        reason: str = "",
        source: str = "position_manager",
        correlation_id: Optional[str] = None,
        trade_id: Optional[str] = None,
        **envelope: Any,
    ) -> None:
        if event_type not in (EventType.POSITION_OPENED, EventType.POSITION_CLOSED):
            raise ValueError(f"PositionEvent requires a position lifecycle type, got {event_type}")
        super().__init__(
            event_type=event_type,
            source=source,
            correlation_id=correlation_id,
            trade_id=trade_id or symbol,
            **envelope,
        )
        object.__setattr__(self, "symbol", symbol)
        object.__setattr__(self, "side", side)
        object.__setattr__(self, "entry_price", entry_price)
        object.__setattr__(self, "exit_price", exit_price)
        object.__setattr__(self, "quantity", quantity)
        object.__setattr__(self, "leverage", leverage)
        object.__setattr__(self, "realized_pnl", realized_pnl)
        object.__setattr__(self, "reason", reason)

    def to_dict(self) -> Dict[str, Any]:
        data = super().to_dict()
        data.update({
            "symbol": self.symbol,
            "side": self.side,
            "entry_price": str(self.entry_price) if self.entry_price is not None else None,
            "exit_price": str(self.exit_price) if self.exit_price is not None else None,
            "quantity": str(self.quantity) if self.quantity is not None else None,
            "leverage": self.leverage,
            "realized_pnl": str(self.realized_pnl) if self.realized_pnl is not None else None,
            "reason": self.reason,
        })
        return data


#: All concrete event classes, for bus introspection / contract tests.
EVENT_CLASSES = (
    SetupDetectedEvent,
    RegimeChangedEvent,
    EntryOrderCreatedEvent,
    EntryFilledEvent,
    EntryTerminatedEvent,
    SignalGeneratedEvent,
    RiskDecisionEvent,
    OrderEvent,
    PositionEvent,
)
