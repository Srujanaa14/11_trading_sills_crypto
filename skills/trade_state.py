"""
Trade state machine: formal lifecycle for one trade, end-to-end (Phase 2).

A trade moves through a strictly ordered lifecycle, driven by events from
the bus (see ``skills.events``):

    DETECTED -> ENTRY_PENDING -> ENTRY_FILLED -> SIGNAL_ISSUED
             -> RISK_APPROVED -> ORDER_PLACED -> POSITION_OPEN -> POSITION_CLOSED

Terminal failure exits: ENTRY_TERMINATED (expired/cancelled/rejected),
RISK_REJECTED, ORDER_FAILED, CANCELLED, FAILED.

The machine *validates* every transition: an event that doesn't make sense
for the trade's current state is rejected (logged, counted) instead of
silently corrupting state. Valid events append to the trade's history, so
any subscriber can replay exactly how a trade lived and died.

Correlation: trades are keyed by ``correlation_id`` when present, falling
back to ``trade_id``. Events arriving without a prior SETUP_DETECTED (e.g.
direct strategy signals) implicitly create their trade context — flagged
with a warning in history — so the fast paths stay fast.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional

from .events import Event, EventType

logger = logging.getLogger(__name__)


def _now() -> datetime:
    return datetime.now(timezone.utc)


class TradeState(str, Enum):
    """Lifecycle states for a single trade."""

    DETECTED = "detected"              # scanner found a setup
    ENTRY_PENDING = "entry_pending"    # entry order resting
    ENTRY_FILLED = "entry_filled"      # pending entry filled
    SIGNAL_ISSUED = "signal_issued"    # Signal produced for the engine
    RISK_APPROVED = "risk_approved"    # risk gate passed
    RISK_REJECTED = "risk_rejected"    # risk gate refused (terminal)
    ORDER_PLACED = "order_placed"      # execution order sent
    POSITION_OPEN = "position_open"    # position live
    POSITION_CLOSED = "position_closed"  # terminal (success exit)
    ENTRY_TERMINATED = "entry_terminated"  # expired/cancelled/rejected (terminal)
    ORDER_FAILED = "order_failed"      # order cancelled/rejected (terminal)
    FAILED = "failed"                  # anything else terminal

    @property
    def is_terminal(self) -> bool:
        return self in TERMINAL_STATES


TERMINAL_STATES = frozenset({
    TradeState.POSITION_CLOSED,
    TradeState.RISK_REJECTED,
    TradeState.ENTRY_TERMINATED,
    TradeState.ORDER_FAILED,
    TradeState.FAILED,
})

# EventType -> TradeState it drives the trade into.
_EVENT_TARGET: Dict[EventType, TradeState] = {
    EventType.SETUP_DETECTED: TradeState.DETECTED,
    EventType.ENTRY_CREATED: TradeState.ENTRY_PENDING,
    EventType.ENTRY_FILLED: TradeState.ENTRY_FILLED,
    EventType.ENTRY_EXPIRED: TradeState.ENTRY_TERMINATED,
    EventType.ENTRY_CANCELLED: TradeState.ENTRY_TERMINATED,
    EventType.ENTRY_REJECTED: TradeState.ENTRY_TERMINATED,
    EventType.SIGNAL_GENERATED: TradeState.SIGNAL_ISSUED,
    EventType.RISK_APPROVED: TradeState.RISK_APPROVED,
    EventType.RISK_REJECTED: TradeState.RISK_REJECTED,
    EventType.ORDER_PLACED: TradeState.ORDER_PLACED,
    EventType.ORDER_FILLED: TradeState.POSITION_OPEN,
    EventType.ORDER_CANCELLED: TradeState.ORDER_FAILED,
    EventType.ORDER_REJECTED: TradeState.ORDER_FAILED,
    EventType.POSITION_OPENED: TradeState.POSITION_OPEN,
    EventType.POSITION_CLOSED: TradeState.POSITION_CLOSED,
}

# Allowed (current_state -> next_state) edges. REGIME_CHANGED is handled
# separately as informational history (valid in any non-terminal state).
_ALLOWED: Dict[TradeState, set] = {
    TradeState.DETECTED: {TradeState.ENTRY_PENDING, TradeState.ENTRY_TERMINATED, TradeState.SIGNAL_ISSUED},
    TradeState.ENTRY_PENDING: {TradeState.ENTRY_FILLED, TradeState.ENTRY_TERMINATED, TradeState.SIGNAL_ISSUED},
    TradeState.ENTRY_FILLED: {TradeState.SIGNAL_ISSUED, TradeState.FAILED},
    TradeState.SIGNAL_ISSUED: {TradeState.RISK_APPROVED, TradeState.RISK_REJECTED, TradeState.ORDER_PLACED, TradeState.FAILED},
    TradeState.RISK_APPROVED: {TradeState.ORDER_PLACED, TradeState.ORDER_FAILED, TradeState.FAILED,
                                TradeState.POSITION_OPEN},
    TradeState.RISK_REJECTED: set(),
    TradeState.ORDER_PLACED: {TradeState.POSITION_OPEN, TradeState.ORDER_FAILED, TradeState.FAILED},
    TradeState.POSITION_OPEN: {TradeState.POSITION_CLOSED, TradeState.FAILED},
    TradeState.POSITION_CLOSED: set(),
    TradeState.ENTRY_TERMINATED: set(),
    TradeState.ORDER_FAILED: set(),
    TradeState.FAILED: set(),
}

# States from which a trade may be born implicitly (orphan events).
_BIRTH_STATES = frozenset({
    TradeState.DETECTED,
    TradeState.SIGNAL_ISSUED,
    TradeState.POSITION_OPEN,
})


@dataclass
class TradeContext:
    """Everything known about one trade's life."""

    correlation_id: str
    trade_id: Optional[str] = None
    symbol: str = ""
    state: TradeState = TradeState.DETECTED
    created_at: datetime = field(default_factory=_now)
    updated_at: datetime = field(default_factory=_now)
    history: List[Dict[str, Any]] = field(default_factory=list)
    orphan: bool = False

    def record(self, event: Event, note: str = "") -> None:
        self.history.append({
            "event_type": event.event_type.value,
            "event_id": event.event_id,
            "state": self.state.value,
            "timestamp": event.timestamp.isoformat(),
            "source": event.source,
            "note": note,
        })
        self.updated_at = _now()
        if event.trade_id and not self.trade_id:
            self.trade_id = event.trade_id
        sym = getattr(event, "symbol", "")
        if sym and not self.symbol:
            self.symbol = sym

    @property
    def is_terminal(self) -> bool:
        return self.state.is_terminal

    @property
    def is_active(self) -> bool:
        return not self.is_terminal

    def to_dict(self) -> Dict[str, Any]:
        return {
            "correlation_id": self.correlation_id,
            "trade_id": self.trade_id,
            "symbol": self.symbol,
            "state": self.state.value,
            "terminal": self.is_terminal,
            "orphan": self.orphan,
            "created_at": self.created_at.isoformat(),
            "updated_at": self.updated_at.isoformat(),
            "history": list(self.history),
        }


class InvalidTransitionError(Exception):
    """Raised internally when an event cannot move a trade from its state."""


class TradeStateMachine:
    """
    Tracks every trade's lifecycle by consuming bus events.

    Wire it onto the bus:

        sm = TradeStateMachine()
        for t in EventType:
            bus.subscribe(t, sm.handle_event)

    Or call ``handle_event`` directly from any component.
    """

    def __init__(self) -> None:
        self._trades: Dict[str, TradeContext] = {}
        self._stats = {"accepted": 0, "rejected": 0, "orphans": 0, "regime_notes": 0}

    # ------------------------------------------------------------------
    # Event intake
    # ------------------------------------------------------------------

    def handle_event(self, event: Event) -> bool:
        """
        Apply one event. Returns True if accepted (state moved or regime
        noted), False if rejected as an invalid transition.
        """
        key = event.correlation_id or event.trade_id
        if not key:
            logger.warning("Event %s has no correlation_id/trade_id; cannot track", event.event_type.value)
            self._stats["rejected"] += 1
            return False

        # Regime changes are informational: record, don't transition.
        if event.event_type is EventType.REGIME_CHANGED:
            ctx = self._trades.get(key)
            if ctx and ctx.is_active:
                ctx.record(event, note="regime_changed")
                self._stats["regime_notes"] += 1
                return True
            return False

        target = _EVENT_TARGET.get(event.event_type)
        if target is None:
            self._stats["rejected"] += 1
            return False

        ctx = self._trades.get(key)
        if ctx is None:
            if target not in _BIRTH_STATES:
                logger.warning(
                    "Orphan %s for unknown trade %s cannot birth in %s",
                    event.event_type.value, key, target.value,
                )
                self._stats["rejected"] += 1
                return False
            ctx = TradeContext(correlation_id=key, state=target, orphan=True)
            ctx.record(event, note="orphan_birth")
            self._trades[key] = ctx
            self._stats["orphans"] += 1
            self._stats["accepted"] += 1
            logger.debug("Trade %s born implicitly at %s via %s (no SETUP_DETECTED)", key, target.value, event.event_type.value)
            return True

        # Idempotent re-delivery: same state via same event type is a no-op accept.
        # (Bus retries / duplicate publishes must not corrupt the lifecycle.)
        if ctx.state is target:
            ctx.record(event, note="duplicate_ignored")
            self._stats["accepted"] += 1
            return True

        if target not in _ALLOWED.get(ctx.state, set()):
            logger.warning(
                "Invalid transition for trade %s: %s --%s--> %s rejected",
                key, ctx.state.value, event.event_type.value, target.value,
            )
            self._stats["rejected"] += 1
            return False

        ctx.state = target
        ctx.record(event)
        self._stats["accepted"] += 1
        logger.debug("Trade %s -> %s via %s", key, target.value, event.event_type.value)
        return True

    # Async adapter matching the bus handler signature
    async def on_event(self, event: Event) -> None:
        self.handle_event(event)

    # ------------------------------------------------------------------
    # Queries
    # ------------------------------------------------------------------

    def get_trade(self, correlation_id: str) -> Optional[TradeContext]:
        return self._trades.get(correlation_id)

    def get_active_trades(self) -> List[TradeContext]:
        return [t for t in self._trades.values() if t.is_active]

    def get_trades_by_state(self, state: TradeState) -> List[TradeContext]:
        return [t for t in self._trades.values() if t.state is state]

    def get_trades_by_symbol(self, symbol: str) -> List[TradeContext]:
        return [t for t in self._trades.values() if t.symbol == symbol]

    def prune_terminal(self, older_than_seconds: float = 86_400) -> int:
        """Drop terminal trades older than the horizon. Returns count pruned."""
        cutoff = _now().timestamp() - older_than_seconds
        doomed = [k for k, t in self._trades.items()
                  if t.is_terminal and t.updated_at.timestamp() < cutoff]
        for k in doomed:
            del self._trades[k]
        return len(doomed)

    def get_stats(self) -> Dict[str, Any]:
        by_state: Dict[str, int] = {}
        for t in self._trades.values():
            by_state[t.state.value] = by_state.get(t.state.value, 0) + 1
        return {**self._stats, "tracked": len(self._trades), "by_state": by_state}

    def snapshot(self) -> List[Dict[str, Any]]:
        return [t.to_dict() for t in self._trades.values()]


__all__ = [
    "TradeState",
    "TradeContext",
    "TradeStateMachine",
    "InvalidTransitionError",
    "TERMINAL_STATES",
]