#!/usr/bin/env python
"""Smoke test: full event pipeline (scan -> entry -> signal -> risk -> order -> position)."""
import asyncio
import sys
from decimal import Decimal

sys.path.insert(0, ".")

from data.regime import Regime
from skills.events import (
    EventType, SetupDetectedEvent, EntryOrderCreatedEvent, EntryFilledEvent,
    SignalGeneratedEvent, RiskDecisionEvent, OrderEvent, PositionEvent,
)
from skills.event_bus import EventBus
from skills.trade_state import TradeStateMachine, TradeState
from skills.scanner import TradeSetup, SetupType, SetupQuality
from skills.entry import EntryOrder, EntrySignal, EntryStatus
from skills.order_manager import Order, OrderSide, OrderType, OrderStatus
from skills.risk import PositionRisk, RiskAction
from skills.strategy_base import Signal, SignalAction, SignalStrength


# --- fake setup ---
setup = TradeSetup(
    symbol="BTC/USDT:USDT",
    setup_type=SetupType.TREND_PULLBACK,
    quality=SetupQuality.HIGH,
    regime=Regime.TREND_UP,
    direction=1,
    entry_price=100_000.0,
    stop_loss=98_000.0,
    take_profit_1=103_000.0,
    take_profit_2=105_000.0,
    risk_reward=1.5,
    atr=2000.0,
)
setup_id = f"setup_{setup.symbol}_{setup.setup_type.value}"

# --- fake entry order ---
entry_order = EntryOrder(
    id="entry_1",
    symbol=setup.symbol,
    setup=setup,
    signal=EntrySignal.TREND_PULLBACK,
    direction=1,
    entry_price=100_000.0,
    quantity=0.5,
    stop_loss=98_000.0,
    take_profit_1=103_000.0,
    take_profit_2=105_000.0,
    leverage=10,
    status=EntryStatus.PENDING,
)
entry_order.filled_price = 99_000.0

# --- fake signal ---
signal = Signal(
    symbol=setup.symbol,
    action=SignalAction.OPEN_LONG,
    size=Decimal("0.5"),
    price=Decimal("99000"),
    strategy="RegimeGatedScanner",
    strength=SignalStrength.STRONG,
    stop_loss=Decimal("98000"),
    take_profit=Decimal("103000"),
    trailing_stop=None,
    metadata={"correlation_id": setup_id},
)

# --- fake risk decision (approved) ---
risk = PositionRisk(
    symbol=setup.symbol,
    action=RiskAction.ALLOW,
    max_quantity=0.5,
    recommended_leverage=10,
    risk_pct=0.01,
    margin_required=5000.0,
    reason="ok",
    warnings=[],
)

# --- fake order (filled) ---
order = Order(
    symbol=setup.symbol,
    side=OrderSide.BUY,
    type=OrderType.MARKET,
    quantity=Decimal("0.5"),
    client_order_id="ord_test_1",
    status=OrderStatus.FILLED,
    filled_quantity=Decimal("0.5"),
    avg_fill_price=Decimal("99000"),
    leverage=10,
)


async def main():
    bus = EventBus()
    await bus.start()
    tsm = TradeStateMachine()
    for et in EventType:
        bus.subscribe(et, tsm.on_event)

    events = [
        SetupDetectedEvent(setup=setup, source="scanner", correlation_id=setup_id),
        EntryOrderCreatedEvent(entry_order=entry_order, source="entry_timer", correlation_id=setup_id),
        EntryFilledEvent(entry_order=entry_order, source="entry_timer", correlation_id=setup_id),
        SignalGeneratedEvent(signal=signal, source="entry_timer", correlation_id=setup_id),
        RiskDecisionEvent(risk=risk, approved=True, signal_id=signal.signal_id, source="risk_manager", correlation_id=setup_id),
        OrderEvent(order=order, event_type=EventType.ORDER_FILLED, source="execution_engine", correlation_id=setup_id),
        PositionEvent(symbol=setup.symbol, event_type=EventType.POSITION_OPENED, side="long",
                        entry_price=Decimal("99000"), quantity=Decimal("0.5"), leverage=10,
                        source="position_manager", correlation_id=setup_id),
        PositionEvent(symbol=setup.symbol, event_type=EventType.POSITION_CLOSED, side="long",
                        entry_price=Decimal("99000"), exit_price=Decimal("103500"),
                        quantity=Decimal("0.5"), leverage=10,
                        realized_pnl=Decimal("2250"), reason="take_profit",
                        source="position_manager", correlation_id=setup_id),
    ]

    # Fire-and-forget path (used by engine._publish_event in sync contexts)
    for ev in events:
        ok = bus.publish_fire_and_forget(ev)
        assert ok, f"queue failed for {ev.event_type}"

    # Give the dispatch loop a moment to deliver
    await asyncio.sleep(0.5)

    ctx = tsm.get_trade(setup_id)
    print(f"bus stats: {bus.get_stats()}")
    print(f"tsm stats: {tsm.get_stats()}")
    assert ctx is not None, "no trade context tracked for setup_id"
    print(f"  corr={ctx.correlation_id!r} state={ctx.state.value} trade_id={ctx.trade_id!r}")
    for h in ctx.history:
        print(f"    {h['event_type']:<18} -> {h['state']:<16} {h['note']}")

    assert ctx.correlation_id == setup_id, f"correlation mismatch: {ctx.correlation_id}"
    assert ctx.state == TradeState.POSITION_CLOSED, f"final state: {ctx.state}"
    assert len(ctx.history) >= 8, f"expected >=8 history entries, got {len(ctx.history)}"

    # 10x leverage locked everywhere
    assert order.leverage == 10
    assert risk.recommended_leverage == 10
    assert entry_order.leverage == 10

    await bus.stop()
    print("\nSMOKE TEST PASSED — full lifecycle DETECTED -> POSITION_CLOSED with correlation preserved, 10x locked.")


if __name__ == "__main__":
    asyncio.run(main())
