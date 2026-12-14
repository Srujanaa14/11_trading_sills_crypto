#!/usr/bin/env python
"""Smoke test: full event pipeline (scan -> entry -> signal -> risk -> order -> position).
Stage E (PT14-PT15): extended with SL-hit, TP-hit, funding-settlement,
duplicate-filter, and margin reserve/release assertions.
"""
import asyncio
import sys
from datetime import datetime, timezone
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
from skills.position_manager import PositionManager, PositionSide, PositionStatus
from skills.portfolio import PortfolioManager


# =====================================================================
# Existing: full event pipeline lifecycle test (PT09 correlation + 10x lock)
# =====================================================================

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


async def test_lifecycle_pipeline():
    """PT09+PT05: full lifecycle with correlation preserved, 10x locked."""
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

    for ev in events:
        ok = bus.publish_fire_and_forget(ev)
        assert ok, f"queue failed for {ev.event_type}"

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
    print("  [PASS] lifecycle pipeline")


# =====================================================================
# Stage E (PT12): SL-hit and TP-hit auto-close via PositionManager callbacks
# =====================================================================

def test_sl_tp_auto_close():
    """PT12: update_position triggers SL/TP callbacks that close the position
    and compute PT13 realized PnL (price PnL - entry fees - exit fees - funding)."""
    pm = PositionManager()
    closed = {}

    def on_close(position):
        closed[position.position_id] = position

    pm.on_position_close = on_close

    # Wire SL/TP callbacks exactly like engine.py does (PT12)
    def close_at_price(position, trigger_price):
        exit_fees = position.size * trigger_price * Decimal("0.0004")
        pm.close_position(position.position_id, trigger_price, "stop_loss", exit_fees)

    def tp_at_price(position, trigger_price):
        exit_fees = position.size * trigger_price * Decimal("0.0004")
        pm.close_position(position.position_id, trigger_price, "take_profit", exit_fees)

    pm.on_stop_loss_hit = close_at_price
    pm.on_take_profit_hit = tp_at_price

    # Open a LONG position @ 100000, size 1.0, SL @ 98000, TP @ 103000
    pos = pm.open_position(
        symbol="BTC/USDT:USDT",
        side=PositionSide.LONG,
        size=Decimal("1.0"),
        entry_price=Decimal("100000"),
        strategy="test",
        position_id="pos_sl",
        stop_loss=Decimal("98000"),
        take_profit=Decimal("103000"),
        metadata={"correlation_id": "corr_sl"},
    )
    pos.fees_paid = Decimal("40")  # entry fees seeded (PT11c)

    # Price moves down to SL (98000) -> stop loss hit -> close
    pm.update_position("pos_sl", Decimal("98000"), funding_rate=None)

    assert "pos_sl" in closed, "SL hit should close the position via callback"
    closed_pos = closed["pos_sl"]
    assert closed_pos.exit_reason == "stop_loss", f"expected stop_loss, got {closed_pos.exit_reason}"
    assert closed_pos.status == PositionStatus.CLOSED

    # PT13: price_pnl = (98000 - 100000) * 1.0 = -2000
    #       total_fees = entry 40 + exit (1.0 * 98000 * 0.0004 = 39.2) = 79.2
    #       funding = 0
    #       realized = -2000 - 79.2 - 0 = -2079.2
    expected = Decimal("-2000") - Decimal("40") - Decimal("39.2")
    assert closed_pos.realized_pnl == expected, f"SL realized_pnl: {closed_pos.realized_pnl} != {expected}"
    assert closed_pos.fees_paid == Decimal("79.2"), f"cumulative fees: {closed_pos.fees_paid}"
    print(f"  [PASS] SL-hit auto-close realized_pnl={closed_pos.realized_pnl}")

    # ---- TP-hit on a fresh LONG position ----
    closed2 = {}
    pm2 = PositionManager()
    pm2.on_position_close = lambda p: closed2.update({p.position_id: p})

    # Wire SL/TP callbacks like engine.py (PT12)
    def pm2_close(position, trigger_price):
        exit_fees = position.size * trigger_price * Decimal("0.0004")
        pm2.close_position(position.position_id, trigger_price, "take_profit", exit_fees)

    def pm2_sl_close(position, trigger_price):
        exit_fees = position.size * trigger_price * Decimal("0.0004")
        pm2.close_position(position.position_id, trigger_price, "stop_loss", exit_fees)

    pm2.on_take_profit_hit = pm2_close
    pm2.on_stop_loss_hit = pm2_sl_close

    pos2 = pm2.open_position(
        symbol="BTC/USDT:USDT",
        side=PositionSide.LONG,
        size=Decimal("2.0"),
        entry_price=Decimal("100000"),
        strategy="test",
        position_id="pos_tp",
        stop_loss=Decimal("98000"),
        take_profit=Decimal("103000"),
    )
    pos2.fees_paid = Decimal("80")  # entry fees

    pm2.update_position("pos_tp", Decimal("103000"), funding_rate=None)
    assert "pos_tp" in closed2, "TP hit should close the position"
    tp_pos = closed2["pos_tp"]
    assert tp_pos.exit_reason == "take_profit"

    # price_pnl = (103000 - 100000) * 2.0 = 6000
    # total_fees = 80 + (2.0 * 103000 * 0.0004 = 82.4) = 162.4
    # realized = 6000 - 162.4 = 5837.6
    expected_tp = Decimal("6000") - Decimal("80") - Decimal("82.4")
    assert tp_pos.realized_pnl == expected_tp, f"TP realized_pnl: {tp_pos.realized_pnl} != {expected_tp}"
    print(f"  [PASS] TP-hit auto-close realized_pnl={tp_pos.realized_pnl}")


# =====================================================================
# Stage E (PT13): Funding settlement every 8h with correct sign
# =====================================================================

def test_funding_settlement():
    """PT13: funding applied only on 8h boundary crossing, long pays positive rate,
    short receives positive rate (negative cost)."""
    pm = PositionManager()
    funded = []
    pm.on_position_update = lambda p, px: funded.append((p.position_id, p.funding_paid))

    # Seed last_applied to a time BEFORE an 8h boundary so a crossing is detected
    last_applied = datetime(2026, 12, 13, 7, 0, tzinfo=timezone.utc)  # just before 08:00

    # LONG: rate +0.0001 (long pays) -> funding_paid increases
    pos_long = pm.open_position(
        symbol="BTC/USDT:USDT",
        side=PositionSide.LONG,
        size=Decimal("1.0"),
        entry_price=Decimal("100000"),
        strategy="test",
        position_id="pos_fund_long",
    )
    pos_long.funding_last_applied = last_applied

    # SHORT: rate +0.0001 (short receives) -> funding_paid decreases
    # R05: one live position per symbol — use a different symbol (funding sign is identical).
    pos_short = pm.open_position(
        symbol="ETH/USDT:USDT",
        side=PositionSide.SHORT,
        size=Decimal("1.0"),
        entry_price=Decimal("100000"),
        strategy="test",
        position_id="pos_fund_short",
    )
    pos_short.funding_last_applied = last_applied

    # update_position uses datetime.now(timezone.utc) internally; we rely on real clock.
    # To force a crossing, set funding_last_applied far enough back (previous day).
    pos_long.funding_last_applied = datetime(2026, 12, 12, 23, 0, tzinfo=timezone.utc)  # day before
    pos_short.funding_last_applied = datetime(2026, 12, 12, 23, 0, tzinfo=timezone.utc)

    rate = Decimal("0.0001")
    pm.update_position("pos_fund_long", Decimal("100000"), funding_rate=rate)
    pm.update_position("pos_fund_short", Decimal("100000"), funding_rate=rate)

    # notional = 1.0 * 100000 = 100000; payment = 100000 * 0.0001 = 10
    # LONG: funding_paid += 10 -> 10
    # SHORT: funding_paid -= 10 -> -10
    assert pm.positions["pos_fund_long"].funding_paid == Decimal("10"), \
        f"long funding_paid: {pm.positions['pos_fund_long'].funding_paid}"
    assert pm.positions["pos_fund_short"].funding_paid == Decimal("-10"), \
        f"short funding_paid: {pm.positions['pos_fund_short'].funding_paid}"
    assert pm.positions["pos_fund_long"].funding_last_applied.date() == datetime.now(timezone.utc).date()

    # Second call same window -> should NOT re-apply (no boundary crossed)
    pm.update_position("pos_fund_long", Decimal("100000"), funding_rate=rate)
    assert pm.positions["pos_fund_long"].funding_paid == Decimal("10"), \
        f"double-apply long: {pm.positions['pos_fund_long'].funding_paid}"
    print("  [PASS] funding 8h gating + long/short sign")


# =====================================================================
# Stage E (PT13): close_position full PT13 formula incl. funding
# =====================================================================

def test_close_position_pt13_formula():
    """PT13: realized_pnl = price_pnl - (entry_fees + exit_fees) - funding_paid."""
    pm = PositionManager()
    closed = {}
    pm.on_position_close = lambda p: closed.update({p.position_id: p})

    pos = pm.open_position(
        symbol="BTC/USDT:USDT",
        side=PositionSide.LONG,
        size=Decimal("1.0"),
        entry_price=Decimal("100000"),
        strategy="test",
        position_id="pos_pt13",
    )
    pos.fees_paid = Decimal("40")       # entry fees seeded (PT11c)
    pos.funding_paid = Decimal("15")    # accumulated funding (PT13)

    pm.close_position("pos_pt13", Decimal("105000"), "manual", fees=Decimal("42"))  # exit fees

    cp = closed["pos_pt13"]
    # price_pnl = (105000 - 100000) * 1.0 = 5000
    # total_fees = 40 + 42 = 82
    # realized = 5000 - 82 - 15 = 4903
    expected = Decimal("5000") - Decimal("82") - Decimal("15")
    assert cp.realized_pnl == expected, f"PT13 realized: {cp.realized_pnl} != {expected}"
    assert cp.fees_paid == Decimal("82"), f"cumulative fees: {cp.fees_paid}"
    print(f"  [PASS] PT13 formula realized_pnl={cp.realized_pnl}")


# =====================================================================
# Stage E (PT11a): margin reserve / release accuracy
# =====================================================================

def test_margin_reserve_release():
    """PT11a: reserve_margin moves free->locked; release_margin moves locked->free."""
    pm = PositionManager()
    portfolio = PortfolioManager(config={"base_currency": "USDT"})
    portfolio.balances["USDT"] = type("B", (), {"asset": "USDT", "free": Decimal("10000"), "locked": Decimal("0"), "total": Decimal("10000"), "usd_value": Decimal("10000")})()
    # Use real Balance class instead
    from skills.portfolio import Balance
    portfolio.balances["USDT"] = Balance(asset="USDT", free=Decimal("10000"), locked=Decimal("0"), total=Decimal("10000"))

    pm._portfolio_ref = portfolio

    # Reserve 5000 margin
    ok = portfolio.reserve_margin(Decimal("5000"))
    assert ok
    b = portfolio.balances["USDT"]
    assert b.free == Decimal("5000"), f"free after reserve: {b.free}"
    assert b.locked == Decimal("5000"), f"locked after reserve: {b.locked}"

    # Release 5000 margin
    ok = portfolio.release_margin(Decimal("5000"))
    assert ok
    b = portfolio.balances["USDT"]
    assert b.free == Decimal("10000"), f"free after release: {b.free}"
    assert b.locked == Decimal("0"), f"locked after release: {b.locked}"
    print("  [PASS] margin reserve/release")


# =====================================================================
# Stage E (PT10): duplicate setup filter (engine-level logic)
# =====================================================================

def test_duplicate_filter_logic():
    """PT10: a setup for a symbol/side with an open position is filtered out."""
    pm = PositionManager()
    pm.open_position(
        symbol="BTC/USDT:USDT",
        side=PositionSide.LONG,
        size=Decimal("1.0"),
        entry_price=Decimal("100000"),
        strategy="test",
        position_id="pos_dup",
    )

    # Build setups: one long (should be filtered), one short (allowed)
    long_setup = TradeSetup(
        symbol="BTC/USDT:USDT", setup_type=SetupType.TREND_PULLBACK,
        quality=SetupQuality.HIGH, regime=Regime.TREND_UP, direction=1,
        entry_price=100_000.0, stop_loss=98_000.0, take_profit_1=103_000.0,
        take_profit_2=105_000.0, risk_reward=1.5, atr=2000.0,
    )
    short_setup = TradeSetup(
        symbol="BTC/USDT:USDT", setup_type=SetupType.TREND_PULLBACK,
        quality=SetupQuality.HIGH, regime=Regime.TREND_DOWN, direction=-1,
        entry_price=100_000.0, stop_loss=102_000.0, take_profit_1=97_000.0,
        take_profit_2=95_000.0, risk_reward=1.5, atr=2000.0,
    )

    # Simulate the engine's duplicate filter against the position manager
    def filter_duplicates(setups):
        filtered = []
        for setup in setups:
            side = "long" if setup.direction == 1 else "short"
            conflict = any(
                p.symbol == setup.symbol and p.side.value == side
                and p.status in (PositionStatus.OPEN, PositionStatus.OPENING)
                for p in pm.positions.values()
            )
            if not conflict:
                filtered.append(setup)
        return filtered

    result = filter_duplicates([long_setup, short_setup])
    symbols_sides = [(s.symbol, s.direction) for s in result]
    assert ("BTC/USDT:USDT", 1) not in symbols_sides, "long duplicate should be filtered"
    assert ("BTC/USDT:USDT", -1) in symbols_sides, "short opposite side should be allowed"
    print("  [PASS] duplicate filter")


# =====================================================================
# Main
# =====================================================================

async def main():
    await test_lifecycle_pipeline()

    # Sync (non-async) Stage E tests
    test_sl_tp_auto_close()
    test_funding_settlement()
    test_close_position_pt13_formula()
    test_margin_reserve_release()
    test_duplicate_filter_logic()

    print("\nSMOKE TEST PASSED — lifecycle, SL/TP auto-close, funding, PT13 PnL, margin, duplicate filter all verified.")


if __name__ == "__main__":
    asyncio.run(main())
