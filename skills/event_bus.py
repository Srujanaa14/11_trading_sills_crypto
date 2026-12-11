"""
Event bus for decoupled component communication (Phase 2).

Provides async publish/subscribe with:
- Type-safe handlers per event type
- Automatic correlation_id propagation
- Start/stop lifecycle for background handlers
- In-memory delivery with optional persistence hook
"""

from __future__ import annotations

import asyncio
import logging
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Awaitable, Callable, Dict, List, Optional, Set, Type

from .events import Event, EventType, EVENT_CLASSES

logger = logging.getLogger(__name__)

# Handler signature: receives the event, returns None or awaitable
EventHandler = Callable[[Event], Awaitable[None] | None]


@dataclass
class Subscription:
    """A single handler subscription with optional filter."""
    handler: EventHandler
    event_type: EventType
    filter_fn: Optional[Callable[[Event], bool]] = None
    subscription_id: str = field(default_factory=lambda: f"sub_{datetime.now(timezone.utc).timestamp()}")


class EventBus:
    """
    Async event bus with typed subscriptions and correlation tracking.

    Usage:
        bus = EventBus()
        await bus.start()

        # Subscribe
        async def on_setup(event: SetupDetectedEvent):
            await entry_timer.on_setup_detected(event.setup)
        bus.subscribe(EventType.SETUP_DETECTED, on_setup)

        # Publish
        await bus.publish(SetupDetectedEvent(setup=my_setup))

        await bus.stop()
    """

    def __init__(self, max_queue_size: int = 10_000) -> None:
        self._subscriptions: Dict[EventType, List[Subscription]] = defaultdict(list)
        self._running = False
        self._queue: asyncio.Queue[Event] = asyncio.Queue(maxsize=max_queue_size)
        self._dispatch_task: Optional[asyncio.Task] = None
        self._handler_tasks: Set[asyncio.Task] = set()
        self._persist_hook: Optional[Callable[[Event], Awaitable[None]]] = None
        self._stats = {
            "published": 0,
            "delivered": 0,
            "failed": 0,
            "dropped": 0,
        }

    def set_persistence_hook(self, hook: Callable[[Event], Awaitable[None]]) -> None:
        """Optional async hook called for every published event (e.g., write to DB/Redis)."""
        self._persist_hook = hook

    def publish_fire_and_forget(self, event: Event) -> bool:
        """
        Synchronous, non-blocking publish for steady hosting contexts or
        sync callbacks that cannot await.

        Queues directly (the background dispatch loop delivers to handlers),
        so engine code never has to await or schedule a coroutine that might
        run outside the host's loop. Returns False if the bus is stopped or
        the queue is full.
        """
        if not self._running:
            logger.warning("EventBus not running, dropping event %s", event.event_type.value)
            self._stats["dropped"] += 1
            return False
        try:
            self._queue.put_nowait(event)
            self._stats["published"] += 1
            return True
        except asyncio.QueueFull:
            logger.error("EventBus queue full, dropping event %s", event.event_type.value)
            self._stats["dropped"] += 1
            return False

    def subscribe(
        self,
        event_type: EventType,
        handler: EventHandler,
        *,
        filter_fn: Optional[Callable[[Event], bool]] = None,
    ) -> str:
        """
        Register a handler for an event type.

        Returns:
            subscription_id: use with unsubscribe() to remove later
        """
        sub = Subscription(handler=handler, event_type=event_type, filter_fn=filter_fn)
        self._subscriptions[event_type].append(sub)
        logger.debug("Subscribed %s to %s", sub.subscription_id, event_type.value)
        return sub.subscription_id

    def unsubscribe(self, subscription_id: str) -> bool:
        """Remove a subscription by its ID. Returns True if found and removed."""
        for event_type, subs in self._subscriptions.items():
            for i, sub in enumerate(subs):
                if sub.subscription_id == subscription_id:
                    subs.pop(i)
                    logger.debug("Unsubscribed %s from %s", subscription_id, event_type.value)
                    return True
        return False

    def unsubscribe_all(self, event_type: Optional[EventType] = None) -> int:
        """Remove all subscriptions, optionally for a single event type."""
        count = 0
        if event_type:
            count = len(self._subscriptions.get(event_type, []))
            self._subscriptions[event_type].clear()
        else:
            for subs in self._subscriptions.values():
                count += len(subs)
                subs.clear()
        return count

    def get_subscriber_count(self, event_type: EventType) -> int:
        return len(self._subscriptions.get(event_type, []))

    async def start(self) -> None:
        """Start the background dispatch loop."""
        if self._running:
            return
        self._running = True
        self._dispatch_task = asyncio.create_task(self._dispatch_loop(), name="event_bus_dispatch")
        logger.info("EventBus started")

    async def stop(self, timeout: float = 5.0) -> None:
        """Stop the bus, waiting for in-flight handlers to complete."""
        if not self._running:
            return
        self._running = False

        # Stop accepting new events
        if self._dispatch_task:
            self._dispatch_task.cancel()
            try:
                await asyncio.wait_for(self._dispatch_task, timeout=timeout)
            except asyncio.CancelledError:
                pass

        # Wait for running handlers
        if self._handler_tasks:
            try:
                await asyncio.wait_for(
                    asyncio.gather(*self._handler_tasks, return_exceptions=True),
                    timeout=timeout,
                )
            except asyncio.TimeoutError:
                logger.warning("Some handlers did not complete within timeout")

        self._handler_tasks.clear()
        logger.info("EventBus stopped (stats: %s)", self._stats)

    async def publish(self, event: Event) -> bool:
        """
        Publish an event to all matching subscribers.

        Returns True if queued, False if bus is stopped or queue full.
        """
        if not self._running:
            logger.warning("EventBus not running, dropping event %s", event.event_type.value)
            self._stats["dropped"] += 1
            return False

        try:
            self._queue.put_nowait(event)
            self._stats["published"] += 1
            return True
        except asyncio.QueueFull:
            logger.error("EventBus queue full, dropping event %s", event.event_type.value)
            self._stats["dropped"] += 1
            return False

    async def publish_sync(self, event: Event, timeout: float = 10.0) -> bool:
        """
        Publish and wait for all handlers to complete.
        Use for critical paths where you need delivery confirmation.
        """
        if not self._running:
            return False

        subs = self._subscriptions.get(event.event_type, [])
        if not subs:
            return True

        # Filter subscriptions
        targets = [s for s in subs if s.filter_fn is None or s.filter_fn(event)]

        if not targets:
            return True

        # Run all handlers and wait
        tasks = [asyncio.create_task(self._safe_invoke(sub.handler, event), name=f"handler_{sub.subscription_id}") for sub in targets]
        self._handler_tasks.update(tasks)
        try:
            results = await asyncio.wait_for(
                asyncio.gather(*tasks, return_exceptions=True),
                timeout=timeout,
            )
            for r in results:
                if isinstance(r, Exception):
                    self._stats["failed"] += 1
                else:
                    self._stats["delivered"] += 1
        finally:
            self._handler_tasks.difference_update(tasks)
        return True

    async def _dispatch_loop(self) -> None:
        """Background task: pull events from queue and fan out to handlers."""
        while self._running:
            try:
                event = await asyncio.wait_for(self._queue.get(), timeout=0.5)
            except asyncio.TimeoutError:
                continue

            # Persistence hook (fire-and-forget, errors logged)
            if self._persist_hook:
                try:
                    await self._persist_hook(event)
                except Exception as e:
                    logger.exception("Persistence hook failed for %s: %s", event.event_type.value, e)

            # Fan out to subscribers
            subs = self._subscriptions.get(event.event_type, [])
            if not subs:
                self._queue.task_done()
                continue

            targets = [s for s in subs if s.filter_fn is None or s.filter_fn(event)]
            if not targets:
                self._queue.task_done()
                continue

            for sub in targets:
                task = asyncio.create_task(self._safe_invoke(sub.handler, event), name=f"handler_{sub.subscription_id}")
                self._handler_tasks.add(task)
                task.add_done_callback(self._handler_tasks.discard)

            self._queue.task_done()

    async def _safe_invoke(self, handler: EventHandler, event: Event) -> None:
        try:
            result = handler(event)
            if asyncio.iscoroutine(result):
                await result
            self._stats["delivered"] += 1
        except Exception as e:
            self._stats["failed"] += 1
            logger.exception("Handler failed for %s: %s", event.event_type.value, e)

    def get_stats(self) -> Dict[str, int]:
        return dict(self._stats)

    def list_subscriptions(self) -> Dict[str, int]:
        return {et.value: len(subs) for et, subs in self._subscriptions.items()}


# Convenience: build a bus with common wiring for the trading pipeline
async def create_trading_bus(
    scanner: Any = None,
    entry_timer: Any = None,
    engine: Any = None,
    order_manager: Any = None,
    risk_manager: Any = None,
) -> EventBus:
    """
    Wire up the standard trading pipeline subscriptions.

    Component methods expected:
        scanner.on_regime_changed(event) -> async
        entry_timer.on_setup_detected(event) -> async
        entry_timer.on_regime_changed(event) -> async
        engine.on_signal_generated(event) -> async
        engine.on_risk_decision(event) -> async
        order_manager.on_order_event(event) -> async
        risk_manager.on_signal(event) -> async  (if separate from engine)
    """
    bus = EventBus()
    await bus.start()

    if scanner and hasattr(scanner, "on_regime_changed"):
        bus.subscribe(EventType.REGIME_CHANGED, scanner.on_regime_changed)

    if entry_timer:
        if hasattr(entry_timer, "on_setup_detected"):
            bus.subscribe(EventType.SETUP_DETECTED, entry_timer.on_setup_detected)
        if hasattr(entry_timer, "on_regime_changed"):
            bus.subscribe(EventType.REGIME_CHANGED, entry_timer.on_regime_changed)

    if engine:
        if hasattr(engine, "on_signal_generated"):
            bus.subscribe(EventType.SIGNAL_GENERATED, engine.on_signal_generated)
        if hasattr(engine, "on_risk_decision"):
            bus.subscribe(EventType.RISK_APPROVED, engine.on_risk_decision)
            bus.subscribe(EventType.RISK_REJECTED, engine.on_risk_decision)

    if order_manager and hasattr(order_manager, "on_order_event"):
        bus.subscribe(EventType.ORDER_PLACED, order_manager.on_order_event)
        bus.subscribe(EventType.ORDER_FILLED, order_manager.on_order_event)
        bus.subscribe(EventType.ORDER_CANCELLED, order_manager.on_order_event)
        bus.subscribe(EventType.ORDER_REJECTED, order_manager.on_order_event)

    if risk_manager and hasattr(risk_manager, "on_signal"):
        bus.subscribe(EventType.SIGNAL_GENERATED, risk_manager.on_signal)

    return bus


__all__ = ["EventBus", "Subscription", "create_trading_bus"]