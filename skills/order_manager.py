"""
Order Manager for Crypto Futures.
Handles order lifecycle, execution, and tracking.
"""
import logging
import asyncio
import uuid
from typing import Dict, List, Optional, Any, Callable
from dataclasses import dataclass, field
from enum import Enum
from datetime import datetime, timezone, timedelta
from decimal import Decimal
from collections import defaultdict

logger = logging.getLogger(__name__)


class OrderSide(Enum):
    """Order side."""
    BUY = "buy"
    SELL = "sell"


class OrderType(Enum):
    """Order type."""
    MARKET = "market"
    LIMIT = "limit"
    STOP_MARKET = "stop_market"
    STOP_LIMIT = "stop_limit"
    TAKE_PROFIT_MARKET = "take_profit_market"
    TAKE_PROFIT_LIMIT = "take_profit_limit"
    TRAILING_STOP_MARKET = "trailing_stop_market"
    TRAILING_STOP_LIMIT = "trailing_stop_limit"


class OrderStatus(Enum):
    """Order status."""
    PENDING = "pending"
    SUBMITTED = "submitted"
    PARTIAL = "partial"
    FILLED = "filled"
    CANCELLED = "cancelled"
    REJECTED = "rejected"
    EXPIRED = "expired"


class TimeInForce(Enum):
    """Time in force."""
    GTC = "gtc"      # Good Till Cancelled
    IOC = "ioc"      # Immediate Or Cancel
    FOK = "fok"      # Fill Or Kill
    GTD = "gtd"      # Good Till Date


@dataclass
class Order:
    """Order data class."""
    symbol: str
    side: OrderSide
    type: OrderType
    quantity: Decimal
    price: Optional[Decimal] = None
    stop_price: Optional[Decimal] = None
    client_order_id: str = field(default_factory=lambda: f"ord_{uuid.uuid4().hex[:12]}")
    exchange_order_id: Optional[str] = None
    strategy: str = ""
    position_id: Optional[str] = None
    status: OrderStatus = OrderStatus.PENDING
    time_in_force: TimeInForce = TimeInForce.GTC
    reduce_only: bool = False
    post_only: bool = False

    # Leverage (for futures)
    leverage: int = 10  # Locked at 10x per user constraint

    # Execution tracking
    filled_quantity: Decimal = Decimal("0")
    avg_fill_price: Optional[Decimal] = None
    fees: Decimal = Decimal("0")

    # Timestamps
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    submitted_at: Optional[datetime] = None
    filled_at: Optional[datetime] = None
    cancelled_at: Optional[datetime] = None

    # Metadata
    metadata: Dict = field(default_factory=dict)
    error_message: Optional[str] = None

    def to_dict(self) -> Dict:
        return {
            "symbol": self.symbol,
            "side": self.side.value,
            "type": self.type.value,
            "quantity": str(self.quantity),
            "price": str(self.price) if self.price else None,
            "stop_price": str(self.stop_price) if self.stop_price else None,
            "client_order_id": self.client_order_id,
            "exchange_order_id": self.exchange_order_id,
            "strategy": self.strategy,
            "position_id": self.position_id,
            "status": self.status.value,
            "time_in_force": self.time_in_force.value,
            "reduce_only": self.reduce_only,
            "post_only": self.post_only,
            "leverage": self.leverage,
            "filled_quantity": str(self.filled_quantity),
            "avg_fill_price": str(self.avg_fill_price) if self.avg_fill_price else None,
            "fees": str(self.fees),
            "created_at": self.created_at.isoformat(),
            "submitted_at": self.submitted_at.isoformat() if self.submitted_at else None,
            "filled_at": self.filled_at.isoformat() if self.filled_at else None,
            "cancelled_at": self.cancelled_at.isoformat() if self.cancelled_at else None,
            "metadata": self.metadata,
            "error_message": self.error_message
        }

    @classmethod
    def from_dict(cls, data: Dict) -> "Order":
        order = cls(
            symbol=data["symbol"],
            side=OrderSide(data["side"]),
            type=OrderType(data["type"]),
            quantity=Decimal(data["quantity"]),
            price=Decimal(data["price"]) if data.get("price") else None,
            stop_price=Decimal(data["stop_price"]) if data.get("stop_price") else None,
            client_order_id=data["client_order_id"],
            exchange_order_id=data.get("exchange_order_id"),
            strategy=data.get("strategy", ""),
            position_id=data.get("position_id"),
            status=OrderStatus(data["status"]),
            time_in_force=TimeInForce(data.get("time_in_force", "gtc")),
            reduce_only=data.get("reduce_only", False),
            post_only=data.get("post_only", False),
            leverage=data.get("leverage", 10)
        )
        order.filled_quantity = Decimal(data.get("filled_quantity", "0"))
        order.avg_fill_price = Decimal(data["avg_fill_price"]) if data.get("avg_fill_price") else None
        order.fees = Decimal(data.get("fees", "0"))
        order.created_at = datetime.fromisoformat(data["created_at"])
        order.submitted_at = datetime.fromisoformat(data["submitted_at"]) if data.get("submitted_at") else None
        order.filled_at = datetime.fromisoformat(data["filled_at"]) if data.get("filled_at") else None
        order.cancelled_at = datetime.fromisoformat(data["cancelled_at"]) if data.get("cancelled_at") else None
        order.metadata = data.get("metadata", {})
        order.error_message = data.get("error_message")
        return order

    @property
    def remaining_quantity(self) -> Decimal:
        return self.quantity - self.filled_quantity

    @property
    def is_active(self) -> bool:
        return self.status in (OrderStatus.PENDING, OrderStatus.SUBMITTED, OrderStatus.PARTIAL)

    @property
    def is_complete(self) -> bool:
        return self.status in (OrderStatus.FILLED, OrderStatus.CANCELLED, OrderStatus.REJECTED, OrderStatus.EXPIRED)

    @property
    def fill_ratio(self) -> float:
        if self.quantity == 0:
            return 0.0
        return float(self.filled_quantity / self.quantity)


class OrderManager:
    """
    Manages order lifecycle.
    Tracks orders, handles submissions, fills, cancellations.
    """

    def __init__(self, config: Optional[Dict] = None, broker=None):
        self.config = config or {}
        self.broker = broker

        # Order storage
        self.orders: Dict[str, Order] = {}  # client_order_id -> Order
        self.exchange_order_map: Dict[str, str] = {}  # exchange_order_id -> client_order_id
        self.symbol_orders: Dict[str, List[str]] = defaultdict(list)
        self.strategy_orders: Dict[str, List[str]] = defaultdict(list)

        # Order history
        self.completed_orders: List[Order] = []
        self.max_history = self.config.get("max_history", 10000)

        # Callbacks
        self.on_order_submit: Optional[Callable] = None
        self.on_order_fill: Optional[Callable] = None
        self.on_order_partial_fill: Optional[Callable] = None
        self.on_order_cancel: Optional[Callable] = None
        self.on_order_reject: Optional[Callable] = None

        # Rate limiting
        self._submit_semaphore = asyncio.Semaphore(self.config.get("max_concurrent_submits", 10))
        self._rate_limit_window = self.config.get("rate_limit_window_sec", 1)
        self._submit_times: List[datetime] = []

        # Background tasks
        self._monitor_task: Optional[asyncio.Task] = None
        self._running = False

    async def start(self):
        """Start order manager."""
        self._running = True
        self._monitor_task = asyncio.create_task(self._monitor_orders())
        logger.info("Order manager started")

    async def stop(self):
        """Stop order manager."""
        self._running = False
        if self._monitor_task:
            self._monitor_task.cancel()
            try:
                await self._monitor_task
            except asyncio.CancelledError:
                pass
        logger.info("Order manager stopped")

    def create_order(
        self,
        symbol: str,
        side: OrderSide,
        order_type: OrderType,
        quantity: Decimal,
        price: Optional[Decimal] = None,
        stop_price: Optional[Decimal] = None,
        strategy: str = "",
        position_id: Optional[str] = None,
        time_in_force: TimeInForce = TimeInForce.GTC,
        reduce_only: bool = False,
        post_only: bool = False,
        client_order_id: Optional[str] = None,
        metadata: Optional[Dict] = None,
        leverage: int = 10  # Locked at 10x
    ) -> Order:
        """Create a new order (not submitted yet)."""
        order = Order(
            symbol=symbol,
            side=side,
            type=order_type,
            quantity=quantity,
            price=price,
            stop_price=stop_price,
            strategy=strategy,
            position_id=position_id,
            time_in_force=time_in_force,
            reduce_only=reduce_only,
            post_only=post_only,
            client_order_id=client_order_id or f"ord_{uuid.uuid4().hex[:12]}",
            metadata=metadata or {},
            leverage=leverage
        )

        self.orders[order.client_order_id] = order
        self.symbol_orders[symbol].append(order.client_order_id)
        if strategy:
            self.strategy_orders[strategy].append(order.client_order_id)

        return order

    async def submit_order(self, order: Order) -> Order:
        """Submit order to exchange."""
        if not self.broker:
            order.status = OrderStatus.REJECTED
            order.error_message = "No broker configured"
            logger.error(f"Order rejected: {order.error_message}")
            if self.on_order_reject:
                self.on_order_reject(order)
            return order

        # Rate limiting
        await self._check_rate_limit()

        async with self._submit_semaphore:
            order.status = OrderStatus.SUBMITTED
            order.submitted_at = datetime.now(timezone.utc)

            try:
                # Build OrderRequest for BinanceBroker (takes a single dataclass, not **kwargs)
                from skills.broker import (
                    OrderRequest as BrokerOrderRequest,
                    OrderSide as BrokerOrderSide,
                    OrderType as BrokerOrderType,
                    TimeInForce as BrokerTimeInForce,
                )

                # Convert order_manager enums to broker enums by string value.
                # order_manager enums and broker enums are separate classes with the same
                # string values, so BinanceBroker's == comparisons against broker enums would
                # otherwise always fail (all orders became SELL/MARKET/GTC).
                side_enum = BrokerOrderSide(order.side.value) if isinstance(order.side, Enum) else order.side
                type_enum = BrokerOrderType(order.type.value) if isinstance(order.type, Enum) else order.type
                tif_enum = BrokerTimeInForce(order.time_in_force.value) if isinstance(order.time_in_force, Enum) else order.time_in_force

                # Build OrderRequest — broker enums so BinanceBroker TYPE_MAP/TIF_MAP keying works.
                # price/stop_price passed as Decimal directly; broker does Decimal(request.price).
                request = BrokerOrderRequest(
                    symbol=order.symbol,
                    side=side_enum,
                    order_type=type_enum,
                    quantity=order.quantity,
                    price=order.price,
                    stop_price=order.stop_price,
                    time_in_force=tif_enum,
                    reduce_only=order.reduce_only,
                    post_only=order.post_only,
                    client_order_id=order.client_order_id,
                )

                # Submit to broker (single dataclass argument)
                result = await self.broker.place_order(request)

                # Link exchange id -> client id so update_order_from_fill /
                # update_order_status / get_order_by_exchange_id can find the order.
                if hasattr(result, 'order_id'):
                    order.exchange_order_id = result.order_id
                    self.exchange_order_map[result.order_id] = order.client_order_id
                    # Broker dataclass returns broker.OrderStatus; convert to local OrderStatus by value
                    broker_status = getattr(result, 'status', None)
                    if broker_status is not None:
                        try:
                            order.status = OrderStatus(str(broker_status.value).lower())
                        except Exception:
                            order.status = order.status
                    order.filled_quantity = Decimal(str(getattr(result, 'filled_quantity', Decimal("0"))))
                    order.avg_fill_price = Decimal(str(getattr(result, 'avg_fill_price', None))) if getattr(result, 'avg_fill_price', None) else None
                    order.fees = Decimal(str(getattr(result, 'fees', Decimal("0"))))
                elif isinstance(result, dict):
                    order.exchange_order_id = result.get("order_id")
                    if order.exchange_order_id:
                        self.exchange_order_map[order.exchange_order_id] = order.client_order_id
                    order.status = getattr(OrderStatus, result.get("status", "submitted").upper(), OrderStatus.SUBMITTED)
                    order.filled_quantity = Decimal(str(result.get("filled_quantity", "0")))
                    order.avg_fill_price = Decimal(str(result.get("avg_fill_price", "0"))) if result.get("avg_fill_price") else None
                    order.fees = Decimal(str(result.get("fees", "0")))

                # Propagate terminal status to completed_orders and fire callbacks
                if order.status in (OrderStatus.FILLED, OrderStatus.CANCELLED, OrderStatus.REJECTED, OrderStatus.EXPIRED):
                    self._move_to_completed(order)
                    if order.status == OrderStatus.FILLED and self.on_order_fill:
                        self.on_order_fill(order)
                    elif order.status in (OrderStatus.CANCELLED, OrderStatus.REJECTED, OrderStatus.EXPIRED) and self.on_order_reject:
                        self.on_order_reject(order)
                else:
                    # Submitted/Pending — keep in active orders
                    if self.on_order_submit:
                        self.on_order_submit(order)

                logger.info(f"Order submitted: {order.client_order_id} -> exchange_id={order.exchange_order_id}, status={order.status}")

            except Exception as e:
                order.status = OrderStatus.REJECTED
                order.error_message = str(e)
                logger.error(f"Order submission failed: {order.client_order_id} - {e}")
                if self.on_order_reject:
                    self.on_order_reject(order)

        return order

    async def cancel_order(self, client_order_id: str) -> bool:
        """Cancel an order."""
        order = self.orders.get(client_order_id)
        if not order:
            logger.warning(f"Order not found: {client_order_id}")
            return False

        if not order.is_active:
            logger.warning(f"Order not active: {client_order_id} ({order.status})")
            return False

        if not self.broker:
            logger.error("No broker configured")
            return False

        try:
            if order.exchange_order_id:
                await self.broker.cancel_order(order.exchange_order_id)

            order.status = OrderStatus.CANCELLED
            order.cancelled_at = datetime.now(timezone.utc)

            self._move_to_completed(order)

            logger.info(f"Order cancelled: {client_order_id}")

            if self.on_order_cancel:
                self.on_order_cancel(order)

            return True

        except Exception as e:
            logger.error(f"Order cancellation failed: {client_order_id} - {e}")
            return False

    async def cancel_all_orders(self, symbol: Optional[str] = None) -> int:
        """Cancel all active orders for a symbol or all symbols."""
        cancelled = 0

        if symbol:
            order_ids = self.symbol_orders.get(symbol, [])
        else:
            order_ids = [oid for oid, o in self.orders.items() if o.is_active]

        for oid in order_ids:
            if await self.cancel_order(oid):
                cancelled += 1

        return cancelled

    def update_order_from_fill(self, fill_data: Dict) -> Optional[Order]:
        """Update order from fill notification."""
        exchange_order_id = fill_data.get("order_id") or fill_data.get("exchange_order_id")
        client_order_id = self.exchange_order_map.get(exchange_order_id)

        if not client_order_id:
            logger.warning(f"Fill for unknown order: {exchange_order_id}")
            return None

        order = self.orders.get(client_order_id)
        if not order:
            logger.warning(f"Order not found: {client_order_id}")
            return None

        fill_qty = Decimal(str(fill_data.get("quantity", "0")))
        fill_price = Decimal(str(fill_data.get("price", "0")))
        fill_fees = Decimal(str(fill_data.get("fees", "0")))

        # Update filled quantity and average price
        if order.filled_quantity == 0:
            order.avg_fill_price = fill_price
        else:
            total_value = order.avg_fill_price * order.filled_quantity + fill_price * fill_qty
            order.avg_fill_price = total_value / (order.filled_quantity + fill_qty)

        order.filled_quantity += fill_qty
        order.fees += fill_fees

        # Update status
        if order.filled_quantity >= order.quantity:
            order.status = OrderStatus.FILLED
            order.filled_at = datetime.now(timezone.utc)
            self._move_to_completed(order)

            if self.on_order_fill:
                self.on_order_fill(order)
        else:
            order.status = OrderStatus.PARTIAL
            if self.on_order_partial_fill:
                self.on_order_partial_fill(order)

        logger.info(f"Order fill: {client_order_id} {fill_qty} @ {fill_price} (filled: {order.filled_quantity}/{order.quantity})")

        return order

    def update_order_status(self, exchange_order_id: str, status: OrderStatus, error: Optional[str] = None):
        """Update order status from exchange."""
        client_order_id = self.exchange_order_map.get(exchange_order_id)
        if not client_order_id:
            return

        order = self.orders.get(client_order_id)
        if not order:
            return

        old_status = order.status
        order.status = status

        if status == OrderStatus.FILLED:
            order.filled_at = datetime.now(timezone.utc)
            self._move_to_completed(order)
            if self.on_order_fill and old_status != OrderStatus.FILLED:
                self.on_order_fill(order)
        elif status == OrderStatus.CANCELLED:
            order.cancelled_at = datetime.now(timezone.utc)
            self._move_to_completed(order)
            if self.on_order_cancel and old_status != OrderStatus.CANCELLED:
                self.on_order_cancel(order)
        elif status == OrderStatus.REJECTED:
            order.error_message = error
            self._move_to_completed(order)
            if self.on_order_reject:
                self.on_order_reject(order)
        elif status == OrderStatus.EXPIRED:
            self._move_to_completed(order)

    def _move_to_completed(self, order: Order):
        """Move order to completed history."""
        if order.client_order_id in self.orders:
            del self.orders[order.client_order_id]

        if order.exchange_order_id:
            self.exchange_order_map.pop(order.exchange_order_id, None)

        # Clean up indices
        if order.client_order_id in self.symbol_orders.get(order.symbol, []):
            self.symbol_orders[order.symbol].remove(order.client_order_id)
        if order.strategy and order.client_order_id in self.strategy_orders.get(order.strategy, []):
            self.strategy_orders[order.strategy].remove(order.client_order_id)

        self.completed_orders.append(order)
        if len(self.completed_orders) > self.max_history:
            self.completed_orders.pop(0)

    async def _check_rate_limit(self):
        """Check and enforce rate limits."""
        now = datetime.now(timezone.utc)
        cutoff = now - timedelta(seconds=self._rate_limit_window)
        self._submit_times = [t for t in self._submit_times if t > cutoff]

        max_per_window = self.config.get("max_orders_per_window", 20)
        if len(self._submit_times) >= max_per_window:
            wait_time = (self._submit_times[0] + timedelta(seconds=self._rate_limit_window) - now).total_seconds()
            if wait_time > 0:
                await asyncio.sleep(wait_time)

        self._submit_times.append(now)

    async def _monitor_orders(self):
        """Monitor active orders for timeouts."""
        while self._running:
            try:
                await asyncio.sleep(5)  # Check every 5 seconds

                # Check for stale pending orders
                timeout = self.config.get("order_timeout_sec", 30)
                now = datetime.now(timezone.utc)

                for order in list(self.orders.values()):
                    if order.status == OrderStatus.PENDING and order.submitted_at:
                        if (now - order.submitted_at).total_seconds() > timeout:
                            logger.warning(f"Order timeout: {order.client_order_id}")
                            await self.cancel_order(order.client_order_id)

            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Order monitor error: {e}")

    def get_order(self, client_order_id: str) -> Optional[Order]:
        """Get order by client order ID."""
        return self.orders.get(client_order_id)

    def get_order_by_exchange_id(self, exchange_order_id: str) -> Optional[Order]:
        """Get order by exchange order ID."""
        client_id = self.exchange_order_map.get(exchange_order_id)
        if client_id:
            return self.orders.get(client_id)
        return None

    def get_active_orders(self, symbol: Optional[str] = None) -> List[Order]:
        """Get all active orders."""
        if symbol:
            order_ids = self.symbol_orders.get(symbol, [])
            return [self.orders[oid] for oid in order_ids if oid in self.orders and self.orders[oid].is_active]
        return [o for o in self.orders.values() if o.is_active]

    def get_orders_by_strategy(self, strategy: str) -> List[Order]:
        """Get orders for a strategy."""
        order_ids = self.strategy_orders.get(strategy, [])
        return [self.orders[oid] for oid in order_ids if oid in self.orders]

    def get_order_stats(self) -> Dict:
        """Get order statistics."""
        active = [o for o in self.orders.values() if o.is_active]
        completed = self.completed_orders

        total_submitted = len(active) + len(completed)
        filled = len([o for o in completed if o.status == OrderStatus.FILLED])
        cancelled = len([o for o in completed if o.status == OrderStatus.CANCELLED])
        rejected = len([o for o in completed if o.status == OrderStatus.REJECTED])

        fill_rate = filled / total_submitted if total_submitted > 0 else 0

        return {
            "active_orders": len(active),
            "completed_orders": len(completed),
            "total_submitted": total_submitted,
            "filled": filled,
            "cancelled": cancelled,
            "rejected": rejected,
            "fill_rate": fill_rate,
            "by_symbol": {s: len(ids) for s, ids in self.symbol_orders.items()},
            "by_strategy": {s: len(ids) for s, ids in self.strategy_orders.items()}
        }

    def to_dict(self) -> Dict:
        """Serialize order manager state."""
        return {
            "orders": {oid: o.to_dict() for oid, o in self.orders.items()},
            "completed_orders": [o.to_dict() for o in self.completed_orders]
        }

    @classmethod
    def from_dict(cls, data: Dict, config: Optional[Dict] = None, broker=None) -> "OrderManager":
        """Deserialize order manager state."""
        om = cls(config, broker)
        for oid, odata in data.get("orders", {}).items():
            om.orders[oid] = Order.from_dict(odata)
            if odata.get("exchange_order_id"):
                om.exchange_order_map[odata["exchange_order_id"]] = oid
            om.symbol_orders[odata["symbol"]].append(oid)
            if odata.get("strategy"):
                om.strategy_orders[odata["strategy"]].append(oid)

        for odata in data.get("completed_orders", []):
            om.completed_orders.append(Order.from_dict(odata))

        return om


# Convenience functions for common order types

def create_market_order(
    symbol: str,
    side: OrderSide,
    quantity: Decimal,
    strategy: str = "",
    position_id: Optional[str] = None,
    reduce_only: bool = False,
    **kwargs
) -> Order:
    """Create market order."""
    return Order(
        symbol=symbol,
        side=side,
        type=OrderType.MARKET,
        quantity=quantity,
        strategy=strategy,
        position_id=position_id,
        reduce_only=reduce_only,
        **kwargs
    )


def create_limit_order(
    symbol: str,
    side: OrderSide,
    quantity: Decimal,
    price: Decimal,
    strategy: str = "",
    position_id: Optional[str] = None,
    reduce_only: bool = False,
    post_only: bool = False,
    **kwargs
) -> Order:
    """Create limit order."""
    return Order(
        symbol=symbol,
        side=side,
        type=OrderType.LIMIT,
        quantity=quantity,
        price=price,
        strategy=strategy,
        position_id=position_id,
        reduce_only=reduce_only,
        post_only=post_only,
        **kwargs
    )


def create_stop_order(
    symbol: str,
    side: OrderSide,
    quantity: Decimal,
    stop_price: Decimal,
    strategy: str = "",
    position_id: Optional[str] = None,
    reduce_only: bool = False,
    **kwargs
) -> Order:
    """Create stop market order."""
    return Order(
        symbol=symbol,
        side=side,
        type=OrderType.STOP_MARKET,
        quantity=quantity,
        stop_price=stop_price,
        strategy=strategy,
        position_id=position_id,
        reduce_only=reduce_only,
        **kwargs
    )


def create_stop_limit_order(
    symbol: str,
    side: OrderSide,
    quantity: Decimal,
    stop_price: Decimal,
    limit_price: Decimal,
    strategy: str = "",
    position_id: Optional[str] = None,
    reduce_only: bool = False,
    **kwargs
) -> Order:
    """Create stop limit order."""
    return Order(
        symbol=symbol,
        side=side,
        type=OrderType.STOP_LIMIT,
        quantity=quantity,
        price=limit_price,
        stop_price=stop_price,
        strategy=strategy,
        position_id=position_id,
        reduce_only=reduce_only,
        **kwargs
    )


def create_take_profit_order(
    symbol: str,
    side: OrderSide,
    quantity: Decimal,
    trigger_price: Decimal,
    strategy: str = "",
    position_id: Optional[str] = None,
    reduce_only: bool = True,
    **kwargs
) -> Order:
    """Create take profit order."""
    return Order(
        symbol=symbol,
        side=side,
        type=OrderType.TAKE_PROFIT_MARKET,
        quantity=quantity,
        stop_price=trigger_price,
        strategy=strategy,
        position_id=position_id,
        reduce_only=reduce_only,
        **kwargs
    )


def create_trailing_stop_order(
    symbol: str,
    side: OrderSide,
    quantity: Decimal,
    callback_rate: Decimal,
    strategy: str = "",
    position_id: Optional[str] = None,
    reduce_only: bool = True,
    **kwargs
) -> Order:
    """Create trailing stop order."""
    return Order(
        symbol=symbol,
        side=side,
        type=OrderType.TRAILING_STOP_MARKET,
        quantity=quantity,
        price=callback_rate,  # Use price field for callback rate
        strategy=strategy,
        position_id=position_id,
        reduce_only=reduce_only,
        **kwargs
    )