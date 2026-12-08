"""
Broker Interface for Crypto Futures.
Abstract base class and implementations for exchange connectivity.
"""
import logging
import asyncio
from typing import Dict, List, Optional, Any
from dataclasses import dataclass, field
from enum import Enum
from datetime import datetime, timezone, timedelta
from decimal import Decimal
from abc import ABC, abstractmethod
import uuid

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
    GTC = "gtc"
    IOC = "ioc"
    FOK = "fok"
    GTD = "gtd"


@dataclass
class OrderRequest:
    """Order request."""
    symbol: str
    side: OrderSide
    order_type: OrderType
    quantity: Decimal
    price: Optional[Decimal] = None
    stop_price: Optional[Decimal] = None
    time_in_force: TimeInForce = TimeInForce.GTC
    reduce_only: bool = False
    post_only: bool = False
    client_order_id: Optional[str] = None


@dataclass
class OrderResponse:
    """Order response from exchange."""
    order_id: str
    client_order_id: Optional[str]
    symbol: str
    side: OrderSide
    order_type: OrderType
    quantity: Decimal
    price: Optional[Decimal]
    stop_price: Optional[Decimal]
    status: OrderStatus
    filled_quantity: Decimal = Decimal("0")
    avg_fill_price: Optional[Decimal] = None
    fees: Decimal = Decimal("0")
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    error_message: Optional[str] = None


@dataclass
class Position:
    """Position from broker."""
    symbol: str
    side: str  # "long" or "short"
    size: Decimal
    entry_price: Decimal
    mark_price: Decimal
    unrealized_pnl: Decimal
    leverage: Decimal
    liquidation_price: Optional[Decimal] = None
    margin: Decimal = Decimal("0")


@dataclass
class AccountInfo:
    """Account information."""
    total_equity: Decimal
    available_balance: Decimal
    used_margin: Decimal
    total_unrealized_pnl: Decimal
    positions: List[Position] = field(default_factory=list)
    balances: Dict[str, Decimal] = field(default_factory=dict)


@dataclass
class TickerInfo:
    """Ticker information."""
    symbol: str
    last: Decimal
    bid: Decimal
    ask: Decimal
    high_24h: Decimal
    low_24h: Decimal
    volume_24h: Decimal
    change_24h: Decimal
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


@dataclass
class OrderBook:
    """Order book snapshot."""
    symbol: str
    bids: List[List[Decimal]]  # [[price, size], ...]
    asks: List[List[Decimal]]
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    sequence: int = 0


@dataclass
class FundingRate:
    """Funding rate information."""
    symbol: str
    rate: Decimal
    next_funding_time: datetime
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


class BrokerBase(ABC):
    """Abstract base class for brokers."""

    def __init__(self, config: Optional[Dict] = None):
        self.config = config or {}
        self.connected = False

    @abstractmethod
    async def connect(self) -> bool:
        """Connect to exchange."""
        pass

    @abstractmethod
    async def disconnect(self):
        """Disconnect from exchange."""
        pass

    @abstractmethod
    async def get_account(self) -> AccountInfo:
        """Get account information."""
        pass

    @abstractmethod
    async def get_positions(self) -> List[Position]:
        """Get open positions."""
        pass

    @abstractmethod
    async def get_ticker(self, symbol: str) -> TickerInfo:
        """Get ticker for symbol."""
        pass

    @abstractmethod
    async def get_orderbook(self, symbol: str, limit: int = 100) -> OrderBook:
        """Get order book."""
        pass

    @abstractmethod
    async def place_order(self, request: OrderRequest) -> OrderResponse:
        """Place an order."""
        pass

    @abstractmethod
    async def cancel_order(self, order_id: str) -> bool:
        """Cancel an order."""
        pass

    @abstractmethod
    async def get_order(self, order_id: str) -> OrderResponse:
        """Get order status."""
        pass

    @abstractmethod
    async def get_open_orders(self, symbol: Optional[str] = None) -> List[OrderResponse]:
        """Get open orders."""
        pass

    @abstractmethod
    async def get_funding_rate(self, symbol: str) -> FundingRate:
        """Get funding rate."""
        pass

    @abstractmethod
    async def get_klines(self, symbol: str, interval: str, start: datetime, end: datetime, limit: int = None):
        """Get historical klines."""
        pass


class MockBroker(BrokerBase):
    """Mock broker for paper trading and backtesting."""

    def __init__(self, config: Optional[Dict] = None):
        super().__init__(config)

        # Account state
        self.initial_balance = Decimal(str(config.get("initial_balance", "100000")))
        self.base_currency = config.get("base_currency", "USDT")
        self.balance = self.initial_balance
        self.positions: Dict[str, Position] = {}
        self.orders: Dict[str, OrderResponse] = {}

        # Market data (simplified)
        self.market_prices: Dict[str, Decimal] = {}

        # Fees
        self.maker_fee_bps = Decimal(str(config.get("maker_fee_bps", "2")))
        self.taker_fee_bps = Decimal(str(config.get("taker_fee_bps", "5")))

        # Latency simulation
        self.latency_ms = config.get("latency_ms", 10)

        # Fill simulation
        self.fill_probability = config.get("fill_probability", 1.0)
        self.partial_fill_prob = config.get("partial_fill_prob", 0.0)

    async def connect(self) -> bool:
        """Connect to mock exchange."""
        self.connected = True
        logger.info("Mock broker connected")
        return True

    async def disconnect(self):
        """Disconnect from mock exchange."""
        self.connected = False
        logger.info("Mock broker disconnected")

    def set_market_price(self, symbol: str, price: Decimal):
        """Set market price for symbol (for testing)."""
        self.market_prices[symbol] = price

    def get_market_price(self, symbol: str) -> Decimal:
        """Get current market price."""
        return self.market_prices.get(symbol, Decimal("50000"))

    async def get_account(self) -> AccountInfo:
        """Get mock account info."""
        total_unrealized = sum(p.unrealized_pnl for p in self.positions.values())
        used_margin = sum(p.margin for p in self.positions.values())

        return AccountInfo(
            total_equity=self.balance + total_unrealized,
            available_balance=self.balance,
            used_margin=used_margin,
            total_unrealized_pnl=total_unrealized,
            positions=list(self.positions.values()),
            balances={self.base_currency: self.balance}
        )

    async def get_positions(self) -> List[Position]:
        """Get mock positions."""
        # Update mark prices
        for pos in self.positions.values():
            pos.mark_price = self.get_market_price(pos.symbol)
            if pos.side == "long":
                pos.unrealized_pnl = (pos.mark_price - pos.entry_price) * pos.size
            else:
                pos.unrealized_pnl = (pos.entry_price - pos.mark_price) * pos.size

        return list(self.positions.values())

    async def get_ticker(self, symbol: str) -> TickerInfo:
        """Get mock ticker."""
        price = self.get_market_price(symbol)
        spread = price * Decimal("0.0001")

        return TickerInfo(
            symbol=symbol,
            last=price,
            bid=price - spread/2,
            ask=price + spread/2,
            high_24h=price * Decimal("1.05"),
            low_24h=price * Decimal("0.95"),
            volume_24h=Decimal("1000000"),
            change_24h=Decimal("0.02")
        )

    async def get_orderbook(self, symbol: str, limit: int = 100) -> OrderBook:
        """Get mock order book."""
        price = self.get_market_price(symbol)
        spread = price * Decimal("0.0001")

        bids = []
        asks = []
        for i in range(min(limit, 20)):
            bid_price = price - spread/2 - Decimal(str(i)) * spread
            ask_price = price + spread/2 + Decimal(str(i)) * spread
            size = Decimal(str(10 * (20 - i)))
            bids.append([bid_price, size])
            asks.append([ask_price, size])

        return OrderBook(
            symbol=symbol,
            bids=bids,
            asks=asks,
            timestamp=datetime.now(timezone.utc)
        )

    async def place_order(self, request: OrderRequest) -> OrderResponse:
        """Place mock order."""
        await asyncio.sleep(self.latency_ms / 1000)

        order_id = f"mock_{uuid.uuid4().hex[:12]}"
        client_id = request.client_order_id or f"cli_{uuid.uuid4().hex[:12]}"

        market_price = self.get_market_price(request.symbol)

        # Determine fill price
        if request.order_type == OrderType.MARKET:
            if request.side == OrderSide.BUY:
                fill_price = market_price * (Decimal("1") + Decimal("0.0001"))
            else:
                fill_price = market_price * (Decimal("1") - Decimal("0.0001"))
        elif request.order_type == OrderType.LIMIT:
            fill_price = request.price or market_price
        else:
            fill_price = market_price

        # Simulate fill
        filled = Decimal("0")
        avg_fill = Decimal("0")
        fees = Decimal("0")
        status = OrderStatus.REJECTED

        if request.order_type == OrderType.MARKET:
            # Market orders fill immediately
            import random
            if random.random() < self.fill_probability:
                if random.random() < self.partial_fill_prob:
                    # Partial fill
                    filled = request.quantity * Decimal(str(random.uniform(0.1, 0.9)))
                else:
                    filled = request.quantity

                avg_fill = fill_price
                fees = filled * fill_price * self.taker_fee_bps / Decimal("10000")
                status = OrderStatus.FILLED if filled == request.quantity else OrderStatus.PARTIAL

                # Update position
                await self._update_position(request.symbol, request.side.value, filled, fill_price, fees)

                # Update balance
                notional = filled * fill_price
                if request.side == OrderSide.BUY:
                    self.balance -= notional + fees
                else:
                    self.balance += notional - fees
            else:
                status = OrderStatus.REJECTED

        elif request.order_type == OrderType.LIMIT:
            # Limit orders - check if price is reached
            if (request.side == OrderSide.BUY and market_price <= fill_price) or \
               (request.side == OrderSide.SELL and market_price >= fill_price):
                filled = request.quantity
                avg_fill = fill_price
                fees = filled * fill_price * self.maker_fee_bps / Decimal("10000")
                status = OrderStatus.FILLED

                await self._update_position(request.symbol, request.side.value, filled, fill_price, fees)

                notional = filled * fill_price
                if request.side == OrderSide.BUY:
                    self.balance -= notional + fees
                else:
                    self.balance += notional - fees
            else:
                status = OrderStatus.SUBMITTED

        order = OrderResponse(
            order_id=order_id,
            client_order_id=client_id,
            symbol=request.symbol,
            side=request.side,
            order_type=request.order_type,
            quantity=request.quantity,
            price=request.price,
            stop_price=request.stop_price,
            status=status,
            filled_quantity=filled,
            avg_fill_price=avg_fill if filled > 0 else None,
            fees=fees
        )

        self.orders[order_id] = order
        if client_id:
            self.orders[client_id] = order

        return order

    async def _update_position(self, symbol: str, side: str, size: Decimal, price: Decimal, fees: Decimal):
        """Update position after fill."""
        if symbol not in self.positions:
            self.positions[symbol] = Position(
                symbol=symbol,
                side=side,
                size=Decimal("0"),
                entry_price=Decimal("0"),
                mark_price=price,
                unrealized_pnl=Decimal("0"),
                leverage=Decimal("1")
            )

        pos = self.positions[symbol]

        if pos.side == side:
            # Increase position
            total_value = pos.entry_price * pos.size + price * size
            pos.size += size
            pos.entry_price = total_value / pos.size
        else:
            # Reduce or flip position
            if size >= pos.size:
                # Flip
                remaining = size - pos.size
                pos.side = side
                pos.size = remaining
                pos.entry_price = price
            else:
                # Reduce
                pos.size -= size

        pos.mark_price = price
        if pos.side == "long":
            pos.unrealized_pnl = (pos.mark_price - pos.entry_price) * pos.size
        else:
            pos.unrealized_pnl = (pos.entry_price - pos.mark_price) * pos.size

        # Remove flat positions
        if pos.size == 0:
            del self.positions[symbol]

    async def cancel_order(self, order_id: str) -> bool:
        """Cancel mock order."""
        order = self.orders.get(order_id)
        if not order:
            return False

        if order.status in (OrderStatus.SUBMITTED, OrderStatus.PARTIAL, OrderStatus.PENDING):
            order.status = OrderStatus.CANCELLED
            order.updated_at = datetime.now(timezone.utc)
            return True

        return False

    async def get_order(self, order_id: str) -> OrderResponse:
        """Get mock order."""
        return self.orders.get(order_id)

    async def get_open_orders(self, symbol: Optional[str] = None) -> List[OrderResponse]:
        """Get mock open orders."""
        orders = [
            o for o in self.orders.values()
            if o.status in (OrderStatus.SUBMITTED, OrderStatus.PARTIAL, OrderStatus.PENDING)
        ]

        if symbol:
            orders = [o for o in orders if o.symbol == symbol]

        return orders

    async def get_funding_rate(self, symbol: str) -> FundingRate:
        """Get mock funding rate."""
        import random
        return FundingRate(
            symbol=symbol,
            rate=Decimal(str(random.uniform(-0.001, 0.001))),
            next_funding_time=datetime.now(timezone.utc) + timedelta(hours=8)
        )

    async def get_klines(self, symbol: str, interval: str, start: datetime, end: datetime, limit: int = None):
        """Get mock klines - returns None, use data provider instead."""
        return None


def create_broker(broker_type: str, config: Dict) -> BrokerBase:
    """Factory function to create broker."""
    if broker_type == "mock":
        return MockBroker(config)
    else:
        raise ValueError(f"Unknown broker type: {broker_type}")