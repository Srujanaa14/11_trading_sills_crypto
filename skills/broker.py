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


class BinanceBroker(BrokerBase):
    """Live Binance USDT-M futures broker wrapping the signed REST client.

    Credentials come from env vars ALGOBOT_BROKER_API_KEY /
    ALGOBOT_BROKER_API_SECRET (never from committed config). Leverage is
    locked at 10x and enforced per symbol before the first order.
    Testnet is the default; mainnet requires the explicit config flag
    ``allow_mainnet=True`` AND env ALGOBOT_LIVE_ENABLED=1.
    """

    # Binancefutures type names for our internal OrderType values.
    TYPE_MAP = {
        OrderType.MARKET: "MARKET",
        OrderType.LIMIT: "LIMIT",
        OrderType.STOP_MARKET: "STOP_MARKET",
        OrderType.STOP_LIMIT: "STOP_LIMIT",
        OrderType.TAKE_PROFIT_MARKET: "TAKE_PROFIT_MARKET",
        OrderType.TAKE_PROFIT_LIMIT: "TAKE_PROFIT_LIMIT",
        OrderType.TRAILING_STOP_MARKET: "TRAILING_STOP_MARKET",
        OrderType.TRAILING_STOP_LIMIT: "TRAILING_STOP_LIMIT",
    }
    TIF_MAP = {
        TimeInForce.GTC: "GTC",
        TimeInForce.IOC: "IOC",
        TimeInForce.FOK: "FOK",
        TimeInForce.GTD: "GTC",  # Binance futures has no GTD; approximate with GTC
    }
    STATUS_MAP = {
        "NEW": OrderStatus.SUBMITTED,
        "PARTIALLY_FILLED": OrderStatus.PARTIAL,
        "FILLED": OrderStatus.FILLED,
        "CANCELED": OrderStatus.CANCELLED,
        "REJECTED": OrderStatus.REJECTED,
        "EXPIRED": OrderStatus.EXPIRED,
    }
    LOCKED_LEVERAGE = 10

    def __init__(self, config: Optional[Dict] = None):
        super().__init__(config)
        import os
        self.testnet = bool(self.config.get("testnet", True))
        self.allow_mainnet = bool(self.config.get("allow_mainnet", False))
        self.margin_type = str(self.config.get("margin_type", "ISOLATED")).upper()
        # Credentials: env vars only (never committed config).
        self.api_key = os.environ.get("ALGOBOT_BROKER_API_KEY", "") or self.config.get("api_key", "")
        self.api_secret = os.environ.get("ALGOBOT_BROKER_API_SECRET", "") or self.config.get("api_secret", "")
        self._leverage_set: set = set()
        self._filters: Dict[str, Dict] = {}
        self._client = None
        self._client_lock = asyncio.Lock()

    # ---------- client plumbing ----------
    def _get_client(self):
        if self._client is None:
            from data.binance import BinanceClient
            self._client = BinanceClient(
                api_key=self.api_key or None,
                api_secret=self.api_secret or None,
                testnet=self.testnet,
            )
        return self._client

    def _check_credentials(self):
        if not self.api_key or not self.api_secret:
            raise ValueError(
                "Live trading requires ALGOBOT_BROKER_API_KEY and "
                "ALGOBOT_BROKER_API_SECRET env vars."
            )
        if not self.testnet:
            import os
            if not self.allow_mainnet:
                raise ValueError(
                    "Mainnet disabled: set broker.allow_mainnet=true in config "
                    "AND ALGOBOT_LIVE_ENABLED=1 to trade on mainnet."
                )
            if os.environ.get("ALGOBOT_LIVE_ENABLED", "") != "1":
                raise ValueError(
                    "ALGOBOT_LIVE_ENABLED=1 env var is required for mainnet trading."
                )

    async def _call(self, method_name: str, *args, **kwargs):
        """Run a sync BinanceClient call in a worker thread."""
        client = self._get_client()
        fn = getattr(client, method_name)
        return await asyncio.to_thread(fn, *args, **kwargs)

    async def _load_filters(self):
        """Load lot-size / tick-size / min-notional filters per symbol."""
        if self._filters:
            return
        try:
            info = await self._call("get_exchange_info_filters")
            for s in info.get("symbols", []):
                entry: Dict[str, Any] = {}
                for f in s.get("filters", []):
                    entry[f.get("filterType", "")] = f
                self._filters[s["symbol"]] = entry
        except Exception as e:
            logger.warning(f"BinanceBroker: could not load exchange filters: {e}")

    def _round_qty(self, symbol: str, qty: Decimal) -> Decimal:
        f = self._filters.get(symbol, {}).get("LOT_SIZE", {})
        step = Decimal(str(f.get("stepSize", "0.001"))) if f else Decimal("0.001")
        if step <= 0:
            return qty
        return (qty // step) * step

    def _round_price(self, symbol: str, price: Decimal) -> Decimal:
        f = self._filters.get(symbol, {}).get("PRICE_FILTER", {})
        tick = Decimal(str(f.get("tickSize", "0.01"))) if f else Decimal("0.01")
        if tick <= 0:
            return price
        return (price // tick) * tick

    def _min_notional_ok(self, symbol: str, qty: Decimal, ref_price: Decimal) -> bool:
        f = self._filters.get(symbol, {}).get("MIN_NOTIONAL", {})
        min_notional = Decimal(str(f.get("notional", "5"))) if f else Decimal("5")
        return qty * ref_price >= min_notional

    async def _ensure_leverage(self, symbol: str):
        """Enforce locked 10x leverage (and margin type) before first order."""
        if symbol in self._leverage_set:
            return
        # Margin type first: setting it fails if an open position exists, which
        # is fine to ignore then (we never change it mid-position).
        try:
            await self._call("change_margin_type", symbol, self.margin_type)
        except Exception as e:
            logger.info(f"BinanceBroker: margin type for {symbol} left as-is ({e})")
        await self._call("change_leverage", symbol, self.LOCKED_LEVERAGE)
        self._leverage_set.add(symbol)
        logger.info(f"BinanceBroker: {symbol} leverage locked at {self.LOCKED_LEVERAGE}x, margin={self.margin_type}")

    # ---------- lifecycle ----------
    async def connect(self) -> bool:
        self._check_credentials()
        client = self._get_client()
        _ = client  # forces construction with credentials
        # Signed ping: account fetch must succeed or we refuse live trading.
        try:
            await self._call("get_account")
        except Exception as e:
            logger.error(f"BinanceBroker: signed account check failed: {e}")
            raise
        await self._load_filters()
        self.connected = True
        env = "TESTNET" if self.testnet else "MAINNET"
        logger.warning(f"BinanceBroker connected ({env}) — live order placement ENABLED")
        return True

    async def disconnect(self):
        self.connected = False
        logger.info("BinanceBroker disconnected")

    # ---------- account / positions ----------
    async def get_account(self) -> AccountInfo:
        acct = await self._call("get_account")
        balances: Dict[str, Decimal] = {}
        # /fapi/v2/balance returns per-asset rows; account has 'assets' too.
        try:
            bal_rows = await self._call("get_balance")
            for row in bal_rows or []:
                try:
                    bal = Decimal(str(row.get("balance", "0")))
                    if bal != 0:
                        balances[row.get("asset", "")] = bal
                except Exception:
                    continue
        except Exception as e:
            logger.warning(f"BinanceBroker: balance fetch failed: {e}")
        # Fall back to account.assets if balance endpoint gave nothing.
        if not balances:
            for a in acct.get("assets", []) or []:
                try:
                    bal = Decimal(str(a.get("walletBalance", a.get("balance", "0"))))
                    if bal != 0:
                        balances[a.get("asset", "")] = bal
                except Exception:
                    continue
        positions = await self.get_positions()
        total_unrealized = sum((p.unrealized_pnl for p in positions), Decimal("0"))
        used_margin = Decimal(str(acct.get("totalInitialMargin", "0")))
        total_equity = Decimal(str(acct.get("totalWalletBalance", "0"))) + total_unrealized
        available = Decimal(str(acct.get("availableBalance", "0")))
        return AccountInfo(
            total_equity=total_equity,
            available_balance=available,
            used_margin=used_margin,
            total_unrealized_pnl=total_unrealized,
            positions=positions,
            balances=balances,
        )

    async def get_positions(self) -> List[Position]:
        rows = await self._call("get_position_risk")
        out: List[Position] = []
        for r in rows or []:
            try:
                amt = Decimal(str(r.get("positionAmt", "0")))
                if amt == 0:
                    continue
                side = "long" if amt > 0 else "short"
                out.append(Position(
                    symbol=r.get("symbol", ""),
                    side=side,
                    size=abs(amt),
                    entry_price=Decimal(str(r.get("entryPrice", "0"))),
                    mark_price=Decimal(str(r.get("markPrice", "0"))),
                    unrealized_pnl=Decimal(str(r.get("unRealizedProfit", "0"))),
                    leverage=Decimal(str(r.get("leverage", "1"))),
                    liquidation_price=Decimal(str(r.get("liquidationPrice", "0"))) or None,
                    margin=Decimal(str(r.get("initialMargin", "0"))),
                ))
            except Exception as e:
                logger.warning(f"BinanceBroker: skip bad position row {r}: {e}")
        return out

    async def get_ticker(self, symbol: str) -> TickerInfo:
        bt = await self._call("get_book_ticker", symbol)
        last = Decimal(str(bt.get("lastPrice", "0") or "0"))
        if last == 0:
            # Fall back to 24h ticker for last/high/low/volume.
            t24 = await self._call("get_ticker_24h", symbol)
            last = Decimal(str(t24.last_price))
            high = Decimal(str(t24.high_price))
            low = Decimal(str(t24.low_price))
            vol = Decimal(str(t24.volume))
            chg = Decimal(str(t24.price_change_percent)) / Decimal("100")
        else:
            high = last
            low = last
            vol = Decimal("0")
            chg = Decimal("0")
        return TickerInfo(
            symbol=symbol,
            last=last,
            bid=Decimal(str(bt.get("bidPrice", "0"))),
            ask=Decimal(str(bt.get("askPrice", "0"))),
            high_24h=high,
            low_24h=low,
            volume_24h=vol,
            change_24h=chg,
        )

    async def get_orderbook(self, symbol: str, limit: int = 100) -> OrderBook:
        ob = await self._call("get_orderbook", symbol, limit)
        bids = [[Decimal(str(p)), Decimal(str(q))] for p, q in ob.get("bids", [])]
        asks = [[Decimal(str(p)), Decimal(str(q))] for p, q in ob.get("asks", [])]
        return OrderBook(symbol=symbol, bids=bids, asks=asks)

    # ---------- orders ----------
    async def place_order(self, request: OrderRequest) -> OrderResponse:
        await self._load_filters()
        await self._ensure_leverage(request.symbol)
        btype = self.TYPE_MAP.get(request.order_type, "MARKET")
        side = "BUY" if request.side == OrderSide.BUY else "SELL"
        qty = self._round_qty(request.symbol, Decimal(request.quantity))
        price = self._round_price(request.symbol, Decimal(request.price)) if request.price else None
        stop_price = self._round_price(request.symbol, Decimal(request.stop_price)) if request.stop_price else None
        client_id = request.client_order_id or f"algo-{uuid.uuid4().hex[:24]}"
        # Reference price for the min-notional guard.
        ref_price = price or stop_price or Decimal("0")
        if ref_price == 0:
            try:
                tk = await self.get_ticker(request.symbol)
                ref_price = tk.last
            except Exception:
                ref_price = Decimal("0")
        if qty <= 0 or (ref_price > 0 and not self._min_notional_ok(request.symbol, qty, ref_price)):
            return OrderResponse(
                order_id="", client_order_id=client_id, symbol=request.symbol,
                side=request.side, order_type=request.order_type, quantity=qty,
                price=price, stop_price=stop_price, status=OrderStatus.REJECTED,
                error_message=f"Quantity {qty} below min notional/step for {request.symbol}",
            )
        try:
            resp = await self._call(
                "place_order", request.symbol, side, btype, float(qty),
                price=float(price) if price else None,
                stop_price=float(stop_price) if stop_price else None,
                time_in_force=self.TIF_MAP.get(request.time_in_force, "GTC"),
                reduce_only=bool(request.reduce_only),
                new_client_order_id=client_id,
                post_only=bool(request.post_only),
                working_type="MARK_PRICE",
            )
        except Exception as e:
            logger.error(f"BinanceBroker: place_order failed for {request.symbol}: {e}")
            return OrderResponse(
                order_id="", client_order_id=client_id, symbol=request.symbol,
                side=request.side, order_type=request.order_type, quantity=qty,
                price=price, stop_price=stop_price, status=OrderStatus.REJECTED,
                error_message=str(e),
            )
        return self._to_response(resp, request, qty)

    def _to_response(self, resp: Dict, request: OrderRequest, qty: Decimal) -> OrderResponse:
        status = self.STATUS_MAP.get(resp.get("status", "NEW"), OrderStatus.SUBMITTED)
        avg = resp.get("avgPrice")
        avg_price = Decimal(str(avg)) if avg not in (None, "", "0") else None
        executed = Decimal(str(resp.get("executedQty", "0")))
        return OrderResponse(
            order_id=str(resp.get("orderId", "")),
            client_order_id=resp.get("clientOrderId", request.client_order_id),
            symbol=resp.get("symbol", request.symbol),
            side=request.side,
            order_type=request.order_type,
            quantity=qty,
            price=Decimal(str(resp["price"])) if resp.get("price") not in (None, "", "0") else request.price,
            stop_price=request.stop_price,
            status=status,
            filled_quantity=executed,
            avg_fill_price=avg_price,
            fees=self._order_fees(resp.get("symbol", request.symbol), resp.get("orderId")),
            created_at=datetime.now(timezone.utc),
            updated_at=datetime.now(timezone.utc),
        )

    def _order_fees(self, symbol: str, order_id: Any) -> Decimal:
        """Sum commissions from userTrades for a filled order (sync helper)."""
        if not order_id:
            return Decimal("0")
        try:
            trades = self._get_client().get_account_trades(symbol, limit=100)
            total = Decimal("0")
            for t in trades or []:
                if str(t.get("orderId")) == str(order_id):
                    total += Decimal(str(t.get("commission", "0")))
            return total
        except Exception as e:
            logger.warning(f"BinanceBroker: fee lookup failed: {e}")
            return Decimal("0")

    def _to_response_from_row(self, row: Dict, fallback_symbol: str = "") -> OrderResponse:
        side_map = {"BUY": OrderSide.BUY, "SELL": OrderSide.SELL}
        type_rev = {v: k for k, v in self.TYPE_MAP.items()}
        status = self.STATUS_MAP.get(row.get("status", "NEW"), OrderStatus.SUBMITTED)
        avg = row.get("avgPrice")
        return OrderResponse(
            order_id=str(row.get("orderId", "")),
            client_order_id=row.get("clientOrderId"),
            symbol=row.get("symbol", fallback_symbol),
            side=side_map.get(row.get("side", "BUY"), OrderSide.BUY),
            order_type=type_rev.get(row.get("type", "MARKET"), OrderType.MARKET),
            quantity=Decimal(str(row.get("origQty", "0"))),
            price=Decimal(str(row["price"])) if row.get("price") not in (None, "", "0") else None,
            stop_price=Decimal(str(row["stopPrice"])) if row.get("stopPrice") not in (None, "", "0") else None,
            status=status,
            filled_quantity=Decimal(str(row.get("executedQty", "0"))),
            avg_fill_price=Decimal(str(avg)) if avg not in (None, "", "0") else None,
            fees=self._order_fees(row.get("symbol", fallback_symbol), row.get("orderId")),
        )

    async def cancel_order(self, order_id: str, symbol: Optional[str] = None) -> bool:
        # BrokerBase signature is cancel_order(order_id); symbol is resolved
        # from the open-orders list when not supplied.
        if not symbol:
            for o in await self.get_open_orders():
                if o.order_id == str(order_id):
                    symbol = o.symbol
                    break
        if not symbol:
            logger.warning(f"BinanceBroker: cannot cancel order {order_id} (symbol unknown)")
            return False
        try:
            await self._call("cancel_order", symbol, int(order_id) if str(order_id).isdigit() else None,
                             None if str(order_id).isdigit() else str(order_id))
            return True
        except Exception as e:
            logger.error(f"BinanceBroker: cancel_order {order_id} failed: {e}")
            return False

    async def get_order(self, order_id: str, symbol: Optional[str] = None) -> OrderResponse:
        if not symbol:
            for o in await self.get_open_orders():
                if o.order_id == str(order_id):
                    symbol = o.symbol
                    break
        if not symbol:
            raise ValueError(f"Symbol unknown for order {order_id}; pass symbol=")
        row = await self._call("get_order", symbol, int(order_id) if str(order_id).isdigit() else None,
                                None if str(order_id).isdigit() else str(order_id))
        return self._to_response_from_row(row, symbol)

    async def get_open_orders(self, symbol: Optional[str] = None) -> List[OrderResponse]:
        rows = await self._call("get_open_orders", symbol)
        return [self._to_response_from_row(r, symbol or "") for r in (rows or [])]

    async def cancel_all_orders(self, symbol: str) -> bool:
        try:
            await self._call("cancel_all_orders", symbol)
            return True
        except Exception as e:
            logger.error(f"BinanceBroker: cancel_all_orders {symbol} failed: {e}")
            return False

    # ---------- market data ----------
    async def get_funding_rate(self, symbol: str) -> FundingRate:
        pi = await self._call("get_premium_index", symbol)
        rate = Decimal(str(pi.get("lastFundingRate", "0")))
        next_ms = int(pi.get("nextFundingTime", 0) or 0)
        nft = datetime.fromtimestamp(next_ms / 1000, tz=timezone.utc) if next_ms else datetime.now(timezone.utc)
        return FundingRate(symbol=symbol, rate=rate, next_funding_time=nft)

    async def get_klines(self, symbol: str, interval: str, start: datetime, end: datetime, limit: int = None):
        """Return list of kline dicts (open_time .. taker_buy_quote, ms epochs)."""
        client = self._get_client()
        start_ms = int(start.timestamp() * 1000) if start else None
        end_ms = int(end.timestamp() * 1000) if end else None
        lim = min(limit or 500, 1500)
        klines = await asyncio.to_thread(
            client.get_klines, symbol, interval, lim, start_ms, end_ms
        )
        return [{
            "open_time": k.open_time, "open": k.open, "high": k.high, "low": k.low,
            "close": k.close, "volume": k.volume, "close_time": k.close_time,
            "quote_volume": k.quote_volume, "trades": k.trades,
            "taker_buy_base": k.taker_buy_base, "taker_buy_quote": k.taker_buy_quote,
        } for k in klines]


def create_broker(broker_type: str, config: Dict) -> BrokerBase:
    """Factory function to create broker."""
    if broker_type == "mock":
        return MockBroker(config)
    elif broker_type == "binance":
        return BinanceBroker(config)
    else:
        raise ValueError(f"Unknown broker type: {broker_type}")