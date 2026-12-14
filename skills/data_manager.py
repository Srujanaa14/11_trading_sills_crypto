"""
Market Data Manager for Crypto Futures.
Handles data ingestion, storage, and distribution.
"""
import logging
import asyncio
from typing import Dict, List, Optional, Any, Callable, AsyncGenerator
from dataclasses import dataclass, field
from enum import Enum
from datetime import datetime, timezone, timedelta
from decimal import Decimal
from collections import defaultdict
import pandas as pd
import numpy as np

logger = logging.getLogger(__name__)


class DataSource(Enum):
    """Data source types."""
    REST = "rest"
    WEBSOCKET = "websocket"
    FILE = "file"
    DATABASE = "database"


class DataFrequency(Enum):
    """Data frequency."""
    TICK = "tick"
    SECOND = "1s"
    MINUTE_1 = "1m"
    MINUTE_5 = "5m"
    MINUTE_15 = "15m"
    HOUR_1 = "1h"
    HOUR_4 = "4h"
    DAY_1 = "1d"


@dataclass
class DataSubscription:
    """Data subscription request."""
    symbols: List[str]
    frequencies: List[DataFrequency]
    data_types: List[str]  # "ohlcv", "trades", "orderbook", "funding"
    callback: Optional[Callable] = None
    start_time: Optional[datetime] = None
    end_time: Optional[datetime] = None


@dataclass
class OHLCVBar:
    """OHLCV bar data."""
    symbol: str
    timestamp: datetime
    open: Decimal
    high: Decimal
    low: Decimal
    close: Decimal
    volume: Decimal
    trades: int = 0
    vwap: Optional[Decimal] = None

    def to_dict(self) -> Dict:
        return {
            "symbol": self.symbol,
            "timestamp": self.timestamp.isoformat(),
            "open": str(self.open),
            "high": str(self.high),
            "low": str(self.low),
            "close": str(self.close),
            "volume": str(self.volume),
            "trades": self.trades,
            "vwap": str(self.vwap) if self.vwap else None
        }


@dataclass
class TradeData:
    """Individual trade data."""
    symbol: str
    timestamp: datetime
    price: Decimal
    size: Decimal
    side: str  # "buy" or "sell"
    trade_id: str
    is_maker: bool = False


@dataclass
class OrderBookSnapshot:
    """Order book snapshot."""
    symbol: str
    timestamp: datetime
    bids: List[List[Decimal]]  # [[price, size], ...]
    asks: List[List[Decimal]]
    sequence: int = 0


class DataManager:
    """
    Central market data manager.
    Handles multiple data sources, caching, and distribution.
    """

    def __init__(self, config: Optional[Dict] = None):
        self.config = config or {}

        # Data storage
        self.ohlcv_cache: Dict[str, Dict[DataFrequency, pd.DataFrame]] = defaultdict(dict)
        self.trade_cache: Dict[str, List[TradeData]] = defaultdict(list)
        self.orderbook_cache: Dict[str, OrderBookSnapshot] = {}
        self.funding_cache: Dict[str, pd.DataFrame] = {}

        # Subscriptions
        self.subscriptions: List[DataSubscription] = []
        self.active_streams: Dict[str, asyncio.Task] = {}

        # Callbacks
        self.on_bar: Optional[Callable] = None
        self.on_trade: Optional[Callable] = None
        self.on_orderbook: Optional[Callable] = None
        self.on_funding: Optional[Callable] = None

        # Providers
        self.rest_providers: Dict[str, Any] = {}
        self.ws_providers: Dict[str, Any] = {}

        # Cache limits
        self.max_bars_per_symbol = self.config.get("max_bars_per_symbol", 10000)
        self.max_trades_per_symbol = self.config.get("max_trades_per_symbol", 50000)

        # State
        self._running = False
        self._last_update: Dict[str, datetime] = {}

    async def start(self):
        """Start data manager."""
        self._running = True
        logger.info("Data manager started")

    async def stop(self):
        """Stop data manager."""
        self._running = False

        # Stop all streams
        for task in self.active_streams.values():
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass

        self.active_streams.clear()
        logger.info("Data manager stopped")

    def register_rest_provider(self, name: str, provider: Any):
        """Register REST API provider."""
        self.rest_providers[name] = provider
        logger.info(f"Registered REST provider: {name}")

    def register_ws_provider(self, name: str, provider: Any):
        """Register WebSocket provider."""
        self.ws_providers[name] = provider
        logger.info(f"Registered WS provider: {name}")

    async def get_historical_data(
        self,
        symbol: str,
        frequency: DataFrequency,
        start: datetime,
        end: datetime,
        limit: Optional[int] = None
    ) -> pd.DataFrame:
        """Get historical OHLCV data."""
        # Check cache first
        cache_key = f"{symbol}_{frequency.value}"
        if cache_key in self.ohlcv_cache:
            df = self.ohlcv_cache[cache_key]
            # Filter by time range
            mask = (df.index >= start) & (df.index <= end)
            result = df.loc[mask]
            if limit:
                result = result.tail(limit)
            if len(result) > 0:
                return result

        # Fetch from provider
        for provider in self.rest_providers.values():
            if hasattr(provider, 'get_klines'):
                try:
                    df = await provider.get_klines(symbol, frequency.value, start, end, limit)
                    if df is not None and len(df) > 0:
                        self._cache_ohlcv(symbol, frequency, df)
                        return df
                except Exception as e:
                    logger.warning(f"Provider {provider} failed: {e}")

        return pd.DataFrame()

    async def get_funding_rates(
        self,
        symbol: str,
        start: datetime,
        end: datetime
    ) -> pd.DataFrame:
        """Get historical funding rates."""
        cache_key = f"{symbol}_funding"
        if cache_key in self.funding_cache:
            df = self.funding_cache[cache_key]
            mask = (df.index >= start) & (df.index <= end)
            return df.loc[mask]

        for provider in self.rest_providers.values():
            if hasattr(provider, 'get_funding_rates'):
                try:
                    df = await provider.get_funding_rates(symbol, start, end)
                    if df is not None and len(df) > 0:
                        self.funding_cache[cache_key] = df
                        return df
                except Exception as e:
                    logger.warning(f"Funding rate fetch failed: {e}")

        return pd.DataFrame()

    async def subscribe(self, subscription: DataSubscription):
        """Subscribe to real-time data."""
        self.subscriptions.append(subscription)

        # Start WebSocket streams for each symbol/frequency
        for symbol in subscription.symbols:
            for freq in subscription.frequencies:
                stream_key = f"{symbol}_{freq.value}"
                if stream_key not in self.active_streams:
                    task = asyncio.create_task(self._run_stream(symbol, freq, subscription))
                    self.active_streams[stream_key] = task

    async def unsubscribe(self, symbols: List[str], frequencies: List[DataFrequency]):
        """Unsubscribe from data."""
        for symbol in symbols:
            for freq in frequencies:
                stream_key = f"{symbol}_{freq.value}"
                if stream_key in self.active_streams:
                    self.active_streams[stream_key].cancel()
                    try:
                        await self.active_streams[stream_key]
                    except asyncio.CancelledError:
                        pass
                    del self.active_streams[stream_key]

    async def _run_stream(self, symbol: str, frequency: DataFrequency, subscription: DataSubscription):
        """Run WebSocket stream for a symbol."""
        for provider in self.ws_providers.values():
            if hasattr(provider, 'subscribe'):
                try:
                    await provider.subscribe(symbol, frequency.value, self._handle_ws_message)
                    return
                except Exception as e:
                    logger.warning(f"WS provider {provider} failed: {e}")

        logger.error(f"No WS provider available for {symbol} {frequency.value}")

    async def _handle_ws_message(self, message: Dict):
        """Handle incoming WebSocket message."""
        msg_type = message.get("type")

        if msg_type == "kline" or msg_type == "candle":
            await self._process_bar(message)
        elif msg_type == "trade":
            await self._process_trade(message)
        elif msg_type == "depth" or msg_type == "orderbook":
            await self._process_orderbook(message)
        elif msg_type == "funding":
            await self._process_funding(message)

    async def _process_bar(self, message: Dict):
        """Process bar/candle data."""
        symbol = message.get("symbol")
        timestamp = datetime.fromisoformat(message.get("timestamp").replace("Z", "+00:00"))

        bar = OHLCVBar(
            symbol=symbol,
            timestamp=timestamp,
            open=Decimal(str(message.get("open", 0))),
            high=Decimal(str(message.get("high", 0))),
            low=Decimal(str(message.get("low", 0))),
            close=Decimal(str(message.get("close", 0))),
            volume=Decimal(str(message.get("volume", 0))),
            trades=message.get("trades", 0),
            vwap=Decimal(str(message["vwap"])) if message.get("vwap") else None
        )

        # Update cache
        freq = DataFrequency(message.get("interval", "1m"))
        self._cache_bar(bar, freq)

        # Update last update time
        self._last_update[symbol] = timestamp

        # Callbacks
        for sub in self.subscriptions:
            if symbol in sub.symbols and freq in sub.frequencies and "ohlcv" in sub.data_types:
                if sub.callback:
                    await sub.callback(bar)

        if self.on_bar:
            await self.on_bar(bar)

    async def _process_trade(self, message: Dict):
        """Process trade data."""
        symbol = message.get("symbol")

        trade = TradeData(
            symbol=symbol,
            timestamp=datetime.fromisoformat(message.get("timestamp").replace("Z", "+00:00")),
            price=Decimal(str(message.get("price", 0))),
            size=Decimal(str(message.get("size", 0))),
            side=message.get("side", "buy"),
            trade_id=message.get("trade_id", ""),
            is_maker=message.get("is_maker", False)
        )

        # Cache trade
        self.trade_cache[symbol].append(trade)
        if len(self.trade_cache[symbol]) > self.max_trades_per_symbol:
            self.trade_cache[symbol] = self.trade_cache[symbol][-self.max_trades_per_symbol:]

        # Callbacks
        for sub in self.subscriptions:
            if symbol in sub.symbols and "trades" in sub.data_types:
                if sub.callback:
                    await sub.callback(trade)

        if self.on_trade:
            await self.on_trade(trade)

    async def _process_orderbook(self, message: Dict):
        """Process order book data."""
        symbol = message.get("symbol")

        snapshot = OrderBookSnapshot(
            symbol=symbol,
            timestamp=datetime.fromisoformat(message.get("timestamp").replace("Z", "+00:00")),
            bids=[[Decimal(str(p)), Decimal(str(s))] for p, s in message.get("bids", [])],
            asks=[[Decimal(str(p)), Decimal(str(s))] for p, s in message.get("asks", [])],
            sequence=message.get("sequence", 0)
        )

        self.orderbook_cache[symbol] = snapshot

        if self.on_orderbook:
            await self.on_orderbook(snapshot)

    async def _process_funding(self, message: Dict):
        """Process funding rate data."""
        symbol = message.get("symbol")
        timestamp = datetime.fromisoformat(message.get("timestamp").replace("Z", "+00:00"))
        rate = Decimal(str(message.get("funding_rate", 0)))

        # Update funding cache
        cache_key = f"{symbol}_funding"
        if cache_key not in self.funding_cache:
            self.funding_cache[cache_key] = pd.DataFrame(columns=["funding_rate"])

        df = self.funding_cache[cache_key]
        df.loc[timestamp] = {"funding_rate": rate}
        self.funding_cache[cache_key] = df.sort_index()

        if self.on_funding:
            await self.on_funding(symbol, rate, timestamp)

    def _cache_bar(self, bar: OHLCVBar, frequency: DataFrequency):
        """Cache a single bar."""
        cache_key = f"{bar.symbol}_{frequency.value}"

        if cache_key not in self.ohlcv_cache:
            self.ohlcv_cache[cache_key] = pd.DataFrame(
                columns=["open", "high", "low", "close", "volume", "trades", "vwap"]
            )

        df = self.ohlcv_cache[cache_key]
        df.loc[bar.timestamp] = {
            "open": float(bar.open),
            "high": float(bar.high),
            "low": float(bar.low),
            "close": float(bar.close),
            "volume": float(bar.volume),
            "trades": bar.trades,
            "vwap": float(bar.vwap) if bar.vwap else None
        }

        # Trim cache
        if len(df) > self.max_bars_per_symbol:
            self.ohlcv_cache[cache_key] = df.tail(self.max_bars_per_symbol)

    def _cache_ohlcv(self, symbol: str, frequency: DataFrequency, df: pd.DataFrame):
        """Cache OHLCV DataFrame."""
        cache_key = f"{symbol}_{frequency.value}"

        # Ensure datetime index
        if not isinstance(df.index, pd.DatetimeIndex):
            df.index = pd.to_datetime(df.index)

        df = df.sort_index()

        # Trim
        if len(df) > self.max_bars_per_symbol:
            df = df.tail(self.max_bars_per_symbol)

        self.ohlcv_cache[cache_key] = df

    def get_latest_bar(self, symbol: str, frequency: DataFrequency) -> Optional[OHLCVBar]:
        """Get latest cached bar."""
        cache_key = f"{symbol}_{frequency.value}"
        if cache_key in self.ohlcv_cache:
            df = self.ohlcv_cache[cache_key]
            if len(df) > 0:
                last = df.iloc[-1]
                return OHLCVBar(
                    symbol=symbol,
                    timestamp=df.index[-1].to_pydatetime(),
                    open=Decimal(str(last["open"])),
                    high=Decimal(str(last["high"])),
                    low=Decimal(str(last["low"])),
                    close=Decimal(str(last["close"])),
                    volume=Decimal(str(last["volume"])),
                    trades=int(last.get("trades", 0)),
                    vwap=Decimal(str(last["vwap"])) if last.get("vwap") else None
                )
        return None

    def get_latest_price(self, symbol: str) -> Optional[Decimal]:
        """Get latest price from any cached data."""
        # Try orderbook first
        if symbol in self.orderbook_cache:
            ob = self.orderbook_cache[symbol]
            if ob.bids and ob.asks:
                return (ob.bids[0][0] + ob.asks[0][0]) / 2

        # Try latest trade
        if symbol in self.trade_cache and self.trade_cache[symbol]:
            return self.trade_cache[symbol][-1].price

        # Try latest bar
        for freq in DataFrequency:
            bar = self.get_latest_bar(symbol, freq)
            if bar:
                return bar.close

        return None

    def get_orderbook(self, symbol: str) -> Optional[OrderBookSnapshot]:
        """Get latest orderbook snapshot."""
        return self.orderbook_cache.get(symbol)

    def get_recent_trades(self, symbol: str, count: int = 100) -> List[TradeData]:
        """Get recent trades."""
        trades = self.trade_cache.get(symbol, [])
        return trades[-count:]

    def calculate_vwap(self, symbol: str, frequency: DataFrequency, periods: int = 20) -> Optional[Decimal]:
        """Calculate VWAP from cached data."""
        cache_key = f"{symbol}_{frequency.value}"
        if cache_key not in self.ohlcv_cache:
            return None

        df = self.ohlcv_cache[cache_key]
        if len(df) < periods:
            return None

        recent = df.tail(periods)
        typical_price = (recent["high"] + recent["low"] + recent["close"]) / 3
        vwap = (typical_price * recent["volume"]).sum() / recent["volume"].sum()

        return Decimal(str(vwap))

    def get_stats(self) -> Dict:
        """Get data manager statistics."""
        return {
            "symbols_cached": list(self.ohlcv_cache.keys()),
            "bars_cached": {k: len(v) for k, v in self.ohlcv_cache.items()},
            "trades_cached": {k: len(v) for k, v in self.trade_cache.items()},
            "orderbooks_cached": list(self.orderbook_cache.keys()),
            "funding_cached": list(self.funding_cache.keys()),
            "active_streams": list(self.active_streams.keys()),
            "subscriptions": len(self.subscriptions),
            "last_updates": {k: v.isoformat() for k, v in self._last_update.items()}
        }


# Data provider interface
class DataProvider:
    """Base class for data providers."""

    async def get_klines(self, symbol: str, interval: str, start: datetime, end: datetime, limit: int = None) -> pd.DataFrame:
        """Get historical klines."""
        raise NotImplementedError

    async def get_funding_rates(self, symbol: str, start: datetime, end: datetime) -> pd.DataFrame:
        """Get funding rates."""
        raise NotImplementedError

    async def subscribe(self, symbol: str, interval: str, callback: Callable):
        """Subscribe to real-time data."""
        raise NotImplementedError

    async def unsubscribe(self, symbol: str, interval: str):
        """Unsubscribe from real-time data."""
        raise NotImplementedError


class MockDataProvider(DataProvider):
    """Mock data provider for testing."""

    def __init__(self, base_price: Decimal = Decimal("50000")):
        self.base_price = base_price

    async def get_klines(self, symbol: str, interval: str, start: datetime, end: datetime, limit: int = None) -> pd.DataFrame:
        """Generate mock OHLCV data."""
        # Generate timestamps
        freq_map = {
            "1m": "1min", "5m": "5min", "15m": "15min",
            "1h": "1h", "4h": "4h", "1d": "1D"
        }
        freq = freq_map.get(interval, "1H")

        timestamps = pd.date_range(start, end, freq=freq)
        if limit:
            timestamps = timestamps[-limit:]

        # Generate random walk prices
        np.random.seed(42)
        returns = np.random.normal(0, 0.01, len(timestamps))
        prices = float(self.base_price) * (1 + np.cumsum(returns))

        # Generate OHLCV
        data = []
        for i, ts in enumerate(timestamps):
            close = prices[i]
            volatility = abs(np.random.normal(0, 0.005))
            high = close * (1 + volatility)
            low = close * (1 - volatility)
            open_price = prices[i-1] if i > 0 else close
            volume = np.random.uniform(100, 10000)

            data.append({
                "open": float(open_price),
                "high": float(high),
                "low": float(low),
                "close": float(close),
                "volume": float(volume),
                "trades": int(np.random.uniform(50, 500))
            })

        df = pd.DataFrame(data, index=timestamps)
        return df

    async def get_funding_rates(self, symbol: str, start: datetime, end: datetime) -> pd.DataFrame:
        """Generate mock funding rates."""
        timestamps = pd.date_range(start, end, freq="8H")
        rates = np.random.normal(0.0001, 0.0005, len(timestamps))

        df = pd.DataFrame({"funding_rate": rates}, index=timestamps)
        return df

    async def subscribe(self, symbol: str, interval: str, callback: Callable):
        """Mock subscription - generates random data."""
        async def generate_data():
            while True:
                await asyncio.sleep(1)
                price = float(self.base_price) * (1 + np.random.normal(0, 0.001))
                await callback({
                    "type": "kline",
                    "symbol": symbol,
                    "interval": interval,
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "open": str(price),
                    "high": str(price * 1.001),
                    "low": str(price * 0.999),
                    "close": str(price),
                    "volume": str(np.random.uniform(10, 100)),
                    "trades": np.random.randint(5, 50)
                })

        asyncio.create_task(generate_data())

    async def unsubscribe(self, symbol: str, interval: str):
        pass


class BinanceWebSocketProvider(DataProvider):
    """Binance WebSocket data provider - wraps BinanceClient WS streams for DataManager (R01).

    Maps symbol + interval to a Binance kline stream name, registers callbacks with
    BinanceClient, and bridges synchronous WebSocket callbacks to async DataManager
    callbacks so live candles flow continuously with auto-reconnect (R01).
    """

    def __init__(self, client: 'BinanceClient'):
        self.client = client
        self._subscriptions: Dict[str, List[Callable]] = {}
        self._started = False

    async def get_klines(self, symbol: str, interval: str, start: datetime, end: datetime, limit: int = None) -> pd.DataFrame:
        """WS provider does not serve historical klines; delegate to REST provider."""
        return pd.DataFrame()

    async def get_funding_rates(self, symbol: str, start: datetime, end: datetime) -> pd.DataFrame:
        """WS provider does not serve funding rates; delegate to REST provider."""
        return pd.DataFrame()

    async def subscribe(self, symbol: str, interval: str, callback: Callable):
        """Subscribe to a Binance kline stream for symbol+interval."""
        stream = f"{symbol.lower()}@kline_{interval}"

        # Ensure WebSocket is running (auto-reconnect handled by BinanceClient, R01)
        if not self._started:
            self.client.start_websocket()
            self._started = True

        # Store callback keyed by stream
        if stream not in self._subscriptions:
            self._subscriptions[stream] = []
        self._subscriptions[stream].append(callback)

        # Capture the owning asyncio loop before entering the WebSocket thread.
        loop = asyncio.get_running_loop()

        # Register a bridging callback with BinanceClient that forwards to our callbacks
        def _bridge(payload: Dict):
            try:
                if loop.is_closed():
                    return
                for cb in list(self._subscriptions.get(stream, [])):
                    asyncio.run_coroutine_threadsafe(cb(payload), loop)
            except Exception as e:
                logger.error(f"WS bridge error for {stream}: {e}")

        self.client.subscribe([stream], _bridge)

    async def unsubscribe(self, symbol: str, interval: str):
        """Unsubscribe from a Binance kline stream."""
        stream = f"{symbol.lower()}@kline_{interval}"
        self._subscriptions.pop(stream, None)
        try:
            self.client.unsubscribe([stream])
        except Exception as e:
            logger.warning(f"WS unsubscribe failed for {stream}: {e}")


class BinanceRestProvider(DataProvider):
    """Binance REST API data provider - wraps BinanceClient for DataManager."""

    def __init__(self, client: 'BinanceClient'):
        self.client = client

    async def get_klines(self, symbol: str, interval: str, start: datetime, end: datetime, limit: int = None) -> pd.DataFrame:
        """Fetch klines from Binance via REST."""
        # Map DataManager interval to Binance interval
        interval_map = {
            "1m": "1m",
            "5m": "5m",
            "15m": "15m",
            "1h": "1h",
            "4h": "4h",
            "1d": "1d",
        }
        binance_interval = interval_map.get(interval, "1h")

        # BinanceClient.get_klines is sync - run in executor
        loop = asyncio.get_running_loop()
        df = await loop.run_in_executor(
            None,
            lambda: self.client.get_klines_df(symbol, binance_interval, limit=limit or 500)
        )

        if df is not None and not df.empty:
            # Ensure timezone-aware index
            if df.index.tz is None:
                df.index = df.index.tz_localize(timezone.utc)
            elif df.index.tz != timezone.utc:
                df.index = df.index.tz_convert(timezone.utc)

            # Filter by time range if provided
            if start:
                df = df[df.index >= start]
            if end:
                df = df[df.index <= end]

        return df if df is not None else pd.DataFrame()

    async def get_funding_rates(self, symbol: str, start: datetime, end: datetime) -> pd.DataFrame:
        """Fetch funding rates from Binance via REST."""
        loop = asyncio.get_running_loop()
        df = await loop.run_in_executor(
            None,
            lambda: self.client.get_funding_rate_df(symbol, limit=500)
        )

        if df is not None and not df.empty:
            if df.index.tz is None:
                df.index = df.index.tz_localize(timezone.utc)
            elif df.index.tz != timezone.utc:
                df.index = df.index.tz_convert(timezone.utc)

            if start:
                df = df[df.index >= start]
            if end:
                df = df[df.index <= end]

        return df if df is not None else pd.DataFrame()

    async def subscribe(self, symbol: str, interval: str, callback: Callable):
        """Subscribe via WebSocket - delegate to DataManager's WS handling."""
        pass  # DataManager handles WS subscriptions directly

    async def unsubscribe(self, symbol: str, interval: str):
        pass


def init_data_manager(config: Dict = None) -> DataManager:
    """Initialize a data manager from config (backward-compatible factory)."""
    return DataManager(config or {})