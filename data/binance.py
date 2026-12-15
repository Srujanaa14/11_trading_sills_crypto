"""
Binance USDT-M Futures REST + WebSocket client.
Supports both testnet and live environments.
"""
import time
import hmac
import hashlib
import json
import logging
from typing import Dict, List, Optional, Any, Callable
from dataclasses import dataclass
from urllib.parse import urlencode
import requests
import pandas as pd
import numpy as np
from threading import Thread, Lock
from websocket import WebSocketApp

logger = logging.getLogger(__name__)


@dataclass
class Kline:
    """Single kline/candlestick data."""
    open_time: int
    open: float
    high: float
    low: float
    close: float
    volume: float
    close_time: int
    quote_volume: float
    trades: int
    taker_buy_base: float
    taker_buy_quote: float


@dataclass
class FundingRate:
    """Funding rate data."""
    symbol: str
    funding_rate: float
    funding_time: int


@dataclass
class OpenInterest:
    """Open interest data."""
    symbol: str
    open_interest: float
    time: int


@dataclass
class Ticker24h:
    """24h ticker statistics."""
    symbol: str
    price_change: float
    price_change_percent: float
    weighted_avg_price: float
    prev_close_price: float
    last_price: float
    last_qty: float
    bid_price: float
    bid_qty: float
    ask_price: float
    ask_qty: float
    open_price: float
    high_price: float
    low_price: float
    volume: float
    quote_volume: float
    open_time: int
    close_time: int
    first_id: int
    last_id: int
    count: int


class BinanceClient:
    """
    Binance USDT-M Futures client.
    Supports REST API and WebSocket streams.
    """

    BASE_URLS = {
        "testnet": "https://testnet.binancefuture.com",
        "live": "https://fapi.binance.com"
    }

    WS_URLS = {
        "testnet": "wss://stream.binancefuture.com/ws",
        "live": "wss://fstream.binance.com/ws"
    }

    def __init__(
        self,
        api_key: Optional[str] = None,
        api_secret: Optional[str] = None,
        testnet: bool = True,
        timeout: int = 10
    ):
        self.api_key = api_key
        self.api_secret = api_secret
        self.testnet = testnet
        self.base_url = self.BASE_URLS["testnet" if testnet else "live"]
        self.ws_url = self.WS_URLS["testnet" if testnet else "live"]
        self.timeout = timeout
        self.session = requests.Session()
        self.session.headers.update({"Content-Type": "application/json"})
        if api_key:
            self.session.headers.update({"X-MBX-APIKEY": api_key})

        # WebSocket state
        self._ws: Optional[WebSocketApp] = None
        self._ws_thread: Optional[Thread] = None
        self._ws_lock = Lock()
        self._callbacks: Dict[str, List[Callable]] = {}
        self._running = False
        # Reconnection / backoff state (R01)
        self._reconnect_delay: float = 1.0
        self._max_reconnect_delay: float = 60.0
        self._reconnect_count: int = 0
        self._should_reconnect: bool = True
        self._reconnect_thread: Optional[Thread] = None

    # ==================== REST API ====================

    def _sign_params(self, params: Dict) -> Dict:
        """Add timestamp and signature to params."""
        params["timestamp"] = int(time.time() * 1000)
        query_string = urlencode(params)
        signature = hmac.new(
            self.api_secret.encode("utf-8"),
            query_string.encode("utf-8"),
            hashlib.sha256
        ).hexdigest()
        params["signature"] = signature
        return params

    def _request(
        self,
        method: str,
        endpoint: str,
        params: Optional[Dict] = None,
        signed: bool = False,
        max_retries: int = 3,
        base_delay: float = 1.0
    ) -> Any:
        """Make HTTP request to Binance API with exponential backoff for rate limits (R01)."""
        url = f"{self.base_url}{endpoint}"
        params = params or {}

        if signed:
            if not self.api_key or not self.api_secret:
                raise ValueError("API key and secret required for signed requests")
            params = self._sign_params(params)

        delay = base_delay
        for attempt in range(max_retries):
            try:
                if method == "GET":
                    response = self.session.get(url, params=params, timeout=self.timeout)
                elif method == "POST":
                    response = self.session.post(url, params=params, timeout=self.timeout)
                elif method == "DELETE":
                    response = self.session.delete(url, params=params, timeout=self.timeout)
                else:
                    raise ValueError(f"Unsupported method: {method}")

                # Handle rate limit (HTTP 429) with exponential backoff
                if response.status_code == 429:
                    logger.warning(f"Rate limited (429) on {endpoint}, attempt {attempt + 1}/{max_retries}, waiting {delay:.1f}s")
                    time.sleep(delay)
                    delay *= 2
                    continue

                response.raise_for_status()
                return response.json()
            except requests.exceptions.RequestException as e:
                if attempt == max_retries - 1:
                    logger.error(f"API request failed after {max_retries} attempts: {e}")
                    raise
                logger.warning(f"Request attempt {attempt + 1} failed: {e}, retrying in {delay:.1f}s")
                time.sleep(delay)
                delay *= 2

        raise RuntimeError(f"API request failed after {max_retries} retries")

    def get_exchange_info(self) -> Dict:
        """Get exchange trading rules and symbol info."""
        return self._request("GET", "/fapi/v1/exchangeInfo")

    def get_klines(
        self,
        symbol: str,
        interval: str = "1h",
        limit: int = 1500,
        start_time: Optional[int] = None,
        end_time: Optional[int] = None
    ) -> List[Kline]:
        """
        Get kline/candlestick data.

        Args:
            symbol: Trading pair (e.g., "BTCUSDT")
            interval: Kline interval (1m, 3m, 5m, 15m, 30m, 1h, 2h, 4h, 6h, 8h, 12h, 1d, 3d, 1w, 1M)
            limit: Max 1500
            start_time: Start time in milliseconds
            end_time: End time in milliseconds
        """
        params = {"symbol": symbol, "interval": interval, "limit": limit}
        if start_time:
            params["startTime"] = start_time
        if end_time:
            params["endTime"] = end_time

        data = self._request("GET", "/fapi/v1/klines", params)
        return [Kline(
            open_time=k[0], open=float(k[1]), high=float(k[2]), low=float(k[3]),
            close=float(k[4]), volume=float(k[5]), close_time=k[6],
            quote_volume=float(k[7]), trades=k[8], taker_buy_base=float(k[9]),
            taker_buy_quote=float(k[10])
        ) for k in data]

    def get_klines_df(
        self,
        symbol: str,
        interval: str = "1h",
        limit: int = 1500,
        start_time: Optional[int] = None,
        end_time: Optional[int] = None
    ) -> pd.DataFrame:
        """Get klines as DataFrame with proper types and datetime index."""
        klines = self.get_klines(symbol, interval, limit, start_time, end_time)
        df = pd.DataFrame([{
            "open_time": pd.to_datetime(k.open_time, unit="ms"),
            "open": k.open,
            "high": k.high,
            "low": k.low,
            "close": k.close,
            "volume": k.volume,
            "close_time": pd.to_datetime(k.close_time, unit="ms"),
            "quote_volume": k.quote_volume,
            "trades": k.trades,
        } for k in klines])
        df.set_index("open_time", inplace=True)
        return df

    def get_funding_rate(
        self,
        symbol: str,
        limit: int = 100,
        start_time: Optional[int] = None,
        end_time: Optional[int] = None
    ) -> List[FundingRate]:
        """Get funding rate history."""
        params = {"symbol": symbol, "limit": limit}
        if start_time:
            params["startTime"] = start_time
        if end_time:
            params["endTime"] = end_time

        data = self._request("GET", "/fapi/v1/fundingRate", params)
        return [FundingRate(
            symbol=fr["symbol"],
            funding_rate=float(fr["fundingRate"]),
            funding_time=fr["fundingTime"]
        ) for fr in data]

    def get_funding_rate_df(self, symbol: str, limit: int = 100) -> pd.DataFrame:
        """Get funding rates as DataFrame."""
        rates = self.get_funding_rate(symbol, limit)
        df = pd.DataFrame([{
            "funding_time": pd.to_datetime(r.funding_time, unit="ms"),
            "funding_rate": r.funding_rate
        } for r in rates])
        df.set_index("funding_time", inplace=True)
        return df

    def get_premium_index(self, symbol: str) -> Dict:
        """Get mark price and funding rate (premium index)."""
        return self._request("GET", "/fapi/v1/premiumIndex", {"symbol": symbol})

    def get_open_interest(self, symbol: str) -> OpenInterest:
        """Get current open interest."""
        data = self._request("GET", "/fapi/v1/openInterest", {"symbol": symbol})
        return OpenInterest(
            symbol=data["symbol"],
            open_interest=float(data["openInterest"]),
            time=data["time"]
        )

    def get_open_interest_history(
        self,
        symbol: str,
        period: str = "5m",
        limit: int = 500
    ) -> List[OpenInterest]:
        """Get open interest history."""
        params = {"symbol": symbol, "period": period, "limit": limit}
        data = self._request("GET", "/futures/data/openInterestHist", params)
        return [OpenInterest(
            symbol=d["symbol"],
            open_interest=float(d["sumOpenInterest"]),
            time=d["timestamp"]
        ) for d in data]

    def get_ticker_24h(self, symbol: str) -> Ticker24h:
        """Get 24h ticker price change statistics."""
        data = self._request("GET", "/fapi/v1/ticker/24hr", {"symbol": symbol})
        return Ticker24h(
            symbol=data["symbol"],
            price_change=float(data["priceChange"]),
            price_change_percent=float(data["priceChangePercent"]),
            weighted_avg_price=float(data["weightedAvgPrice"]),
            prev_close_price=float(data.get("prevClosePrice", 0.0)),
            last_price=float(data["lastPrice"]),
            last_qty=float(data.get("lastQty", 0.0)),
            bid_price=float(data.get("bidPrice", 0.0)),
            bid_qty=float(data.get("bidQty", 0.0)),
            ask_price=float(data.get("askPrice", 0.0)),
            ask_qty=float(data.get("askQty", 0.0)),
            open_price=float(data["openPrice"]),
            high_price=float(data["highPrice"]),
            low_price=float(data["lowPrice"]),
            volume=float(data["volume"]),
            quote_volume=float(data["quoteVolume"]),
            open_time=data["openTime"],
            close_time=data["closeTime"],
            first_id=data["firstId"],
            last_id=data["lastId"],
            count=data["count"]
        )

    def get_all_tickers_24h(self) -> List[Ticker24h]:
        """Get 24h tickers for all symbols."""
        data = self._request("GET", "/fapi/v1/ticker/24hr")
        return [Ticker24h(
            symbol=d["symbol"],
            price_change=float(d["priceChange"]),
            price_change_percent=float(d["priceChangePercent"]),
            weighted_avg_price=float(d["weightedAvgPrice"]),
            prev_close_price=float(d.get("prevClosePrice", 0.0)),
            last_price=float(d["lastPrice"]),
            last_qty=float(d.get("lastQty", 0.0)),
            bid_price=float(d.get("bidPrice", 0.0)),
            bid_qty=float(d.get("bidQty", 0.0)),
            ask_price=float(d.get("askPrice", 0.0)),
            ask_qty=float(d.get("askQty", 0.0)),
            open_price=float(d["openPrice"]),
            high_price=float(d["highPrice"]),
            low_price=float(d["lowPrice"]),
            volume=float(d["volume"]),
            quote_volume=float(d["quoteVolume"]),
            open_time=d["openTime"],
            close_time=d["closeTime"],
            first_id=d["firstId"],
            last_id=d["lastId"],
            count=d["count"]
        ) for d in data]

    # Account endpoints (require API key)
    def get_account(self) -> Dict:
        """Get account info (positions, balances)."""
        return self._request("GET", "/fapi/v2/account", signed=True)

    def get_position_risk(self, symbol: Optional[str] = None) -> List[Dict]:
        """Get position risk info."""
        params = {}
        if symbol:
            params["symbol"] = symbol
        return self._request("GET", "/fapi/v2/positionRisk", params, signed=True)

    def get_balance(self) -> List[Dict]:
        """Get account balances."""
        return self._request("GET", "/fapi/v2/balance", signed=True)

    def get_income_history(
        self,
        symbol: Optional[str] = None,
        income_type: Optional[str] = None,
        limit: int = 1000
    ) -> List[Dict]:
        """Get income history (funding fees, realized PnL, etc.)."""
        params = {"limit": limit}
        if symbol:
            params["symbol"] = symbol
        if income_type:
            params["incomeType"] = income_type
        return self._request("GET", "/fapi/v1/income", params, signed=True)

    # Order endpoints
    def place_order(
        self,
        symbol: str,
        side: str,
        order_type: str,
        quantity: float,
        price: Optional[float] = None,
        stop_price: Optional[float] = None,
        time_in_force: str = "GTC",
        reduce_only: bool = False,
        close_position: bool = False,
        new_client_order_id: Optional[str] = None,
        post_only: bool = False,
        working_type: Optional[str] = None
    ) -> Dict:
        """Place a new order.

        Adds newClientOrderId (idempotency), postOnly and workingType support
        for live futures trading.
        """
        params = {
            "symbol": symbol,
            "side": side,
            "type": order_type,
            "quantity": quantity,
            "timeInForce": time_in_force,
        }
        if price:
            params["price"] = price
        if stop_price:
            params["stopPrice"] = stop_price
        if reduce_only:
            params["reduceOnly"] = "true"
        if close_position:
            params["closePosition"] = "true"
        if new_client_order_id:
            params["newClientOrderId"] = new_client_order_id
        if post_only:
            params["postOnly"] = "true"
        if working_type:
            params["workingType"] = working_type

        return self._request("POST", "/fapi/v1/order", params, signed=True)

    def get_book_ticker(self, symbol: str) -> Dict:
        """Best bid/ask price and qty for a symbol."""
        return self._request("GET", "/fapi/v1/ticker/bookTicker", {"symbol": symbol})

    def get_orderbook(self, symbol: str, limit: int = 100) -> Dict:
        """Order book depth (bids/asks). limit max 5000."""
        params = {"symbol": symbol, "limit": limit}
        return self._request("GET", "/fapi/v1/depth", params)

    def get_exchange_info_filters(self) -> Dict:
        """Exchange info with symbol filters (lot size, tick size, min notional)."""
        return self._request("GET", "/fapi/v1/exchangeInfo", {})

    def cancel_order(self, symbol: str, order_id: Optional[int] = None, orig_client_order_id: Optional[str] = None) -> Dict:
        """Cancel an active order."""
        params = {"symbol": symbol}
        if order_id:
            params["orderId"] = order_id
        if orig_client_order_id:
            params["origClientOrderId"] = orig_client_order_id
        return self._request("DELETE", "/fapi/v1/order", params, signed=True)

    def cancel_all_orders(self, symbol: str) -> Dict:
        """Cancel all open orders for a symbol."""
        return self._request("DELETE", "/fapi/v1/allOpenOrders", {"symbol": symbol}, signed=True)

    def get_order(self, symbol: str, order_id: Optional[int] = None, orig_client_order_id: Optional[str] = None) -> Dict:
        """Query order status."""
        params = {"symbol": symbol}
        if order_id:
            params["orderId"] = order_id
        if orig_client_order_id:
            params["origClientOrderId"] = orig_client_order_id
        return self._request("GET", "/fapi/v1/order", params, signed=True)

    def get_open_orders(self, symbol: Optional[str] = None) -> List[Dict]:
        """Get all open orders."""
        params = {}
        if symbol:
            params["symbol"] = symbol
        return self._request("GET", "/fapi/v1/openOrders", params, signed=True)

    def get_account_trades(self, symbol: str, limit: int = 500) -> List[Dict]:
        """Get account trade history."""
        return self._request("GET", "/fapi/v1/userTrades", {"symbol": symbol, "limit": limit}, signed=True)

    def change_leverage(self, symbol: str, leverage: int) -> Dict:
        """Change initial leverage."""
        return self._request("POST", "/fapi/v1/leverage", {"symbol": symbol, "leverage": leverage}, signed=True)

    def change_margin_type(self, symbol: str, margin_type: str) -> Dict:
        """Change margin type (ISOLATED/CROSSED)."""
        return self._request("POST", "/fapi/v1/marginType", {"symbol": symbol, "marginType": margin_type}, signed=True)

    # ==================== WebSocket ====================

    def _on_message(self, ws: WebSocketApp, message: str):
        """Handle incoming WebSocket message."""
        try:
            data = json.loads(message)
            stream = data.get("stream", "")
            payload = data.get("data", data)

            # Route to callbacks
            for pattern, callbacks in self._callbacks.items():
                if self._match_stream(pattern, stream):
                    for cb in callbacks:
                        try:
                            cb(payload)
                        except Exception as e:
                            logger.error(f"Callback error: {e}")
        except Exception as e:
            logger.error(f"WS message error: {e}")

    def _on_error(self, ws: WebSocketApp, error: Exception):
        logger.error(f"WS error: {error}")

    def _on_close(self, ws: WebSocketApp, close_status_code, close_msg):
        logger.info(f"WS closed: {close_status_code} - {close_msg}")
        self._running = False
        # Auto-reconnect with exponential backoff unless explicitly stopped (R01)
        if self._should_reconnect:
            self._schedule_reconnect()

    def _schedule_reconnect(self):
        """Schedule an auto-reconnect with exponential backoff (R01)."""
        if not self._should_reconnect:
            return
        # Avoid spawning multiple reconnect threads
        if self._reconnect_thread and self._reconnect_thread.is_alive():
            return
        self._reconnect_thread = Thread(target=self._reconnect_loop, daemon=True)
        self._reconnect_thread.start()

    def _reconnect_loop(self):
        """Reconnect loop with exponential backoff (R01)."""
        while self._should_reconnect and not self._running:
            delay = min(self._reconnect_delay * (2 ** self._reconnect_count), self._max_reconnect_delay)
            logger.info(f"Reconnecting WebSocket in {delay:.1f}s (attempt {self._reconnect_count + 1})")
            time.sleep(delay)
            if not self._should_reconnect:
                break
            try:
                self.start_websocket()
                if self._running:
                    # Resubscribe all previously registered streams after reconnect (R01)
                    streams = list(self._callbacks.keys())
                    if streams:
                        logger.info(f"Resubscribing to {len(streams)} streams after reconnect")
                        # Re-register callbacks are already in self._callbacks;
                        # just send the SUBSCRIBE message for all known streams.
                        self._ws.send(json.dumps({
                            "method": "SUBSCRIBE",
                            "params": streams,
                            "id": int(time.time() * 1000)
                        }))
                    self._reconnect_count = 0
                    self._reconnect_delay = 1.0
                    logger.info("WebSocket reconnected and resubscribed")
                    return
            except Exception as e:
                logger.error(f"Reconnect attempt {self._reconnect_count + 1} failed: {e}")
            self._reconnect_count += 1
        if not self._running:
            logger.warning("WebSocket reconnection exhausted; WS is down")

    def _on_open(self, ws: WebSocketApp):
        logger.info("WS connected")
        self._running = True
        self._reconnect_count = 0
        self._reconnect_delay = 1.0

    def _match_stream(self, pattern: str, stream: str) -> bool:
        """Simple stream pattern matching."""
        if pattern == "*":
            return True
        if pattern.endswith("*"):
            return stream.startswith(pattern[:-1])
        return stream == pattern

    def subscribe(self, streams: List[str], callback: Callable[[Dict], None]):
        """
        Subscribe to WebSocket streams.

        Args:
            streams: List of stream names (e.g., ["btcusdt@kline_1h", "btcusdt@markPrice"])
            callback: Function to call with stream data
        """
        for stream in streams:
            if stream not in self._callbacks:
                self._callbacks[stream] = []
            self._callbacks[stream].append(callback)

        if self._ws and self._running:
            self._ws.send(json.dumps({
                "method": "SUBSCRIBE",
                "params": streams,
                "id": int(time.time() * 1000)
            }))

    def unsubscribe(self, streams: List[str]):
        """Unsubscribe from streams."""
        if self._ws and self._running:
            self._ws.send(json.dumps({
                "method": "UNSUBSCRIBE",
                "params": streams,
                "id": int(time.time() * 1000)
            }))
        for stream in streams:
            self._callbacks.pop(stream, None)

    def start_websocket(self):
        """Start WebSocket connection in background thread."""
        with self._ws_lock:
            if self._ws and self._running:
                return

            self._should_reconnect = True
            self._ws = WebSocketApp(
                self.ws_url,
                on_message=self._on_message,
                on_error=self._on_error,
                on_close=self._on_close,
                on_open=self._on_open
            )
            self._ws_thread = Thread(target=self._ws.run_forever, daemon=True)
            self._ws_thread.start()

            # Wait for connection
            for _ in range(50):
                if self._running:
                    break
                time.sleep(0.1)

    def stop_websocket(self):
        """Stop WebSocket connection (disables auto-reconnect)."""
        self._should_reconnect = False
        with self._ws_lock:
            if self._ws:
                self._ws.close()
                self._ws = None
            self._running = False

    def get_klines_full_history(
        self,
        symbol: str,
        interval: str = "1h",
        days: int = 730
    ) -> pd.DataFrame:
        """
        Fetch full historical klines by paginating backwards.

        Args:
            symbol: Trading pair
            interval: Kline interval
            days: Number of days of history
        """
        end_time = int(time.time() * 1000)
        all_klines = []
        total_hours = days * 24
        fetched_hours = 0

        while fetched_hours < total_hours:
            limit = min(1500, total_hours - fetched_hours)
            klines = self.get_klines(symbol, interval, limit, end_time=end_time)

            if not klines:
                break

            all_klines = klines + all_klines
            end_time = klines[0].open_time - 1
            fetched_hours += len(klines)

            if len(klines) < limit:
                break

            time.sleep(0.1)  # Rate limiting

        df = pd.DataFrame([{
            "open_time": pd.to_datetime(k.open_time, unit="ms"),
            "open": k.open,
            "high": k.high,
            "low": k.low,
            "close": k.close,
            "volume": k.volume,
        } for k in all_klines])
        df.set_index("open_time", inplace=True)
        return df.sort_index()


def create_client_from_config(config: Dict) -> BinanceClient:
    """Create BinanceClient from config dict."""
    exchange_cfg = config.get("exchange", {})
    return BinanceClient(
        api_key=exchange_cfg.get("api_key"),
        api_secret=exchange_cfg.get("api_secret"),
        testnet=exchange_cfg.get("testnet", True)
    )