"""
Symbol universe management for Binance USDT-M futures.
Auto-discovers liquid pairs and maintains metadata.
"""
import json
import time
import logging
from typing import List, Dict, Optional, Set
from dataclasses import dataclass, asdict
from pathlib import Path
import pandas as pd
from .binance import BinanceClient, Ticker24h

logger = logging.getLogger(__name__)


@dataclass
class SymbolInfo:
    """Complete symbol metadata."""
    symbol: str
    base_asset: str
    quote_asset: str
    status: str
    price_precision: int
    quantity_precision: int
    min_qty: float
    max_qty: float
    step_size: float
    min_notional: float
    leverage_brackets: List[Dict]
    maker_fee: float
    taker_fee: float
    # Runtime data
    volume_24h: float = 0.0
    quote_volume_24h: float = 0.0
    price_change_pct: float = 0.0
    last_price: float = 0.0
    bid_price: float = 0.0
    ask_price: float = 0.0
    funding_rate: float = 0.0
    open_interest: float = 0.0
    updated_at: float = 0.0


class SymbolUniverse:
    """
    Manages the universe of tradeable USDT-M futures pairs.
    Auto-discovers symbols by volume/liquidity filters.
    """

    def __init__(
        self,
        client: BinanceClient,
        config: Dict,
        cache_dir: Optional[str] = None
    ):
        self.client = client
        self.config = config
        self.universe_cfg = config.get("universe", {})
        self.cache_dir = Path(cache_dir) if cache_dir else Path("trader")
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.cache_file = self.cache_dir / "universe.json"

        self.symbols: Dict[str, SymbolInfo] = {}
        self.tradeable: List[str] = []
        self._last_refresh = 0

    def refresh(self, force: bool = False) -> List[str]:
        """
        Refresh universe from exchange.

        Args:
            force: Force refresh even if cache is fresh

        Returns:
            List of tradeable symbols
        """
        auto_refresh_hours = self.universe_cfg.get("auto_refresh_hours", 24)
        if not force and time.time() - self._last_refresh < auto_refresh_hours * 3600:
            return self.tradeable

        logger.info("Refreshing symbol universe...")

        # Get exchange info for contract specs
        exchange_info = self.client.get_exchange_info()
        symbol_specs = {s["symbol"]: s for s in exchange_info.get("symbols", [])}

        # Get 24h tickers for volume filtering
        tickers = self.client.get_all_tickers_24h()
        ticker_map = {t.symbol: t for t in tickers}

        # Filter criteria
        quote = self.universe_cfg.get("quote", "USDT")
        min_volume = self.universe_cfg.get("min_24h_volume_usd", 0)  # 0 = no filter
        max_pairs = self.universe_cfg.get("max_pairs", 0)  # 0 = no limit
        include_settling = self.universe_cfg.get("include_settling", False)

        # Build candidate list
        candidates = []
        for ticker in tickers:
            if not ticker.symbol.endswith(quote):
                continue
            if ticker.symbol not in symbol_specs:
                continue
            if min_volume > 0 and ticker.quote_volume < min_volume:
                continue

            spec = symbol_specs[ticker.symbol]
            if spec.get("status") != "TRADING":
                continue
            if spec.get("contractType") != "PERPETUAL":
                continue
            if not include_settling and spec.get("settlePlanOn", 0) > 0:
                continue

            candidates.append((ticker.quote_volume, ticker.symbol))

        # Sort by volume
        candidates.sort(reverse=True)
        # Take top N, or all if max_pairs == 0
        selected = [sym for _, sym in candidates] if max_pairs == 0 else [sym for _, sym in candidates[:max_pairs]]

        # Build symbol info
        self.symbols = {}
        for symbol in selected:
            spec = symbol_specs[symbol]
            ticker = ticker_map[symbol]

            # Get funding rate
            funding_rate = 0.0
            try:
                premium = self.client.get_premium_index(symbol)
                funding_rate = float(premium.get("lastFundingRate", 0))
            except Exception:
                pass

            # Get open interest
            open_interest = 0.0
            try:
                oi = self.client.get_open_interest(symbol)
                open_interest = oi.open_interest
            except Exception:
                pass

            # Parse filters
            price_precision = spec.get("pricePrecision", 2)
            qty_precision = spec.get("quantityPrecision", 3)
            min_qty = 0.0
            max_qty = 0.0
            step_size = 0.0
            min_notional = 0.0

            for f in spec.get("filters", []):
                if f["filterType"] == "LOT_SIZE":
                    min_qty = float(f["minQty"])
                    max_qty = float(f["maxQty"])
                    step_size = float(f["stepSize"])
                elif f["filterType"] == "MIN_NOTIONAL":
                    min_notional = float(f["notional"])

            # Get leverage brackets
            leverage_brackets = []
            if getattr(self.client, "api_key", None):
                try:
                    lev_data = self.client._request("GET", "/fapi/v1/leverageBracket", {"symbol": symbol})
                    leverage_brackets = lev_data
                except Exception:
                    pass

            info = SymbolInfo(
                symbol=symbol,
                base_asset=spec["baseAsset"],
                quote_asset=spec["quoteAsset"],
                status=spec["status"],
                price_precision=price_precision,
                quantity_precision=qty_precision,
                min_qty=min_qty,
                max_qty=max_qty,
                step_size=step_size,
                min_notional=min_notional,
                leverage_brackets=leverage_brackets,
                maker_fee=0.0002,  # Default, can be fetched from account
                taker_fee=0.0005,
                volume_24h=ticker.volume,
                quote_volume_24h=ticker.quote_volume,
                price_change_pct=ticker.price_change_percent,
                last_price=ticker.last_price,
                bid_price=getattr(ticker, "bid_price", 0.0),
                ask_price=getattr(ticker, "ask_price", 0.0),
                funding_rate=funding_rate,
                open_interest=open_interest,
                updated_at=time.time()
            )
            self.symbols[symbol] = info

        self.tradeable = selected
        self._last_refresh = time.time()

        # Save to cache
        self._save_cache()

        logger.info(f"Universe refreshed: {len(self.tradeable)} tradeable pairs")
        return self.tradeable

    def load_cache(self) -> bool:
        """Load universe from cache file."""
        if not self.cache_file.exists():
            return False

        try:
            with open(self.cache_file, "r") as f:
                data = json.load(f)

            self.tradeable = data.get("tradeable", [])
            self._last_refresh = data.get("last_refresh", 0)

            for sym, info in data.get("symbols", {}).items():
                self.symbols[sym] = SymbolInfo(**info)

            logger.info(f"Loaded universe from cache: {len(self.tradeable)} pairs")
            return True
        except Exception as e:
            logger.warning(f"Failed to load cache: {e}")
            return False

    def _save_cache(self):
        """Save universe to cache file."""
        try:
            data = {
                "tradeable": self.tradeable,
                "last_refresh": self._last_refresh,
                "symbols": {s: asdict(info) for s, info in self.symbols.items()}
            }
            with open(self.cache_file, "w") as f:
                json.dump(data, f, indent=2)
        except Exception as e:
            logger.error(f"Failed to save cache: {e}")

    def get_info(self, symbol: str) -> Optional[SymbolInfo]:
        """Get symbol info."""
        return self.symbols.get(symbol)

    def get_tradeable(self) -> List[str]:
        """Get list of tradeable symbols."""
        if not self.tradeable:
            self.refresh()
        return self.tradeable

    def update_runtime_data(self, symbols: Optional[List[str]] = None):
        """Update runtime data (price, volume, funding) for symbols."""
        targets = symbols or self.tradeable

        # Batch fetch tickers
        all_tickers = self.client.get_all_tickers_24h()
        ticker_map = {t.symbol: t for t in all_tickers}

        for symbol in targets:
            if symbol not in self.symbols:
                continue

            info = self.symbols[symbol]

            # Update from ticker
            if symbol in ticker_map:
                t = ticker_map[symbol]
                info.volume_24h = t.volume
                info.quote_volume_24h = t.quote_volume
                info.price_change_pct = t.price_change_percent
                info.last_price = t.last_price

            # Update funding rate
            try:
                premium = self.client.get_premium_index(symbol)
                info.funding_rate = float(premium.get("lastFundingRate", 0))
            except Exception:
                pass

            # Update open interest
            try:
                oi = self.client.get_open_interest(symbol)
                info.open_interest = oi.open_interest
            except Exception:
                pass

            info.updated_at = time.time()

    def filter_by_regime(self, regime: str) -> List[str]:
        """
        Filter tradeable symbols by regime suitability.

        Args:
            regime: "RANGE" or "TREND"
        """
        # For now return all tradeable; could add regime-specific filtering
        return self.tradeable

    def get_top_by_volume(self, n: int = 10) -> List[str]:
        """Get top N symbols by 24h quote volume."""
        sorted_symbols = sorted(
            self.tradeable,
            key=lambda s: self.symbols.get(s, SymbolInfo(symbol=s)).quote_volume_24h,
            reverse=True
        )
        return sorted_symbols[:n]

    def get_top_by_volatility(self, n: int = 10) -> List[str]:
        """Get top N symbols by 24h price change magnitude."""
        sorted_symbols = sorted(
            self.tradeable,
            key=lambda s: abs(self.symbols.get(s, SymbolInfo(symbol=s)).price_change_pct),
            reverse=True
        )
        return sorted_symbols[:n]


def create_universe_from_config(client: BinanceClient, config: Dict, cache_dir: str = None) -> SymbolUniverse:
    """Factory function to create SymbolUniverse from config."""
    universe = SymbolUniverse(client, config, cache_dir)
    universe.load_cache()
    universe.refresh()
    return universe