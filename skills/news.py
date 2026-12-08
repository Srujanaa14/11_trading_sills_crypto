"""
Crypto News Monitor for Futures Trading.
Adapted from day-trader-skill's trader-news.
Monitors crypto news, funding rates, Binance announcements for trading signals.
"""
import logging
import asyncio
import aiohttp
import time
from typing import List, Dict, Optional, Any, Set
from dataclasses import dataclass, field
from enum import Enum
from datetime import datetime, timezone, timedelta
from pathlib import Path
import json

logger = logging.getLogger(__name__)


class NewsSource(Enum):
    """News sources."""
    CRYPTOPANIC = "cryptopanic"
    COINDESK = "coindesk"
    BINANCE_ANNOUNCEMENTS = "binance_announcements"
    FUNDING_RATE = "funding_rate"
    OI_CHANGE = "oi_change"
    LIQUIDATION = "liquidation"


class NewsImpact(Enum):
    """Expected market impact."""
    HIGH = 3
    MEDIUM = 2
    LOW = 1
    NEUTRAL = 0


@dataclass
class NewsItem:
    """A news item with metadata."""
    id: str
    source: NewsSource
    title: str
    body: str
    url: str
    published_at: datetime
    symbols: List[str] = field(default_factory=list)
    impact: NewsImpact = NewsImpact.NEUTRAL
    sentiment: float = 0.0  # -1 (bearish) to 1 (bullish)
    metadata: Dict = field(default_factory=dict)

    def to_dict(self) -> Dict:
        return {
            "id": self.id,
            "source": self.source.value,
            "title": self.title,
            "body": self.body,
            "url": self.url,
            "published_at": self.published_at.isoformat(),
            "symbols": self.symbols,
            "impact": self.impact.name,
            "sentiment": self.sentiment,
            "metadata": self.metadata
        }


@dataclass
class FundingAlert:
    """Funding rate alert."""
    symbol: str
    funding_rate: float
    next_funding_time: datetime
    predicted_rate: Optional[float] = None
    alert_type: str = ""  # "high", "extreme", "flip"
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    def to_dict(self) -> Dict:
        return {
            "symbol": self.symbol,
            "funding_rate": self.funding_rate,
            "next_funding_time": self.next_funding_time.isoformat(),
            "predicted_rate": self.predicted_rate,
            "alert_type": self.alert_type,
            "timestamp": self.timestamp.isoformat()
        }


@dataclass
class NewsConfig:
    """Configuration for news monitor."""
    # API Keys (set via environment variables)
    cryptopanic_key: str = ""
    coindesk_key: str = ""

    # Polling intervals (seconds)
    news_poll_interval: int = 300      # 5 minutes
    funding_poll_interval: int = 60    # 1 minute
    announcements_poll_interval: int = 600  # 10 minutes

    # Filters
    min_impact: NewsImpact = NewsImpact.MEDIUM
    watched_symbols: List[str] = field(default_factory=list)
    excluded_keywords: List[str] = field(default_factory=list)

    # Funding rate thresholds
    funding_high_threshold: float = 0.001    # 0.1% = high
    funding_extreme_threshold: float = 0.003  # 0.3% = extreme
    funding_flip_threshold: float = 0.0001    # Sign change detection

    # OI change thresholds
    oi_change_threshold_pct: float = 0.1  # 10% change

    # Cache
    cache_ttl: int = 3600  # 1 hour
    max_news_history: int = 1000


class CryptoNewsMonitor:
    """
    Monitors crypto news sources for trading-relevant information.
    Sources: CryptoPanic, CoinDesk, Binance Announcements, Funding Rates, OI Changes.
    """

    def __init__(
        self,
        client,  # BinanceClient
        universe,  # SymbolUniverse
        config: Optional[NewsConfig] = None,
        cache=None  # DataCache
    ):
        self.client = client
        self.universe = universe
        self.config = config or NewsConfig()
        self.cache = cache

        # State
        self._news_history: List[NewsItem] = []
        self._funding_alerts: List[FundingAlert] = []
        self._last_news_poll = 0
        self._last_funding_poll = 0
        self._last_announcements_poll = 0
        self._previous_funding_rates: Dict[str, float] = {}
        self._previous_oi: Dict[str, float] = {}
        self._session: Optional[aiohttp.ClientSession] = None

        # Callbacks
        self._news_callbacks: List[callable] = []
        self._funding_callbacks: List[callable] = []
        self._announcement_callbacks: List[callable] = []

    async def __aenter__(self):
        self._session = aiohttp.ClientSession()
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        if self._session:
            await self._session.close()

    def add_news_callback(self, callback: callable):
        """Add callback for new news: callback(news_item)."""
        self._news_callbacks.append(callback)

    def add_funding_callback(self, callback: callable):
        """Add callback for funding alerts: callback(funding_alert)."""
        self._funding_callbacks.append(callback)

    def add_announcement_callback(self, callback: callable):
        """Add callback for Binance announcements: callback(news_item)."""
        self._announcement_callbacks.append(callback)

    # === News Fetching ===

    async def fetch_cryptopanic(self) -> List[NewsItem]:
        """Fetch news from CryptoPanic API."""
        if not self.config.cryptopanic_key:
            return []

        items = []
        try:
            url = "https://cryptopanic.com/api/v1/posts/"
            params = {
                "auth_token": self.config.cryptopanic_key,
                "filter": "hot",
                "public": "true"
            }

            async with self._session.get(url, params=params) as resp:
                if resp.status == 200:
                    data = await resp.json()
                    for post in data.get("results", [])[:50]:
                        # Extract symbols from post
                        symbols = []
                        for currency in post.get("currencies", []):
                            sym = currency.get("code", "") + "USDT"
                            if sym in self.universe.get_tradeable():
                                symbols.append(sym)

                        # Skip if no watched symbols (unless watching all)
                        if self.config.watched_symbols and not any(s in self.config.watched_symbols for s in symbols):
                            continue

                        # Check excluded keywords
                        title = post.get("title", "").lower()
                        if any(kw.lower() in title for kw in self.config.excluded_keywords):
                            continue

                        # Determine sentiment
                        sentiment = 0.0
                        if post.get("vote", {}).get("positive", 0) > post.get("vote", {}).get("negative", 0):
                            sentiment = 0.5
                        elif post.get("vote", {}).get("negative", 0) > post.get("vote", {}).get("positive", 0):
                            sentiment = -0.5

                        # Determine impact based on votes and source
                        votes = post.get("vote", {}).get("positive", 0) + post.get("vote", {}).get("negative", 0)
                        if votes > 100:
                            impact = NewsImpact.HIGH
                        elif votes > 20:
                            impact = NewsImpact.MEDIUM
                        else:
                            impact = NewsImpact.LOW

                        item = NewsItem(
                            id=f"cp_{post.get('id', '')}",
                            source=NewsSource.CRYPTOPANIC,
                            title=post.get("title", ""),
                            body=post.get("body", ""),
                            url=post.get("url", ""),
                            published_at=datetime.fromisoformat(post.get("published_at", "").replace("Z", "+00:00")),
                            symbols=symbols,
                            impact=impact,
                            sentiment=sentiment,
                            metadata={"votes": votes, "kind": post.get("kind", "")}
                        )
                        items.append(item)
        except Exception as e:
            logger.error(f"CryptoPanic fetch error: {e}")

        return items

    async def fetch_coindesk(self) -> List[NewsItem]:
        """Fetch news from CoinDesk API (RSS/JSON)."""
        items = []
        try:
            # CoinDesk RSS feed
            url = "https://www.coindesk.com/arc/outboundfeeds/rss/"
            async with self._session.get(url) as resp:
                if resp.status == 200:
                    text = await resp.text()
                    # Simple RSS parsing (in production, use feedparser)
                    # For now, skip detailed implementation
                    pass
        except Exception as e:
            logger.error(f"CoinDesk fetch error: {e}")

        return items

    async def fetch_binance_announcements(self) -> List[NewsItem]:
        """Fetch announcements from Binance API."""
        items = []
        try:
            # Binance announcements endpoint
            url = "https://www.binance.com/bapi/composite/v1/public/cms/article/catalog/list/query"
            params = {"catalogId": "48", "pageNo": 1, "pageSize": 20}

            async with self._session.get(url, params=params) as resp:
                if resp.status == 200:
                    data = await resp.json()
                    for article in data.get("data", {}).get("articles", []):
                        # Extract symbols from title
                        title = article.get("title", "")
                        symbols = []
                        for sym in self.universe.get_tradeable():
                            base = sym.replace("USDT", "")
                            if base in title.upper():
                                symbols.append(sym)

                        if not symbols:
                            continue

                        item = NewsItem(
                            id=f"binance_{article.get('id', '')}",
                            source=NewsSource.BINANCE_ANNOUNCEMENTS,
                            title=title,
                            body=article.get("summary", ""),
                            url=f"https://www.binance.com/en/support/announcement/{article.get('id', '')}",
                            published_at=datetime.fromtimestamp(article.get("releaseDate", 0) / 1000, tz=timezone.utc),
                            symbols=symbols,
                            impact=NewsImpact.HIGH,  # Binance announcements are high impact
                            sentiment=0.0,  # Neutral by default
                            metadata={"catalog": "new_listings" if "list" in title.lower() else "general"}
                        )
                        items.append(item)
        except Exception as e:
            logger.error(f"Binance announcements fetch error: {e}")

        return items

    # === Funding Rate Monitoring ===

    async def check_funding_rates(self) -> List[FundingAlert]:
        """Check funding rates for all tradeable symbols."""
        alerts = []
        tradeable = self.universe.get_tradeable()

        for symbol in tradeable:
            try:
                premium = self.client.get_premium_index(symbol)
                funding_rate = float(premium.get("lastFundingRate", 0))
                next_funding = int(premium.get("nextFundingTime", 0))
                next_funding_time = datetime.fromtimestamp(next_funding / 1000, tz=timezone.utc)

                prev_rate = self._previous_funding_rates.get(symbol, 0)
                self._previous_funding_rates[symbol] = funding_rate

                # Check for extreme funding
                if abs(funding_rate) >= self.config.funding_extreme_threshold:
                    alerts.append(FundingAlert(
                        symbol=symbol,
                        funding_rate=funding_rate,
                        next_funding_time=next_funding_time,
                        alert_type="extreme"
                    ))
                elif abs(funding_rate) >= self.config.funding_high_threshold:
                    alerts.append(FundingAlert(
                        symbol=symbol,
                        funding_rate=funding_rate,
                        next_funding_time=next_funding_time,
                        alert_type="high"
                    ))

                # Check for funding rate flip
                if prev_rate != 0 and funding_rate != 0:
                    if (prev_rate > 0 and funding_rate < 0) or (prev_rate < 0 and funding_rate > 0):
                        alerts.append(FundingAlert(
                            symbol=symbol,
                            funding_rate=funding_rate,
                            next_funding_time=next_funding_time,
                            predicted_rate=funding_rate,
                            alert_type="flip"
                        ))

            except Exception as e:
                logger.debug(f"Funding check error for {symbol}: {e}")

        return alerts

    # === OI Change Monitoring ===

    async def check_oi_changes(self) -> List[NewsItem]:
        """Check for significant open interest changes."""
        items = []
        tradeable = self.universe.get_tradeable()

        for symbol in tradeable:
            try:
                oi = self.client.get_open_interest(symbol)
                current_oi = oi.open_interest
                prev_oi = self._previous_oi.get(symbol, current_oi)

                if prev_oi > 0:
                    change_pct = (current_oi - prev_oi) / prev_oi
                    if abs(change_pct) >= self.config.oi_change_threshold_pct:
                        items.append(NewsItem(
                            id=f"oi_{symbol}_{int(time.time())}",
                            source=NewsSource.OI_CHANGE,
                            title=f"OI Change: {symbol} {change_pct:+.1%}",
                            body=f"Open interest changed from {prev_oi:,.0f} to {current_oi:,.0f} ({change_pct:+.1%})",
                            url="",
                            published_at=datetime.now(timezone.utc),
                            symbols=[symbol],
                            impact=NewsImpact.HIGH if abs(change_pct) > 0.2 else NewsImpact.MEDIUM,
                            sentiment=change_pct,  # Positive OI change = bullish bias
                            metadata={"prev_oi": prev_oi, "current_oi": current_oi, "change_pct": change_pct}
                        ))

                self._previous_oi[symbol] = current_oi

            except Exception as e:
                logger.debug(f"OI check error for {symbol}: {e}")

        return items

    # === Main Polling Loop ===

    async def poll_once(self) -> Dict[str, List]:
        """Single polling cycle for all sources."""
        results = {
            "news": [],
            "funding_alerts": [],
            "oi_changes": [],
            "announcements": []
        }

        now = time.time()

        # News polling
        if now - self._last_news_poll >= self.config.news_poll_interval:
            self._last_news_poll = now

            # Fetch from all news sources
            cp_news = await self.fetch_cryptopanic()
            cd_news = await self.fetch_coindesk()
            bn_news = await self.fetch_binance_announcements()

            all_news = cp_news + cd_news + bn_news

            # Filter by impact
            filtered_news = [
                n for n in all_news
                if n.impact.value >= self.config.min_impact.value
            ]

            # Add to history
            self._news_history.extend(filtered_news)
            if len(self._news_history) > self.config.max_news_history:
                self._news_history = self._news_history[-self.config.max_news_history:]

            results["news"] = filtered_news
            results["announcements"] = bn_news

            # Trigger callbacks
            for item in filtered_news:
                for cb in self._news_callbacks:
                    try:
                        cb(item)
                    except Exception as e:
                        logger.error(f"News callback error: {e}")

            for item in bn_news:
                for cb in self._announcement_callbacks:
                    try:
                        cb(item)
                    except Exception as e:
                        logger.error(f"Announcement callback error: {e}")

        # Funding rate polling
        if now - self._last_funding_poll >= self.config.funding_poll_interval:
            self._last_funding_poll = now
            funding_alerts = await self.check_funding_rates()

            self._funding_alerts.extend(funding_alerts)
            if len(self._funding_alerts) > self.config.max_news_history:
                self._funding_alerts = self._funding_alerts[-self.config.max_news_history:]

            results["funding_alerts"] = funding_alerts

            for alert in funding_alerts:
                for cb in self._funding_callbacks:
                    try:
                        cb(alert)
                    except Exception as e:
                        logger.error(f"Funding callback error: {e}")

        # OI polling (same interval as funding)
        oi_changes = await self.check_oi_changes()
        results["oi_changes"] = oi_changes

        for item in oi_changes:
            for cb in self._news_callbacks:
                try:
                    cb(item)
                except Exception as e:
                    logger.error(f"OI callback error: {e}")

        return results

    async def run_forever(self, poll_interval: int = 60):
        """Run polling loop forever."""
        while True:
            try:
                await self.poll_once()
            except Exception as e:
                logger.error(f"Poll cycle error: {e}")
            await asyncio.sleep(poll_interval)

    # === Query Methods ===

    def get_recent_news(self, hours: int = 24, symbols: Optional[List[str]] = None) -> List[NewsItem]:
        """Get recent news items."""
        cutoff = datetime.now(timezone.utc) - timedelta(hours=hours)
        items = [n for n in self._news_history if n.published_at >= cutoff]

        if symbols:
            items = [n for n in items if any(s in n.symbols for s in symbols)]

        return sorted(items, key=lambda x: x.published_at, reverse=True)

    def get_funding_alerts(self, hours: int = 24, symbols: Optional[List[str]] = None) -> List[FundingAlert]:
        """Get recent funding alerts."""
        cutoff = datetime.now(timezone.utc) - timedelta(hours=hours)
        items = [a for a in self._funding_alerts if a.timestamp >= cutoff]

        if symbols:
            items = [a for a in items if a.symbol in symbols]

        return sorted(items, key=lambda x: x.timestamp, reverse=True)

    def get_news_for_symbol(self, symbol: str, hours: int = 24) -> List[NewsItem]:
        """Get news relevant to a specific symbol."""
        return self.get_recent_news(hours, [symbol])

    def get_sentiment_summary(self, symbol: str, hours: int = 24) -> Dict:
        """Get sentiment summary for a symbol."""
        news = self.get_news_for_symbol(symbol, hours)

        if not news:
            return {"symbol": symbol, "news_count": 0, "avg_sentiment": 0, "impact_distribution": {}}

        sentiments = [n.sentiment for n in news]
        impacts = {}
        for n in news:
            impacts[n.impact.name] = impacts.get(n.impact.name, 0) + 1

        return {
            "symbol": symbol,
            "news_count": len(news),
            "avg_sentiment": sum(sentiments) / len(sentiments),
            "max_sentiment": max(sentiments),
            "min_sentiment": min(sentiments),
            "impact_distribution": impacts,
            "latest_news": news[0].to_dict() if news else None
        }

    def get_all_sentiment(self, hours: int = 24) -> Dict[str, Dict]:
        """Get sentiment for all tradeable symbols."""
        tradeable = self.universe.get_tradeable()
        return {sym: self.get_sentiment_summary(sym, hours) for sym in tradeable}


def create_news_monitor_from_config(
    client,
    universe,
    cache,
    config: Dict
) -> CryptoNewsMonitor:
    """Factory function to create news monitor from config."""
    news_cfg = config.get("news", {})
    cfg = NewsConfig(
        cryptopanic_key=news_cfg.get("cryptopanic_key", ""),
        coindesk_key=news_cfg.get("coindesk_key", ""),
        news_poll_interval=news_cfg.get("news_poll_interval", 300),
        funding_poll_interval=news_cfg.get("funding_poll_interval", 60),
        announcements_poll_interval=news_cfg.get("announcements_poll_interval", 600),
        min_impact=NewsImpact[news_cfg.get("min_impact", "MEDIUM")],
        watched_symbols=news_cfg.get("watched_symbols", []),
        excluded_keywords=news_cfg.get("excluded_keywords", []),
        funding_high_threshold=news_cfg.get("funding_high_threshold", 0.001),
        funding_extreme_threshold=news_cfg.get("funding_extreme_threshold", 0.003),
        funding_flip_threshold=news_cfg.get("funding_flip_threshold", 0.0001),
        oi_change_threshold_pct=news_cfg.get("oi_change_threshold_pct", 0.1),
        cache_ttl=news_cfg.get("cache_ttl", 3600),
        max_news_history=news_cfg.get("max_news_history", 1000)
    )
    return CryptoNewsMonitor(client, universe, cfg, cache)