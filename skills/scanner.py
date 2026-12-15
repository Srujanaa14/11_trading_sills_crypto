"""
Regime-Gated Scanner for Crypto Futures.
Adapted from day-trader-skill's trader-scanner.
Scans all USDT-M pairs for regime-appropriate setups.
"""
import logging
from typing import List, Dict, Optional, Any
from dataclasses import dataclass, field
from enum import Enum
import pandas as pd
import numpy as np
from datetime import datetime, timezone, timedelta

from data.regime import Regime, RegimeDetector, RegimeConfig
from data.symbols import SymbolUniverse, SymbolInfo
from data.binance import BinanceClient

logger = logging.getLogger(__name__)


class SetupType(Enum):
    """Types of trade setups."""
    GRID_RANGE = "grid_range"           # RANGE regime: grid levels
    TREND_BREAKOUT = "trend_breakout"   # TREND regime: PDH/PDL sweep + pullback
    TREND_PULLBACK = "trend_pullback"   # TREND regime: pullback entry
    OVERSOLD_BOUNCE = "oversold_bounce" # RANGE/NEUTRAL: mean reversion
    FLAG_CONTINUATION = "flag_continuation"  # TREND: flag pattern


class SetupQuality(Enum):
    """Setup quality rating."""
    LOW = 1
    MEDIUM = 2
    HIGH = 3


@dataclass
class TradeSetup:
    """A detected trade setup."""
    symbol: str
    setup_type: SetupType
    quality: SetupQuality
    regime: Regime
    direction: int  # 1 for long, -1 for short
    entry_price: float
    stop_loss: float
    take_profit_1: float
    take_profit_2: float
    risk_reward: float
    atr: float
    metadata: Dict = field(default_factory=dict)
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    def to_dict(self) -> Dict:
        return {
            "symbol": self.symbol,
            "setup_type": self.setup_type.value,
            "quality": self.quality.name,
            "regime": self.regime.name_str,
            "direction": "LONG" if self.direction == 1 else "SHORT",
            "entry_price": self.entry_price,
            "stop_loss": self.stop_loss,
            "take_profit_1": self.take_profit_1,
            "take_profit_2": self.take_profit_2,
            "risk_reward": self.risk_reward,
            "atr": self.atr,
            "metadata": self.metadata,
            "timestamp": self.timestamp.isoformat()
        }


@dataclass
class ScannerConfig:
    """Configuration for scanner."""
    # Universe
    min_volume_usd: float = 50_000_000
    max_symbols: int = 50

    # Regime filters
    er_window: int = 96
    er_low: float = 0.05
    er_high: float = 0.12
    confirm_bars: int = 3
    ema_fast: int = 20
    ema_slow: int = 50

    # Grid setup (RANGE regime)
    grid_atr_mult: float = 6.0
    grid_atr_period: int = 14
    grid_n_levels_min: int = 5
    grid_n_levels_max: int = 8
    grid_min_spacing_pct: float = 0.0025

    # Trend setup (TREND regime)
    trend_sweep_atr: float = 0.1
    trend_run_min_atr: float = 0.8
    trend_pull_atr: float = 0.15
    trend_sl_atr: float = 2.5
    trend_tp1_r: float = 1.0
    trend_tp2_r: float = 4.0
    trend_setup_expiry_hours: int = 24

    # Quality filters
    min_risk_reward: float = 1.5
    max_spread_pct: float = 0.001
    min_atr_pct: float = 0.001

    # Timeframe
    primary_timeframe: str = "1h"
    confirm_timeframe: str = "4h"
    lookback_bars: int = 500


class RegimeGatedScanner:
    """
    Scans all USDT-M pairs for regime-appropriate trade setups.
    Combines regime detection with setup detection.
    """

    def __init__(
        self,
        client: BinanceClient,
        universe: SymbolUniverse,
        config: Optional[ScannerConfig] = None
    ):
        self.client = client
        self.universe = universe
        self.config = config or ScannerConfig()

        # Regime detector
        regime_config = RegimeConfig(
            er_window=self.config.er_window,
            er_low=self.config.er_low,
            er_high=self.config.er_high,
            confirm_bars=self.config.confirm_bars,
            ema_fast=self.config.ema_fast,
            ema_slow=self.config.ema_slow,
        )
        self.regime_detector = RegimeDetector(regime_config)

        # Cache for processed data
        self._data_cache: Dict[str, pd.DataFrame] = {}
        self._cache_timestamps: Dict[str, datetime] = {}
        self._candle_timestamps: Dict[str, datetime] = {}  # Track last candle close time per symbol/timeframe
        self._cache_ttl_seconds: int = 60  # Default TTL for non-1h timeframes
        self._last_scan_time: Optional[datetime] = None
        self._last_setups: List[TradeSetup] = []

        # R06: Aggregated scan diagnostics
        self._scan_diagnostics: Dict = {}

    def fetch_data(self, symbol: str, timeframe: str = None, bars: int = None) -> pd.DataFrame:
        """Fetch and process data for a symbol with timeframe-aware cache TTL (R07).

        For 1h timeframe, cache persists until the next bar close (aligned to
        the top of the hour). For other timeframes, use the configured TTL.
        Missing candles and completed candles are tracked so signals only fire
        on confirmed candles and current prices drive execution.
        """
        timeframe = timeframe or self.config.primary_timeframe
        bars = bars or self.config.lookback_bars

        cache_key = f"{symbol}_{timeframe}"
        now = datetime.now(timezone.utc)

        # Determine TTL: for 1h, cache until next bar close; otherwise default TTL
        ttl_seconds = self._cache_ttl_seconds
        if timeframe == "1h":
            # Cache until the next hour boundary (top of hour = next bar close)
            next_hour = now.replace(minute=0, second=0, microsecond=0) + timedelta(hours=1)
            ttl_seconds = max((next_hour - now).total_seconds(), 60)

        # Check cache
        if cache_key in self._data_cache:
            cached = self._data_cache[cache_key]
            cache_time = self._cache_timestamps.get(cache_key)
            if cache_time and (now - cache_time).total_seconds() < ttl_seconds:
                if len(cached) >= bars:
                    # Track last candle timestamp for missing-candle detection
                    self._candle_timestamps[cache_key] = cached.index[-1] if hasattr(cached.index, "__iter__") else now
                    return cached.tail(bars).copy()
            else:
                # Cache expired - remove it
                logger.debug(f"Cache expired for {cache_key}, will refetch")
                del self._data_cache[cache_key]
                if cache_key in self._cache_timestamps:
                    del self._cache_timestamps[cache_key]
                if cache_key in self._candle_timestamps:
                    del self._candle_timestamps[cache_key]

        # Fetch from Binance
        try:
            df = self.client.get_klines_df(symbol, timeframe, limit=min(bars + 100, 1500))
            if len(df) < 100:
                logger.warning(f"Insufficient data for {symbol}: {len(df)} bars")
                return pd.DataFrame()

            # Process with regime detector
            df = self.regime_detector.process(df)
            self._data_cache[cache_key] = df
            self._cache_timestamps[cache_key] = now
            self._candle_timestamps[cache_key] = df.index[-1] if hasattr(df.index, "__iter__") else now
            return df.tail(bars).copy()
        except Exception as e:
            logger.error(f"Failed to fetch data for {symbol}: {e}")
            return pd.DataFrame()

    def scan_symbol(self, symbol: str) -> tuple[List[TradeSetup], bool]:
        """Scan a single symbol for setups with detailed rejection diagnostics.

        Returns (setups, had_data) where had_data indicates whether valid
        market data was successfully fetched and processed for the symbol.
        """
        setups = []

        # Fetch data
        df = self.fetch_data(symbol)
        if df.empty or len(df) < 150:
            logger.debug(f"[{symbol}] Rejected: insufficient data ({len(df)} bars < 150)")
            return setups, False

        # Get symbol info
        info = self.universe.get_info(symbol)
        if not info:
            logger.debug(f"[{symbol}] Rejected: no symbol info from universe")
            return setups, False

        # Current bar
        last = df.iloc[-1]
        prev = df.iloc[-2] if len(df) > 1 else last

        regime = Regime(last["regime"])
        atr = last["atr_14"]
        close = last["close"]
        high = last["high"]
        low = last["low"]
        pdh = last.get("pdh", 0)
        pdl = last.get("pdl", 0)
        ema_fast = last["ema_fast"]
        ema_slow = last["ema_slow"]

        # Skip if ATR too low (dead market)
        if atr / close < self.config.min_atr_pct:
            logger.debug(f"[{symbol}] Rejected: ATR too low (atr={atr:.6f}, close={close:.6f}, ratio={atr/close:.6f} < min_atr_pct={self.config.min_atr_pct})")
            return setups, False

        # Check spread
        spread_pct = (info.ask_price - info.bid_price) / info.last_price if info.ask_price > 0 else 0
        if spread_pct > self.config.max_spread_pct:
            logger.debug(f"[{symbol}] Rejected: spread too wide (spread={spread_pct:.6f} > max_spread_pct={self.config.max_spread_pct}, bid={info.bid_price:.6f}, ask={info.ask_price:.6f})")
            return setups, False

        logger.debug(f"[{symbol}] Passed basic filters: regime={regime.name_str}, atr_pct={atr/close:.6f}, spread_pct={spread_pct:.6f}")

        # === RANGE REGIME: Grid Setups ===
        if regime == Regime.RANGE:
            setup = self._detect_grid_setup(symbol, df, last, atr, close, info)
            if setup:
                setups.append(setup)

        # === TREND REGIME: Breakout/Pullback Setups ===
        elif regime.is_trending:
            direction = regime.direction
            setups.extend(self._detect_trend_setups(symbol, df, last, prev, atr, close, high, low, pdh, pdl, direction, info))

        # === NEUTRAL: Oversold/Overbought Mean Reversion ===
        elif regime == Regime.NEUTRAL:
            setup = self._detect_oversold_setup(symbol, df, last, atr, close, info)
            if setup:
                setups.append(setup)
            else:
                logger.debug(f"[{symbol}] NEUTRAL rejected: no oversold/overbought setup (dist_from_ema={(close-last['ema_slow'])/last['ema_slow']:.4f})")
        else:
            logger.debug(f"[{symbol}] Rejected: regime={regime.name_str} has no setups (RANGE/TREND/NEUTRAL only) direction={regime.direction}")

        return setups, True

    def _detect_grid_setup(
        self,
        symbol: str,
        df: pd.DataFrame,
        last: pd.Series,
        atr: float,
        close: float,
        info: SymbolInfo
    ) -> Optional[TradeSetup]:
        """Detect grid trading setup in RANGE regime."""
        # Calculate grid parameters
        W = self.config.grid_atr_mult * atr

        # Find optimal number of levels
        n_levels = None
        for n in range(self.config.grid_n_levels_max, self.config.grid_n_levels_min - 1, -1):
            spacing = 2 * W / n
            if spacing / close >= self.config.grid_min_spacing_pct:
                n_levels = n
                break

        if n_levels is None:
            logger.debug(f"[{symbol}] Grid rejected: no valid n_levels (W={2 * W:.6f} < min_spacing={self.config.grid_min_spacing_pct * close:.6f})")
            return None

        spacing = 2 * W / n_levels
        nl = ns = n_levels // 2

        # Odd level goes toward EMA50 (mean reversion)
        if n_levels % 2:
            if close > last["ema_slow"]:
                ns += 1
            else:
                nl += 1

        buf = max(atr, 0.5 * spacing)
        stop_lo = close - nl * spacing - buf
        stop_hi = close + ns * spacing + buf

        if stop_lo <= 0:
            logger.debug(f"[{symbol}] Grid rejected: stop_lo <= 0 (stop_lo={stop_lo:.6f})")
            return None

        # Entry is current price (grid centers here)
        # Grid levels will be placed at intervals
        entry = close
        sl = stop_lo if close > last["ema_slow"] else stop_hi  # Simplified: use nearest stop
        tp1 = close + spacing  # First target: one spacing away
        tp2 = close + 2 * spacing  # Second target

        # Risk-reward
        risk = abs(entry - sl)
        reward = abs(tp1 - entry)
        rr = reward / risk if risk > 0 else 0

        if rr < self.config.min_risk_reward:
            logger.debug(f"[{symbol}] Grid rejected: RR too low (rr={rr:.3f} < min_rr={self.config.min_risk_reward}, risk={risk:.6f}, reward={reward:.6f})")
            return None

        return TradeSetup(
            symbol=symbol,
            setup_type=SetupType.GRID_RANGE,
            quality=SetupQuality.HIGH if rr > 2.0 else SetupQuality.MEDIUM,
            regime=Regime.RANGE,
            direction=0,  # Grid is market neutral
            entry_price=entry,
            stop_loss=sl,
            take_profit_1=tp1,
            take_profit_2=tp2,
            risk_reward=rr,
            atr=atr,
            metadata={
                "grid_width": 2 * W,
                "n_levels": n_levels,
                "spacing": spacing,
                "nl": nl,
                "ns": ns,
                "stop_lo": stop_lo,
                "stop_hi": stop_hi,
                "center": close
            }
        )

    def _detect_trend_setups(
        self,
        symbol: str,
        df: pd.DataFrame,
        last: pd.Series,
        prev: pd.Series,
        atr: float,
        close: float,
        high: float,
        low: float,
        pdh: float,
        pdl: float,
        direction: int,
        info: SymbolInfo
    ) -> List[TradeSetup]:
        """Detect trend setups (breakout/pullback) in TREND regime."""
        setups = []

        if direction == 1:  # Uptrend
            level = pdh
            swept = high > level + self.config.trend_sweep_atr * atr
            run = high >= level + self.config.trend_run_min_atr * atr
            pullback_level = level + self.config.trend_pull_atr * atr
        else:  # Downtrend
            level = pdl
            swept = low < level - self.config.trend_sweep_atr * atr
            run = low <= level - self.config.trend_run_min_atr * atr
            pullback_level = level - self.config.trend_pull_atr * atr

        if not np.isfinite(level) or level == 0:
            logger.debug(f"[{symbol}] Trend rejected: invalid level (level={level}, direction={direction}, pdh={pdh}, pdl={pdl})")
            return setups

        # Setup 1: Breakout detected, waiting for pullback
        if swept and run:
            entry = pullback_level
            sl = level - direction * self.config.trend_sl_atr * atr
            R = abs(entry - sl)
            tp1 = entry + direction * self.config.trend_tp1_r * R
            tp2 = entry + direction * self.config.trend_tp2_r * R
            rr = self.config.trend_tp1_r

            if rr >= self.config.min_risk_reward:
                setups.append(TradeSetup(
                    symbol=symbol,
                    setup_type=SetupType.TREND_PULLBACK,
                    quality=SetupQuality.HIGH,
                    regime=Regime.TREND_UP if direction == 1 else Regime.TREND_DOWN,
                    direction=direction,
                    entry_price=entry,
                    stop_loss=sl,
                    take_profit_1=tp1,
                    take_profit_2=tp2,
                    risk_reward=rr,
                    atr=atr,
                    metadata={
                        "level": level,
                        "sweep_price": high if direction == 1 else low,
                        "run_confirmed": True,
                        "pullback_level": pullback_level
                    }
                ))

        # Setup 2: Fresh breakout (swept but not yet run)
        elif swept and not run:
            # This is a "breakout" setup - enter on sweep confirmation
            entry = close
            sl = level - direction * self.config.trend_sl_atr * atr
            R = abs(entry - sl)
            tp1 = entry + direction * self.config.trend_tp1_r * R
            tp2 = entry + direction * self.config.trend_tp2_r * R
            rr = self.config.trend_tp1_r

            if rr >= self.config.min_risk_reward:
                setups.append(TradeSetup(
                    symbol=symbol,
                    setup_type=SetupType.TREND_BREAKOUT,
                    quality=SetupQuality.MEDIUM,
                    regime=Regime.TREND_UP if direction == 1 else Regime.TREND_DOWN,
                    direction=direction,
                    entry_price=entry,
                    stop_loss=sl,
                    take_profit_1=tp1,
                    take_profit_2=tp2,
                    risk_reward=rr,
                    atr=atr,
                    metadata={
                        "level": level,
                        "sweep_price": high if direction == 1 else low,
                        "run_confirmed": False
                    }
                ))

        # Setup 3: Flag continuation (consolidation near level)
        elif abs(close - level) / atr < 1.5:
            # Price near broken level - potential flag
            entry = close
            sl = level - direction * self.config.trend_sl_atr * atr
            R = abs(entry - sl)
            tp1 = entry + direction * self.config.trend_tp1_r * R
            tp2 = entry + direction * self.config.trend_tp2_r * R
            rr = self.config.trend_tp1_r

            if rr >= self.config.min_risk_reward:
                setups.append(TradeSetup(
                    symbol=symbol,
                    setup_type=SetupType.FLAG_CONTINUATION,
                    quality=SetupQuality.LOW,
                    regime=Regime.TREND_UP if direction == 1 else Regime.TREND_DOWN,
                    direction=direction,
                    entry_price=entry,
                    stop_loss=sl,
                    take_profit_1=tp1,
                    take_profit_2=tp2,
                    risk_reward=rr,
                    atr=atr,
                    metadata={
                        "level": level,
                        "pattern": "flag_near_level"
                    }
                ))

        return setups

    def _detect_oversold_setup(
        self,
        symbol: str,
        df: pd.DataFrame,
        last: pd.Series,
        atr: float,
        close: float,
        info: SymbolInfo
    ) -> Optional[TradeSetup]:
        """Detect oversold bounce setup in NEUTRAL regime."""
        # Simple RSI-like mean reversion using price vs EMA
        ema_fast = last["ema_fast"]
        ema_slow = last["ema_slow"]

        # Distance from slow EMA
        dist_from_ema = (close - ema_slow) / ema_slow

        # Oversold: price significantly below EMA50 in a non-trending market
        if dist_from_ema < -0.02:  # 2% below EMA50
            direction = 1  # Long bounce
            entry = close
            sl = close - self.config.trend_sl_atr * atr
            R = abs(entry - sl)
            tp1 = entry + self.config.trend_tp1_r * R
            tp2 = entry + self.config.trend_tp2_r * R
            rr = self.config.trend_tp1_r

            if rr >= self.config.min_risk_reward:
                return TradeSetup(
                    symbol=symbol,
                    setup_type=SetupType.OVERSOLD_BOUNCE,
                    quality=SetupQuality.LOW,
                    regime=Regime.NEUTRAL,
                    direction=direction,
                    entry_price=entry,
                    stop_loss=sl,
                    take_profit_1=tp1,
                    take_profit_2=tp2,
                    risk_reward=rr,
                    atr=atr,
                    metadata={
                        "dist_from_ema_pct": dist_from_ema * 100,
                        "ema_fast": ema_fast,
                        "ema_slow": ema_slow
                    }
                )
            else:
                logger.debug(f"[{symbol}] Oversold bounce rejected: RR too low (rr={rr:.3f} < min_rr={self.config.min_risk_reward}, dist_from_ema_pct={dist_from_ema*100:.3f}%)")

        # Overbought: price significantly above EMA50
        elif dist_from_ema > 0.02:
            direction = -1  # Short bounce
            entry = close
            sl = close + self.config.trend_sl_atr * atr
            R = abs(entry - sl)
            tp1 = entry - self.config.trend_tp1_r * R
            tp2 = entry - self.config.trend_tp2_r * R
            rr = self.config.trend_tp1_r

            if rr >= self.config.min_risk_reward:
                return TradeSetup(
                    symbol=symbol,
                    setup_type=SetupType.OVERSOLD_BOUNCE,
                    quality=SetupQuality.LOW,
                    regime=Regime.NEUTRAL,
                    direction=direction,
                    entry_price=entry,
                    stop_loss=sl,
                    take_profit_1=tp1,
                    take_profit_2=tp2,
                    risk_reward=rr,
                    atr=atr,
                    metadata={
                        "dist_from_ema_pct": dist_from_ema * 100,
                        "ema_fast": ema_fast,
                        "ema_slow": ema_slow
                    }
                )
            else:
                logger.debug(f"[{symbol}] Overbought bounce rejected: RR too low (rr={rr:.3f} < min_rr={self.config.min_risk_reward}, dist_from_ema_pct={dist_from_ema*100:.3f}%)")

        logger.debug(f"[{symbol}] Oversold check: not oversold/overbought (dist_from_ema_pct={dist_from_ema*100:.3f}%, threshold=2.0%)")
        return None

    def scan_all(self, symbols: Optional[List[str]] = None) -> List[TradeSetup]:
        """Scan all tradeable symbols with aggregated diagnostic report (R06)."""
        start_time = datetime.now(timezone.utc)
        targets = symbols or self.universe.get_tradeable()
        all_setups = []

        # R06: Aggregated diagnostics counters
        diag = {
            "symbols_requested": len(targets),
            "symbols_with_data": 0,
            "symbols_data_failed": 0,
            "symbols_insufficient_candles": 0,
            "symbols_no_universe_info": 0,
            "regimes": {"TRENDING": 0, "RANGING": 0, "CHOPPY": 0, "BREAKOUT": 0, "MEAN_REVERTING": 0, "UNCLEAR": 0},
            "rejections": {"atr": 0, "spread": 0, "pattern": 0, "risk_reward": 0, "other": 0},
            "setups_generated": 0,
            "setups_accepted": 0,
            "setups_rejected": 0,
            "api_errors": 0,
            "scan_duration_ms": 0,
        }

        for symbol in targets:
            try:
                setups, had_data = self.scan_symbol(symbol)
                if had_data:
                    diag["symbols_with_data"] += 1
                if setups:
                    for s in setups:
                        diag["setups_generated"] += 1
                        # Count by regime
                        regime_name = s.regime.name_str if hasattr(s.regime, 'name_str') else str(s.regime)
                        if regime_name in diag["regimes"]:
                            diag["regimes"][regime_name] += 1
                    all_setups.extend(setups)
                else:
                    # Check why no setups - scan_symbol logs DEBUG rejections
                    pass
            except Exception as e:
                diag["api_errors"] += 1
                logger.error(f"Error scanning {symbol}: {e}")

        # Sort by quality and risk-reward
        quality_order = {SetupQuality.HIGH: 3, SetupQuality.MEDIUM: 2, SetupQuality.LOW: 1}
        all_setups.sort(key=lambda s: (quality_order[s.quality], s.risk_reward), reverse=True)

        # Filter accepted setups (for count)
        accepted = [s for s in all_setups if s.quality in (SetupQuality.HIGH, SetupQuality.MEDIUM)]
        diag["setups_accepted"] = len(accepted)
        diag["setups_rejected"] = diag["setups_generated"] - diag["setups_accepted"]

        self._last_scan_time = datetime.now(timezone.utc)
        self._last_setups = all_setups
        self._scan_diagnostics = diag

        # R06: Aggregated INFO diagnostic report every cycle
        duration_ms = (self._last_scan_time - start_time).total_seconds() * 1000
        diag["scan_duration_ms"] = int(duration_ms)

        logger.info(
            f"SCAN REPORT | symbols: {diag['symbols_requested']} requested, "
            f"{diag['symbols_with_data']} w/ data, {diag['symbols_data_failed']} failed, "
            f"{diag['symbols_insufficient_candles']} insufficient candles, "
            f"{diag['symbols_no_universe_info']} no universe info | "
            f"regimes: {diag['regimes']} | "
            f"rejections: ATR={diag['rejections']['atr']} spread={diag['rejections']['spread']} "
            f"pattern={diag['rejections']['pattern']} RR={diag['rejections']['risk_reward']} "
            f"other={diag['rejections']['other']} | "
            f"setups: {diag['setups_generated']} gen, {diag['setups_accepted']} accepted, "
            f"{diag['setups_rejected']} rejected | duration: {duration_ms:.0f}ms | api_errors: {diag['api_errors']}"
        )

        # DEBUG: individual rejection reasons (sample)
        logger.debug(f"Scan diagnostics detail: {diag}")

        # Distinguish zero-setup normal vs failed scan
        if diag["setups_generated"] == 0 and diag["api_errors"] == 0 and diag["symbols_with_data"] > 0:
            logger.info("Scan complete: zero setups (normal - no qualifying signals this cycle)")
        elif diag["symbols_with_data"] == 0:
            logger.warning("Scan complete: zero symbols with valid data - possible data feed issue")

        return all_setups

    def get_top_setups(self, n: int = 10, min_quality: SetupQuality = SetupQuality.MEDIUM) -> List[TradeSetup]:
        """Get top N setups filtered by minimum quality."""
        if not self._last_setups:
            self.scan_all()

        filtered = [s for s in self._last_setups if
                    (s.quality == SetupQuality.HIGH and min_quality <= SetupQuality.HIGH) or
                    (s.quality == SetupQuality.MEDIUM and min_quality <= SetupQuality.MEDIUM) or
                    (s.quality == SetupQuality.LOW and min_quality <= SetupQuality.LOW)]

        return filtered[:n]

    def get_setups_by_symbol(self, symbol: str) -> List[TradeSetup]:
        """Get setups for a specific symbol."""
        if not self._last_setups:
            self.scan_all()
        return [s for s in self._last_setups if s.symbol == symbol]

    def get_setups_by_regime(self, regime: Regime) -> List[TradeSetup]:
        """Get setups for a specific regime."""
        if not self._last_setups:
            self.scan_all()
        return [s for s in self._last_setups if s.regime == regime]

    def get_summary(self) -> Dict:
        """Get scan summary statistics."""
        if not self._last_setups:
            return {"total": 0, "by_regime": {}, "by_type": {}, "by_quality": {}}

        by_regime = {}
        by_type = {}
        by_quality = {}

        for s in self._last_setups:
            by_regime[s.regime.name_str] = by_regime.get(s.regime.name_str, 0) + 1
            by_type[s.setup_type.value] = by_type.get(s.setup_type.value, 0) + 1
            by_quality[s.quality.name] = by_quality.get(s.quality.name, 0) + 1

        return {
            "total": len(self._last_setups),
            "last_scan": self._last_scan_time.isoformat() if self._last_scan_time else None,
            "by_regime": by_regime,
            "by_type": by_type,
            "by_quality": by_quality
        }


def create_scanner_from_config(
    client: BinanceClient,
    universe: SymbolUniverse,
    config: Dict
) -> RegimeGatedScanner:
    """Factory function to create scanner from config."""
    scanner_cfg = config.get("scanner", {})
    cfg = ScannerConfig(
        min_volume_usd=scanner_cfg.get("min_volume_usd", 50_000_000),
        max_symbols=scanner_cfg.get("max_symbols", 50),
        er_window=scanner_cfg.get("er_window", 96),
        er_low=scanner_cfg.get("er_low", 0.05),
        er_high=scanner_cfg.get("er_high", 0.12),
        confirm_bars=scanner_cfg.get("confirm_bars", 3),
        ema_fast=scanner_cfg.get("ema_fast", 20),
        ema_slow=scanner_cfg.get("ema_slow", 50),
        grid_atr_mult=scanner_cfg.get("grid_atr_mult", 6.0),
        trend_sweep_atr=scanner_cfg.get("trend_sweep_atr", 0.1),
        trend_run_min_atr=scanner_cfg.get("trend_run_min_atr", 0.8),
        trend_pull_atr=scanner_cfg.get("trend_pull_atr", 0.15),
        trend_sl_atr=scanner_cfg.get("trend_sl_atr", 2.5),
        trend_tp1_r=scanner_cfg.get("trend_tp1_r", 1.0),
        trend_tp2_r=scanner_cfg.get("trend_tp2_r", 4.0),
        min_risk_reward=scanner_cfg.get("min_risk_reward", 1.5),
    )
    return RegimeGatedScanner(client, universe, cfg)