"""
Regime detection module for crypto futures.
Implements Kaufman Efficiency Ratio (ER) + EMA direction with hysteresis.
Ported and extended from algobot2's hybrid_bt.py
"""
import numpy as np
import pandas as pd
import logging
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
from enum import IntEnum

logger = logging.getLogger(__name__)


class Regime(IntEnum):
    """Market regime classification."""
    NEUTRAL = 2    # Unknown/transition
    RANGE = 0      # Sideways/choppy
    TREND_UP = 1   # Uptrend
    TREND_DOWN = -1  # Downtrend

    @property
    def name_str(self) -> str:
        names = {0: "RANGE", 1: "UP", -1: "DOWN", 2: "NEUTRAL"}
        return names.get(self.value, "UNKNOWN")

    @property
    def is_trending(self) -> bool:
        return self in (Regime.TREND_UP, Regime.TREND_DOWN)

    @property
    def is_ranging(self) -> bool:
        return self == Regime.RANGE

    @property
    def direction(self) -> int:
        if self == Regime.TREND_UP:
            return 1
        elif self == Regime.TREND_DOWN:
            return -1
        return 0


@dataclass
class RegimeConfig:
    """Configuration for regime detection."""
    er_window: int = 96           # ER lookback (4 days on 1h)
    er_low: float = 0.05          # RANGE threshold
    er_high: float = 0.12         # TREND threshold
    confirm_bars: int = 3         # Hysteresis confirmation bars
    ema_fast: int = 20            # Fast EMA period
    ema_slow: int = 50            # Slow EMA period

    # Advanced filters
    require_price_above_ema_slow: bool = True  # For uptrend
    require_price_below_ema_slow: bool = True  # For downtrend
    min_atr_pct: float = 0.0       # Minimum ATR as % of price (filter dead markets)


def compute_indicators(df: pd.DataFrame, config: RegimeConfig) -> pd.DataFrame:
    """
    Compute all indicators needed for regime detection.
    Modifies DataFrame in place and returns it.
    """
    c = df["close"]
    h = df["high"]
    l = df["low"]

    # True Range & ATR
    pc = c.shift(1)
    tr = pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
    df["atr"] = tr.rolling(config.er_window).mean()  # Use ER window for ATR too
    df["atr_14"] = tr.rolling(14).mean()  # Standard 14-period ATR

    # Kaufman Efficiency Ratio
    n = config.er_window
    df["er"] = (c - c.shift(n)).abs() / c.diff().abs().rolling(n).sum()

    # EMAs
    df["ema_fast"] = c.ewm(span=config.ema_fast, adjust=False).mean()
    df["ema_slow"] = c.ewm(span=config.ema_slow, adjust=False).mean()

    # ATR as percentage of price (for filtering)
    df["atr_pct"] = df["atr_14"] / c

    return df


def compute_regime_series(df: pd.DataFrame, config: RegimeConfig) -> np.ndarray:
    """
    Compute regime series with hysteresis.
    Returns array of Regime values.
    """
    er = df["er"].values
    close = df["close"].values
    ema_fast = df["ema_fast"].values
    ema_slow = df["ema_slow"].values
    atr_pct = df.get("atr_pct", pd.Series(0, index=df.index)).values

    n = len(close)
    out = np.full(n, Regime.NEUTRAL, dtype=int)

    cur = Regime.NEUTRAL
    pend = Regime.NEUTRAL
    cnt = 0

    for i in range(n):
        if not np.isfinite(er[i]) or not np.isfinite(ema_fast[i]) or not np.isfinite(ema_slow[i]):
            out[i] = Regime.NEUTRAL
            continue

        # Filter dead markets
        if atr_pct[i] > 0 and atr_pct[i] < config.min_atr_pct:
            out[i] = Regime.NEUTRAL
            continue

        # Raw regime detection
        if er[i] >= config.er_high and ema_fast[i] > ema_slow[i]:
            if config.require_price_above_ema_slow and close[i] <= ema_slow[i]:
                raw = Regime.NEUTRAL
            else:
                raw = Regime.TREND_UP
        elif er[i] >= config.er_high and ema_fast[i] < ema_slow[i]:
            if config.require_price_below_ema_slow and close[i] >= ema_slow[i]:
                raw = Regime.NEUTRAL
            else:
                raw = Regime.TREND_DOWN
        elif er[i] <= config.er_low:
            raw = Regime.RANGE
        else:
            raw = Regime.NEUTRAL

        # Hysteresis logic
        if raw == cur:
            pend = raw
            cnt = 0
        else:
            if raw == pend:
                cnt += 1
            else:
                pend = raw
                cnt = 1

            if cnt >= config.confirm_bars:
                cur = raw
                cnt = 0

        out[i] = cur

    return out


def compute_pdh_pdl(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute Previous Day High/Low for trend module.
    Assumes hourly data with 24 bars per day.
    """
    # Group by day (assuming UTC, 24 hourly bars per day)
    day = np.arange(len(df)) // 24

    daily_high = df["high"].groupby(day).max()
    daily_low = df["low"].groupby(day).min()

    # Shift by 1 day to get previous day levels
    df["pdh"] = pd.Series(day).map(daily_high.shift(1)).values
    df["pdl"] = pd.Series(day).map(daily_low.shift(1)).values

    return df


class RegimeDetector:
    """
    Main regime detection class.
    Handles indicator computation, regime classification, and regime change detection.
    """

    def __init__(self, config: Optional[RegimeConfig] = None):
        self.config = config or RegimeConfig()
        self._last_regime: Optional[Regime] = None
        self._regime_history: List[Tuple[int, Regime]] = []  # (bar_index, regime)
        self._change_callbacks: List[callable] = []

    def add_change_callback(self, callback: callable):
        """Add callback for regime changes: callback(old_regime, new_regime, bar_index)."""
        self._change_callbacks.append(callback)

    def process(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Process DataFrame: compute indicators and regime.
        Returns DataFrame with added columns.
        """
        df = compute_indicators(df.copy(), self.config)
        df["regime"] = compute_regime_series(df, self.config)
        df = compute_pdh_pdl(df)
        return df

    def get_current_regime(self, df: pd.DataFrame) -> Regime:
        """Get regime at the last bar."""
        if "regime" not in df.columns:
            df = self.process(df)
        return Regime(df["regime"].iloc[-1])

    def get_regime_at(self, df: pd.DataFrame, index: int) -> Regime:
        """Get regime at specific bar index."""
        if "regime" not in df.columns:
            df = self.process(df)
        return Regime(df["regime"].iloc[index])

    def detect_changes(self, df: pd.DataFrame) -> List[Dict]:
        """
        Detect regime changes in the DataFrame.
        Returns list of change events.
        """
        if "regime" not in df.columns:
            df = self.process(df)

        regimes = df["regime"].values
        changes = []

        for i in range(1, len(regimes)):
            if regimes[i] != regimes[i-1] and regimes[i] != Regime.NEUTRAL:
                old_reg = Regime(regimes[i-1])
                new_reg = Regime(regimes[i])
                changes.append({
                    "bar_index": i,
                    "timestamp": df.index[i],
                    "old_regime": old_reg,
                    "new_regime": new_reg,
                    "price": df["close"].iloc[i]
                })

                # Trigger callbacks
                for cb in self._change_callbacks:
                    try:
                        cb(old_reg, new_reg, i)
                    except Exception as e:
                        logger.error(f"Regime change callback error: {e}")

        return changes

    def get_regime_stats(self, df: pd.DataFrame) -> Dict:
        """Get statistics about regime distribution."""
        if "regime" not in df.columns:
            df = self.process(df)

        regimes = df["regime"].values
        total = len(regimes)

        stats = {
            "total_bars": total,
            "range_bars": int(np.sum(regimes == Regime.RANGE)),
            "trend_up_bars": int(np.sum(regimes == Regime.TREND_UP)),
            "trend_down_bars": int(np.sum(regimes == Regime.TREND_DOWN)),
            "neutral_bars": int(np.sum(regimes == Regime.NEUTRAL)),
            "range_pct": 0,
            "trend_pct": 0,
            "neutral_pct": 0,
            "num_changes": 0
        }

        if total > 0:
            stats["range_pct"] = stats["range_bars"] / total * 100
            stats["trend_pct"] = (stats["trend_up_bars"] + stats["trend_down_bars"]) / total * 100
            stats["neutral_pct"] = stats["neutral_bars"] / total * 100

        # Count changes
        changes = self.detect_changes(df)
        stats["num_changes"] = len(changes)
        stats["changes"] = changes

        return stats

    def is_regime_stable(self, df: pd.DataFrame, lookback: int = 10) -> bool:
        """Check if regime has been stable for lookback bars."""
        if "regime" not in df.columns:
            df = self.process(df)

        recent = df["regime"].iloc[-lookback:].values
        return len(set(recent)) == 1 and recent[0] != Regime.NEUTRAL


def create_detector_from_config(config: Dict) -> RegimeDetector:
    """Create RegimeDetector from config dict."""
    regime_cfg = config.get("regime", {})
    rc = RegimeConfig(
        er_window=regime_cfg.get("er_window", 96),
        er_low=regime_cfg.get("er_low", 0.05),
        er_high=regime_cfg.get("er_high", 0.12),
        confirm_bars=regime_cfg.get("confirm_bars", 3),
        ema_fast=regime_cfg.get("ema_fast", 20),
        ema_slow=regime_cfg.get("ema_slow", 50),
    )
    return RegimeDetector(rc)


# Standalone functions for backward compatibility with hybrid_bt.py
def indicators2(df: pd.DataFrame, er_n: int = 96) -> pd.DataFrame:
    """Legacy function signature for hybrid_bt compatibility."""
    cfg = RegimeConfig(er_window=er_n)
    return compute_indicators(df, cfg)


def regime_series(
    df: pd.DataFrame,
    er_lo: float = 0.05,
    er_hi: float = 0.12,
    confirm: int = 3
) -> np.ndarray:
    """Legacy function signature for hybrid_bt compatibility."""
    cfg = RegimeConfig(
        er_window=96,
        er_low=er_lo,
        er_high=er_hi,
        confirm_bars=confirm
    )
    return compute_regime_series(df, cfg)


# Example usage and testing
if __name__ == "__main__":
    import sys
    sys.path.insert(0, ".")
    from data.binance import BinanceClient

    # Test with synthetic data
    from grid_bt import gen_prices, indicators

    print("Testing regime detection...")

    # Generate test data
    df = gen_prices("mixed", 42, years=1.0)
    df = indicators(df)

    # Test regime detection
    cfg = RegimeConfig()
    df = compute_indicators(df, cfg)
    regimes = compute_regime_series(df, cfg)
    df["regime"] = regimes

    # Stats
    detector = RegimeDetector(cfg)
    stats = detector.get_regime_stats(df)

    print(f"Total bars: {stats['total_bars']}")
    print(f"RANGE: {stats['range_bars']} ({stats['range_pct']:.1f}%)")
    print(f"TREND UP: {stats['trend_up_bars']} ({stats['trend_up_bars']/stats['total_bars']*100:.1f}%)")
    print(f"TREND DOWN: {stats['trend_down_bars']} ({stats['trend_down_bars']/stats['total_bars']*100:.1f}%)")
    print(f"NEUTRAL: {stats['neutral_bars']} ({stats['neutral_pct']:.1f}%)")
    print(f"Regime changes: {stats['num_changes']}")

    # Print last few regime values
    print("\nLast 20 bars:")
    for i in range(-20, 0):
        r = Regime(df["regime"].iloc[i])
        print(f"  Bar {len(df)+i}: {r.name_str} (ER={df['er'].iloc[i]:.3f}, close={df['close'].iloc[i]:.2f})")