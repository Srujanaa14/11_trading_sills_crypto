"""Experimental closed-bar PDH/PDL continuation strategy.

Input: UTC 15-minute candle OPEN timestamps, OHLCV, completed candles only.
Output: entry intents, not orders. Execute no earlier than the next bar.
No dependency on the existing grid or live engine.
"""
from dataclasses import dataclass
import numpy as np
import pandas as pd


@dataclass(frozen=True)
class SweepConfig:
    ema_period: int = 50
    volume_period: int = 20
    volume_multiple: float = 1.5
    atr_period: int = 14
    breakout_atr: float = 0.1
    retest_atr: float = 0.25
    stop_buffer_atr: float = 0.2
    expiry_bars: int = 16
    reward_risk: float = 2.0
    risk_fraction: float = 0.005
    use_volume: bool = True
    use_trend: bool = True

    def __post_init__(self):
        if min(self.ema_period, self.volume_period, self.atr_period, self.expiry_bars) < 1:
            raise ValueError("Periods must be positive")
        if not 0 < self.risk_fraction <= 0.01 or self.reward_risk <= 0:
            raise ValueError("Invalid risk settings")
        if min(self.breakout_atr, self.retest_atr, self.stop_buffer_atr) < 0 or self.volume_multiple <= 0:
            raise ValueError("Invalid filter settings")


def features(candles, cfg=SweepConfig()):
    d = candles.loc[:, ["open", "high", "low", "close", "volume"]].astype(float).copy()
    if not isinstance(d.index, pd.DatetimeIndex) or d.index.tz is None:
        raise ValueError("Timezone-aware candle open timestamps required")
    d.index = d.index.tz_convert("UTC")
    if not d.index.is_monotonic_increasing or d.index.has_duplicates:
        raise ValueError("Candles must be ordered and unique")
    if not (d.index == d.index.floor("15min")).all():
        raise ValueError("Expected 15-minute candle opens")
    if not np.isfinite(d.to_numpy()).all() or (d.volume < 0).any() or (d.low <= 0).any():
        raise ValueError("Invalid OHLCV")
    if ((d.high < d[["open", "close", "low"]].max(axis=1)) |
        (d.low > d[["open", "close", "high"]].min(axis=1))).any():
        raise ValueError("Invalid candle range")
    if len(d) > 1 and not (d.index.to_series().diff().iloc[1:] == pd.Timedelta(minutes=15)).all():
        raise ValueError("Missing 15-minute candles; repair history first")
    prev = d.close.shift()
    tr = pd.concat([d.high-d.low, (d.high-prev).abs(), (d.low-prev).abs()], axis=1).max(axis=1)
    d["atr"] = tr.rolling(cfg.atr_period).mean().shift()
    d["rvol"] = d.volume / d.volume.rolling(cfg.volume_period).mean().shift().replace(0, np.nan)
    daily = d.resample("1D").agg(pdh=("high", "max"), pdl=("low", "min"), n=("close", "count"))
    daily.loc[daily.n != 96, ["pdh", "pdl"]] = np.nan
    prior = daily[["pdh", "pdl"]].shift(1)
    d[["pdh", "pdl"]] = prior.reindex(d.index.normalize()).to_numpy()
    h = d.close.resample("4h", label="right", closed="left").agg(["last", "count"])
    h = h[h["count"] == 16]
    h["ema"] = h["last"].ewm(span=cfg.ema_period, adjust=False, min_periods=cfg.ema_period).mean()
    h["trend"] = np.where((h["last"] > h.ema) & (h.ema > h.ema.shift()), 1,
                 np.where((h["last"] < h.ema) & (h.ema < h.ema.shift()), -1, 0))
    # At the 15m close only completed 4h candles are available.
    d["trend"] = h.trend.reindex(d.index + pd.Timedelta(minutes=15), method="ffill").to_numpy()
    return d


def entry_intents(candles, cfg=SweepConfig()):
    """Yield at most one intent per setup, with stop and target based on signal close.

    Consumer must reprice target/size at actual next-bar fill, reject invalid
    stop distance, enforce portfolio limits, and handle costs and open positions.
    """
    d = features(candles, cfg)
    setup = None
    previous = None
    for i, (ts, b) in enumerate(d.iterrows()):
        if not np.isfinite([b.atr, b.pdh, b.pdl]).all() or b.atr <= 0:
            setup = None
            previous = b
            continue
        if setup:
            side, level, born, day, extreme = setup
            invalid = (i-born > cfg.expiry_bars or ts.normalize() != day or
                       (cfg.use_trend and b.trend != side) or
                       side*(b.close-level) < -cfg.retest_atr*b.atr)
            if invalid:
                setup = None
            else:
                extreme = min(extreme, b.low) if side == 1 else max(extreme, b.high)
                setup = (side, level, born, day, extreme)
                touch = b.low <= level+cfg.retest_atr*b.atr if side == 1 else b.high >= level-cfg.retest_atr*b.atr
                confirm = side*(b.close-level) > 0 and side*(b.close-b.open) > 0
                if touch and confirm:
                    stop = extreme-side*cfg.stop_buffer_atr*b.atr
                    distance = side*(b.close-stop)
                    if distance > 0 and stop > 0 and b.close+side*cfg.reward_risk*distance > 0:
                        yield dict(signal_time=ts+pd.Timedelta(minutes=15), side=side,
                                   reference_price=float(b.close), stop=float(stop),
                                   target=float(b.close+side*cfg.reward_risk*distance),
                                   risk_fraction=cfg.risk_fraction)
                    setup = None
            previous = b
            continue
        if previous is not None and (not cfg.use_volume or b.rvol >= cfg.volume_multiple):
            for side, level in ((1, b.pdh), (-1, b.pdl)):
                if cfg.use_trend and b.trend != side:
                    continue
                if side*(previous.close-level) <= 0 and side*(b.close-level) > cfg.breakout_atr*b.atr:
                    setup = (side, level, i, ts.normalize(), level)
                    break
        previous = b
