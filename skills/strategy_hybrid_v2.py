"""
Hybrid Strategy v2 - Improved regime-aware grid + trend-pullback.
Fixes: vol-targeted sizing, stricter regime filters, ADX gate, EMA200 filter,
vol-adjusted risk, multi-symbol portfolio risk budget.
"""
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from decimal import Decimal

from .strategy_base import StrategyBase, StrategyConfig, Signal, SignalAction, SignalStrength, MarketData, IndicatorMixin
from .risk import RiskManager, RiskConfig, PositionSizingMethod
from .portfolio import PortfolioManager, Balance


@dataclass
class HybridV2Config:
    """Configuration for Hybrid Strategy v2."""
    # Capital & leverage
    starting_capital: float = 10000.0
    max_leverage: float = 10.0
    utilization: float = 0.5

    # Vol-targeted risk (annualized vol target)
    vol_target_annual: float = 0.15  # 15% annual vol
    grid_vol_fraction: float = 0.5   # Grid gets 50% of vol budget
    trend_vol_fraction: float = 0.3  # Trend gets 30% of vol budget
    max_portfolio_risk: float = 0.06  # 6% max portfolio risk

    # Regime detection (stricter)
    er_lo: float = 0.05
    er_hi: float = 0.16          # Was 0.12 - stricter trend definition
    er_window: int = 96
    ema_fast: int = 20
    ema_slow: int = 50
    ema_trend: int = 200         # EMA200 filter
    regime_confirm_bars: int = 3

    # ADX trend strength gate
    adx_window: int = 14
    adx_threshold: float = 25.0  # Only trend if ADX > 25

    # Grid parameters
    grid_atr_mult: float = 6.0
    grid_n_min: int = 5
    grid_n_max: int = 8
    grid_min_spacing_pct: float = 0.0025
    grid_max_age_hours: int = 72
    grid_drift_frac: float = 0.4
    grid_cooldown_hours: int = 48          # Was 12 - longer pause after stop
    grid_regime_exit: bool = True          # Exit grid on regime change
    grid_ema200_band_pct: float = 0.02     # ±2% of EMA200
    grid_ema_spread_atr_max: float = 0.3   # |EMA20-EMA50|/ATR < 0.3

    # Trend parameters
    trend_sweep_atr: float = 0.1
    trend_run_min_atr: float = 0.8
    trend_pullback_atr: float = 0.3        # Was 0.15 - deeper pullback
    trend_sl_atr: float = 1.8              # Was 2.5 - tighter stop
    trend_tp2_R: float = 4.0
    trend_setup_expiry_hours: int = 24
    trend_cooldown_hours: int = 6
    trend_time_stop_hours: int = 120
    trend_volume_confirm: bool = True      # Require volume on sweep
    trend_volume_mult: float = 1.5         # Volume > 1.5x avg

    # Costs
    maker_fee: float = 0.0002
    taker_fee: float = 0.0005
    slippage: float = 0.0002
    funding_rate: float = 0.0001
    mmr: float = 0.005

    # Portfolio
    max_symbols: int = 7
    correlation_window: int = 168  # 1 week
    max_correlation: float = 0.7


class HybridV2Strategy(StrategyBase, IndicatorMixin):
    """
    Hybrid v2: Grid in ranging, trend-pullback in trending.
    Features: vol-targeted sizing, ADX gate, EMA200 filter, portfolio risk budget.
    """

    def __init__(self, config: HybridV2Config, symbol: str):
        super().__init__(StrategyConfig(
            name=f"hybrid_v2_{symbol}",
            symbols=[symbol],
            timeframe="1h",
            parameters={}
        ))
        self.cfg = config
        self.symbol = symbol

        # State
        self.grid_state: Optional[Dict] = None
        self.trend_state: Optional[Dict] = None
        self.trend_setup: Optional[Dict] = None
        self.last_grid_stop_time: int = 0
        self.last_trend_trade_time: int = 0
        self.regime: int = 2  # 0=range, 1=up, -1=down, 2=neutral
        self.regime_pending: int = 2
        self.regime_confirm_count: int = 0

        # Portfolio risk tracking
        self.current_grid_risk: float = 0.0
        self.current_trend_risk: float = 0.0
        self.portfolio_risk_used: float = 0.0

        # Data buffers
        self._df: Optional[pd.DataFrame] = None

    async def initialize(self):
        self._df = None
        self._i = 0
        return None

    def _append_bar(self, market_data):
        row = {
            "timestamp": market_data.timestamp,
            "open": float(market_data.open),
            "high": float(market_data.high),
            "low": float(market_data.low),
            "close": float(market_data.close),
            "volume": float(market_data.volume),
        }
        new_df = pd.DataFrame([row])
        if self._df is None or len(self._df) == 0:
            self._df = new_df
        else:
            # Avoid duplicate timestamps
            if self._df["timestamp"].iloc[-1] == market_data.timestamp:
                self._df.iloc[-1] = row
            else:
                self._df = pd.concat([self._df, new_df], ignore_index=True)
        # Keep rolling window
        if len(self._df) > 600:
            self._df = self._df.iloc[-600:].reset_index(drop=True)
        # Recompute indicators
        if len(self._df) >= 200:
            self._compute_indicators()
        self._i = len(self._df) - 1

    async def on_bar(self, market_data=None):
        if market_data is None:
            return None
        self.update_market_data(market_data) if hasattr(self, "update_market_data") else None
        self._append_bar(market_data)
        df = self._df
        if df is None or len(df) < 210:
            return None
        i = self._i

        # Update regime
        self._update_regime(i)

        op = float(df["open"].iloc[i])
        hi = float(df["high"].iloc[i])
        lo = float(df["low"].iloc[i])
        cl = float(df["close"].iloc[i])
        equity = self.cfg.starting_capital  # live equity injected later; use config default

        # --- Trend position management (exits) ---
        if self.trend_state is not None:
            side = self.trend_state["side"]
            hit_sl = (side == 1 and lo <= self.trend_state["sl"]) or (side == -1 and hi >= self.trend_state["sl"])
            tp1_done = self.trend_state["tp1_done"]
            tp1_hit = (side == 1 and hi >= self.trend_state["tp1"]) or (side == -1 and lo <= self.trend_state["tp1"])
            tp2_hit = (side == 1 and hi >= self.trend_state["tp2"]) or (side == -1 and lo <= self.trend_state["tp2"])
            time_stop = (i - self.trend_state["open_i"]) >= self.cfg.trend_time_stop_hours

            if hit_sl:
                action = SignalAction.CLOSE_LONG if side == 1 else SignalAction.CLOSE_SHORT
                self.trend_state = None
                self.last_trend_trade_time = i + self.cfg.trend_cooldown_hours
                return Signal(action=action, symbol=self.symbol, strategy=self.name, reduce_only=True)
            if tp1_hit and not tp1_done:
                self.trend_state["tp1_done"] = True
                self.trend_state["qty"] *= 0.5
                self.trend_state["sl"] = self.trend_state["entry"]
            if tp1_done and tp2_hit:
                action = SignalAction.CLOSE_LONG if side == 1 else SignalAction.CLOSE_SHORT
                self.trend_state = None
                self.last_trend_trade_time = i + self.cfg.trend_cooldown_hours
                return Signal(action=action, symbol=self.symbol, strategy=self.name, reduce_only=True)
            if time_stop:
                action = SignalAction.CLOSE_LONG if side == 1 else SignalAction.CLOSE_SHORT
                self.trend_state = None
                self.last_trend_trade_time = i + self.cfg.trend_cooldown_hours
                return Signal(action=action, symbol=self.symbol, strategy=self.name, reduce_only=True)

        # --- Trend setup & entry ---
        if self.trend_state is None and i >= self.last_trend_trade_time:
            self._update_trend_setup(i)
            if self.trend_setup is None:
                setup = self._check_trend_setup(i)
                if setup:
                    self.trend_setup = setup
            elif self.trend_setup.get("armed"):
                # Check pullback touch
                side = self.trend_setup["side"]
                entry = self.trend_setup["entry"]
                touched = (side == 1 and lo <= entry) or (side == -1 and hi >= entry)
                if touched:
                    fill_price = min(entry, op) if side == 1 else max(entry, op)
                    sl = self.trend_setup["sl"]
                    R = abs(fill_price - sl)
                    if R > 0:
                        _, trend_risk = self._compute_vol_targeted_risk(i, equity)
                        self.current_trend_risk = trend_risk
                        qty = trend_risk * equity / R
                        qty = min(qty, equity * self.cfg.max_leverage * self.cfg.utilization / fill_price)
                        tp1 = fill_price + side * 1.0 * R
                        tp2 = fill_price + side * self.cfg.trend_tp2_R * R
                        self.trend_state = dict(
                            side=side, entry=fill_price, qty=qty, qty0=qty,
                            sl=sl, R=R, tp1=tp1, tp2=tp2, tp1_done=False, open_i=i
                        )
                        self.trend_setup = None
                        action = SignalAction.OPEN_LONG if side == 1 else SignalAction.OPEN_SHORT
                        return Signal(
                            action=action, symbol=self.symbol, strategy=self.name,
                            size=Decimal(str(qty)), price=Decimal(str(fill_price)),
                            stop_loss=Decimal(str(sl)), take_profit=Decimal(str(tp2)),
                        )

        # --- Grid exit check ---
        if self.grid_state is not None:
            exit_triggered = False
            if lo <= self.grid_state["stop_lo"] or hi >= self.grid_state["stop_hi"]:
                exit_triggered = True
            elif self.cfg.grid_regime_exit and self.regime in (1, -1):
                exit_triggered = True
            if exit_triggered:
                self.grid_state = None
                self.last_grid_stop_time = i
                # Close any open grid positions handled by position manager; emit reduce-only close
                return Signal(action=SignalAction.CLOSE_LONG, symbol=self.symbol, strategy=self.name, reduce_only=True)

        # --- Deploy new grid ---
        if self.grid_state is None and self.trend_state is None:
            if self._check_grid_allowed(i):
                self._deploy_grid(i, equity)

        # --- Grid entries (level crossed at bar close) ---
        if self.grid_state is not None:
            for L in self.grid_state["levels"]:
                if L["st"] == 0:
                    if L["side"] == 1 and lo <= L["p"]:
                        fp = min(L["p"], op)
                        L.update(st=1, entry=fp, qty=L["q"] / fp, ob=i)
                        return Signal(action=SignalAction.OPEN_LONG, symbol=self.symbol, strategy=self.name,
                                     size=Decimal(str(L["q"])), price=Decimal(str(fp)))
                    if L["side"] == -1 and hi >= L["p"]:
                        fp = max(L["p"], op)
                        L.update(st=1, entry=fp, qty=L["q"] / fp, ob=i)
                        return Signal(action=SignalAction.OPEN_SHORT, symbol=self.symbol, strategy=self.name,
                                     size=Decimal(str(L["q"])), price=Decimal(str(fp)))

        return None

    async def on_tick(self, market_data=None):
        return None

    def update_data(self, df: pd.DataFrame):
        """Update internal data and recompute indicators."""
        self._df = df.copy()
        self._compute_indicators()

    def _compute_indicators(self):
        """Compute all indicators needed for the strategy."""
        df = self._df
        c = df["close"]
        h = df["high"]
        l = df["low"]

        # ATR
        pc = c.shift(1)
        tr = pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
        df["atr"] = tr.rolling(14).mean()

        # Efficiency Ratio
        n = self.cfg.er_window
        df["er"] = (c - c.shift(n)).abs() / c.diff().abs().rolling(n).sum()

        # EMAs
        df["ema20"] = c.ewm(span=self.cfg.ema_fast, adjust=False).mean()
        df["ema50"] = c.ewm(span=self.cfg.ema_slow, adjust=False).mean()
        df["ema200"] = c.ewm(span=self.cfg.ema_trend, adjust=False).mean()

        # ADX
        df["adx"] = self._compute_adx(df, self.cfg.adx_window)

        # Previous day high/low
        day = np.arange(len(df)) // 24
        dh = h.groupby(day).max()
        dl = l.groupby(day).min()
        df["pdh"] = pd.Series(day).map(dh.shift(1)).values
        df["pdl"] = pd.Series(day).map(dl.shift(1)).values

        # Volume MA for confirmation
        df["vol_ma20"] = df["volume"].rolling(20).mean()

        # Volatility (ATR/close) for vol targeting
        df["volatility"] = df["atr"] / c
        df["vol_median"] = df["volatility"].rolling(168).median()  # 1 week median

    def _compute_adx(self, df: pd.DataFrame, window: int) -> pd.Series:
        """Compute ADX indicator."""
        h, l, c = df["high"], df["low"], df["close"]
        pc = c.shift(1)

        plus_dm = h.diff()
        minus_dm = -l.diff()
        plus_dm[plus_dm < 0] = 0
        minus_dm[minus_dm < 0] = 0
        plus_dm[(plus_dm < minus_dm)] = 0
        minus_dm[(minus_dm < plus_dm)] = 0

        tr = pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)

        atr = tr.rolling(window).mean()
        plus_di = 100 * (plus_dm.rolling(window).mean() / atr)
        minus_di = 100 * (minus_dm.rolling(window).mean() / atr)

        dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di)
        adx = dx.rolling(window).mean()
        return adx

    def _update_regime(self, i: int):
        """Update regime with hysteresis and confirmation."""
        df = self._df
        er = df["er"].iloc[i]
        ema20 = df["ema20"].iloc[i]
        ema50 = df["ema50"].iloc[i]
        close = df["close"].iloc[i]
        adx = df["adx"].iloc[i]

        if not np.isfinite(er) or not np.isfinite(adx):
            return

        # Raw regime detection
        if er >= self.cfg.er_hi and ema20 > ema50 and close > ema50 and adx > self.cfg.adx_threshold:
            raw = 1  # UP
        elif er >= self.cfg.er_hi and ema20 < ema50 and close < ema50 and adx > self.cfg.adx_threshold:
            raw = -1  # DOWN
        elif er <= self.cfg.er_lo:
            raw = 0  # RANGE
        else:
            raw = 2  # NEUTRAL

        # Hysteresis with confirmation
        if raw == self.regime:
            self.regime_pending = raw
            self.regime_confirm_count = 0
        else:
            if raw == self.regime_pending:
                self.regime_confirm_count += 1
            else:
                self.regime_pending = raw
                self.regime_confirm_count = 1

            if self.regime_confirm_count >= self.cfg.regime_confirm_bars:
                self.regime = raw
                self.regime_confirm_count = 0

    def _check_grid_allowed(self, i: int) -> bool:
        """Check if grid deployment is allowed (stricter filters)."""
        df = self._df
        close = df["close"].iloc[i]
        ema200 = df["ema200"].iloc[i]
        ema20 = df["ema20"].iloc[i]
        ema50 = df["ema50"].iloc[i]
        atr = df["atr"].iloc[i]

        if not all(np.isfinite(x) for x in [close, ema200, ema20, ema50, atr]):
            return False

        # Must be in RANGE regime
        if self.regime != 0:
            return False

        # EMA200 filter: price within ±2% of EMA200
        ema200_dist = abs(close - ema200) / ema200
        if ema200_dist > self.cfg.grid_ema200_band_pct:
            return False

        # EMA spread filter: |EMA20 - EMA50| / ATR < 0.3
        ema_spread = abs(ema20 - ema50) / atr
        if ema_spread > self.cfg.grid_ema_spread_atr_max:
            return False

        # Cooldown after stop-out
        if i < self.last_grid_stop_time + self.cfg.grid_cooldown_hours:
            return False

        return True

    def _compute_vol_targeted_risk(self, i: int, equity: float) -> Tuple[float, float]:
        """Compute vol-targeted risk for grid and trend."""
        df = self._df
        vol = df["volatility"].iloc[i]
        vol_med = df["vol_median"].iloc[i]

        if not np.isfinite(vol) or not np.isfinite(vol_med) or vol_med == 0:
            vol_ratio = 1.0
        else:
            vol_ratio = vol_med / vol  # Inverse: lower vol = higher size

        # Clamp vol ratio
        vol_ratio = np.clip(vol_ratio, 0.5, 2.0)

        # Base risk from vol target
        # Annual vol target -> per-trade risk (assuming ~100 trades/year for grid, ~50 for trend)
        grid_base_risk = self.cfg.vol_target_annual * self.cfg.grid_vol_fraction / np.sqrt(100)
        trend_base_risk = self.cfg.vol_target_annual * self.cfg.trend_vol_fraction / np.sqrt(50)

        grid_risk = grid_base_risk * vol_ratio
        trend_risk = trend_base_risk * vol_ratio

        # Portfolio risk cap
        total_risk = grid_risk + trend_risk
        if total_risk > self.cfg.max_portfolio_risk:
            scale = self.cfg.max_portfolio_risk / total_risk
            grid_risk *= scale
            trend_risk *= scale

        return grid_risk, trend_risk

    def _deploy_grid(self, i: int, equity: float):
        """Deploy grid with vol-targeted sizing."""
        df = self._df
        atr = df["atr"].iloc[i]
        close = df["close"].iloc[i]
        ema20 = df["ema20"].iloc[i]

        if not np.isfinite(atr) or not np.isfinite(close):
            return

        grid_risk, _ = self._compute_vol_targeted_risk(i, equity)
        self.current_grid_risk = grid_risk

        W = self.cfg.grid_atr_mult * atr
        n = None
        for k in range(self.cfg.grid_n_max, self.cfg.grid_n_min - 1, -1):
            if (2 * W / k) / close >= self.cfg.grid_min_spacing_pct:
                n = k
                break
        if n is None:
            return

        s = 2 * W / n
        nl = ns = n // 2
        if n % 2:
            if close > ema20:
                ns += 1
            else:
                nl += 1

        buf = max(atr, 0.5 * s)
        stop_lo = close - nl * s - buf
        stop_hi = close + ns * s + buf
        if stop_lo <= 0:
            return

        # Risk-based sizing
        ul = sum((close - k * s - stop_lo) / (close - k * s) for k in range(1, nl + 1))
        us = sum((stop_hi - (close + k * s)) / (close + k * s) for k in range(1, ns + 1))
        unit = max(ul, us) + max(nl, ns) * (self.cfg.taker_fee + self.cfg.slippage + self.cfg.maker_fee)
        q_risk = grid_risk * equity / unit
        q_lev = equity * self.cfg.max_leverage * self.cfg.utilization / max(nl, ns)
        q = min(q_risk, q_lev)

        levels = []
        for k in range(1, nl + 1):
            levels.append(dict(side=1, p=close - k * s, tp=close - (k - 1) * s, st=0, q=q))
        for k in range(1, ns + 1):
            levels.append(dict(side=-1, p=close + k * s, tp=close + (k - 1) * s, st=0, q=q))

        self.grid_state = dict(
            center=close, W=W, stop_lo=stop_lo, stop_hi=stop_hi,
            levels=levels, born=i, s=s
        )

    def _check_trend_setup(self, i: int) -> Optional[Dict]:
        """Check for trend sweep + run setup."""
        df = self._df
        regime = self.regime
        if regime not in (1, -1):
            return None

        atr = df["atr"].iloc[i]
        if not np.isfinite(atr):
            return None

        side = regime
        lvl = df["pdh"].iloc[i] if side == 1 else df["pdl"].iloc[i]
        if not np.isfinite(lvl):
            return None

        hi = df["high"].iloc[i]
        lo = df["low"].iloc[i]
        vol = df["volume"].iloc[i]
        vol_ma = df["vol_ma20"].iloc[i]

        # Check sweep
        if side == 1:
            swept = hi > lvl + self.cfg.trend_sweep_atr * atr
            vol_confirmed = vol > self.cfg.trend_volume_mult * vol_ma if self.cfg.trend_volume_confirm else True
        else:
            swept = lo < lvl - self.cfg.trend_sweep_atr * atr
            vol_confirmed = vol > self.cfg.trend_volume_mult * vol_ma if self.cfg.trend_volume_confirm else True

        if swept and vol_confirmed:
            ext = hi if side == 1 else lo
            return dict(side=side, level=lvl, ext=ext, born=i, armed=False)

        return None

    def _update_trend_setup(self, i: int):
        """Update existing trend setup."""
        if self.trend_setup is None:
            return

        df = self._df
        side = self.trend_setup["side"]
        atr = df["atr"].iloc[i]
        hi = df["high"].iloc[i]
        lo = df["low"].iloc[i]
        close = df["close"].iloc[i]

        if not np.isfinite(atr):
            return

        # Update extension
        if side == 1:
            self.trend_setup["ext"] = max(self.trend_setup["ext"], hi)
            ran = self.trend_setup["ext"] >= self.trend_setup["level"] + self.cfg.trend_run_min_atr * atr
            invalid = close < self.trend_setup["level"] - self.cfg.trend_sl_atr * atr
        else:
            self.trend_setup["ext"] = min(self.trend_setup["ext"], lo)
            ran = self.trend_setup["ext"] <= self.trend_setup["level"] - self.cfg.trend_run_min_atr * atr
            invalid = close > self.trend_setup["level"] + self.cfg.trend_sl_atr * atr

        # Arm if run confirmed
        if ran and not self.trend_setup["armed"]:
            self.trend_setup["armed"] = True
            self.trend_setup["entry"] = self.trend_setup["level"] + side * self.cfg.trend_pullback_atr * atr
            self.trend_setup["sl"] = self.trend_setup["level"] - side * self.cfg.trend_sl_atr * atr

        # Invalidate
        if invalid or i - self.trend_setup["born"] > self.cfg.trend_setup_expiry_hours:
            self.trend_setup = None
            self.last_trend_trade_time = i + 2

    def _enter_trend_trade(self, i: int, equity: float):
        """Enter trend trade on pullback."""
        if self.trend_setup is None or not self.trend_setup["armed"]:
            return

        df = self._df
        side = self.trend_setup["side"]
        entry = self.trend_setup["entry"]
        sl = self.trend_setup["sl"]
        close = df["close"].iloc[i]
        hi = df["high"].iloc[i]
        lo = df["low"].iloc[i]

        # Check pullback touch
        touched = (side == 1 and lo <= entry) or (side == -1 and hi >= entry)
        if not touched:
            return

        fill_price = min(entry, df["open"].iloc[i]) if side == 1 else max(entry, df["open"].iloc[i])
        R = abs(fill_price - sl)
        if R <= 0:
            return

        _, trend_risk = self._compute_vol_targeted_risk(i, equity)
        self.current_trend_risk = trend_risk

        qty = trend_risk * equity / R
        qty = min(qty, equity * self.cfg.max_leverage * self.cfg.utilization / fill_price)

        tp1 = fill_price + side * 1.0 * R
        tp2 = fill_price + side * self.cfg.trend_tp2_R * R

        self.trend_state = dict(
            side=side, entry=fill_price, qty=qty, qty0=qty,
            sl=sl, R=R, tp1=tp1, tp2=tp2, tp1_done=False,
            open_i=i
        )
        self.trend_setup = None

    def _manage_trend_position(self, i: int):
        """Manage open trend position."""
        if self.trend_state is None:
            return

        df = self._df
        side = self.trend_state["side"]
        hi = df["high"].iloc[i]
        lo = df["low"].iloc[i]
        close = df["close"].iloc[i]
        op = df["open"].iloc[i]

        # Stop loss
        hit_sl = (side == 1 and lo <= self.trend_state["sl"]) or (side == -1 and hi >= self.trend_state["sl"])
        if hit_sl:
            sp = min(op, self.trend_state["sl"]) if side == 1 else max(op, self.trend_state["sl"])
            # Return exit signal
            self.trend_state = None
            self.last_trend_trade_time = i + self.cfg.trend_cooldown_hours
            return

        # Take profits
        if side == 1:
            if not self.trend_state["tp1_done"] and hi >= self.trend_state["tp1"]:
                self.trend_state["tp1_done"] = True
                self.trend_state["qty"] *= 0.5
                self.trend_state["sl"] = self.trend_state["entry"]  # Breakeven
            if self.trend_state["tp1_done"] and hi >= self.trend_state["tp2"]:
                self.trend_state = None
                self.last_trend_trade_time = i + self.cfg.trend_cooldown_hours
        else:
            if not self.trend_state["tp1_done"] and lo <= self.trend_state["tp1"]:
                self.trend_state["tp1_done"] = True
                self.trend_state["qty"] *= 0.5
                self.trend_state["sl"] = self.trend_state["entry"]
            if self.trend_state["tp1_done"] and lo <= self.trend_state["tp2"]:
                self.trend_state = None
                self.last_trend_trade_time = i + self.cfg.trend_cooldown_hours

        # Time stop
        if self.trend_state is not None and (i - self.trend_state["open_i"]) >= self.cfg.trend_time_stop_hours:
            self.trend_state = None
            self.last_trend_trade_time = i + self.cfg.trend_cooldown_hours

    def _check_grid_exit(self, i: int):
        """Check grid stop-out or regime exit."""
        if self.grid_state is None:
            return False

        df = self._df
        hi = df["high"].iloc[i]
        lo = df["low"].iloc[i]
        op = df["open"].iloc[i]
        close = df["close"].iloc[i]

        # Hard stop
        if lo <= self.grid_state["stop_lo"] or hi >= self.grid_state["stop_hi"]:
            self.grid_state = None
            self.last_grid_stop_time = i
            return True

        # Regime exit
        if self.cfg.grid_regime_exit and self.regime in (1, -1):
            self.grid_state = None
            self.last_grid_stop_time = i
            return True

        # Max age / drift
        if all(L["st"] == 0 for L in self.grid_state["levels"]):
            age = i - self.grid_state["born"]
            drift = abs(close - self.grid_state["center"])
            if age >= self.cfg.grid_max_age_hours or drift > self.cfg.grid_drift_frac * self.grid_state["W"]:
                self.grid_state = None
                return True

        return False

    def generate_signals(self, market_data: MarketData) -> List[Signal]:
        """Generate signals for the current bar."""
        # This is called per bar in live trading
        # For backtesting, we use the run_backtest method directly
        return []

    def run_backtest(self, df: pd.DataFrame) -> Dict:
        """Run full backtest on historical data."""
        self.update_data(df)
        n = len(df)
        warm = 200  # Need more warmup for EMA200, ADX, vol_median

        cash = self.cfg.starting_capital
        equity = cash
        peak = cash
        max_dd = 0.0

        grid_pnl = 0.0
        trend_pnl = 0.0
        fees = 0.0

        stats = dict(
            grid_rt=0, grid_stops=0, regime_exits=0,
            trend_trades=0, trend_wins=0, trend_stops=0,
            liq=False
        )
        eq_curve = []

        for i in range(warm, n):
            op = df["open"].iloc[i]
            hi = df["high"].iloc[i]
            lo = df["low"].iloc[i]
            cl = df["close"].iloc[i]

            # Update regime
            self._update_regime(i)

            # Intrabar phases
            phases = ("low", "high") if cl >= op else ("high", "low")

            # --- Grid management ---
            if self.grid_state is not None:
                for ph in phases:
                    # Entries
                    for L in self.grid_state["levels"]:
                        if L["st"] == 0:
                            if ph == "low" and L["side"] == 1 and lo <= L["p"]:
                                fp = min(L["p"], op)
                            elif ph == "high" and L["side"] == -1 and hi >= L["p"]:
                                fp = max(L["p"], op)
                            else:
                                continue
                            L.update(st=1, entry=fp, qty=L["q"] / fp, ob=i)
                            fees += self.cfg.maker_fee * L["q"]

                    # Exits (TP)
                    for L in self.grid_state["levels"]:
                        if L["st"] == 1:
                            if (ph == "high" and L["side"] == 1 and hi >= L["tp"]) or \
                               (ph == "low" and L["side"] == -1 and lo <= L["tp"]):
                                grid_pnl += L["side"] * (L["tp"] - L["entry"]) * L["qty"]
                                fees += self.cfg.maker_fee * L["tp"] * L["qty"]
                                L["st"] = 0
                                stats["grid_rt"] += 1

                # Check grid exit conditions
                _gs = self.grid_state
                if self._check_grid_exit(i):
                    # Flatten at stop price
                    if _gs is not None:
                        for L in _gs["levels"]:
                            if L["st"] == 1:
                                ex = _gs["stop_lo"] if lo <= _gs["stop_lo"] else _gs["stop_hi"]
                                ex = ex * (1 - self.cfg.slippage) if L["side"] == 1 else ex * (1 + self.cfg.slippage)
                                grid_pnl += L["side"] * (ex - L["entry"]) * L["qty"]
                                fees += self.cfg.taker_fee * ex * L["qty"]
                    stats["grid_stops"] += 1
                    if self.regime in (1, -1):
                        stats["regime_exits"] += 1
                    self.grid_state = None

            # --- Trend setup ---
            if self.trend_state is None and i >= self.last_trend_trade_time:
                self._update_trend_setup(i)
                if self.trend_setup is None:
                    setup = self._check_trend_setup(i)
                    if setup:
                        self.trend_setup = setup
                elif self.trend_setup["armed"]:
                    self._enter_trend_trade(i, equity)

            # --- Trend position management ---
            if self.trend_state is not None:
                self._manage_trend_position(i)

            # --- Funding every 8h ---
            if i % 8 == 0:
                if self.grid_state is not None:
                    for L in self.grid_state["levels"]:
                        if L["st"] == 1:
                            grid_pnl -= L["side"] * self.cfg.funding_rate * L["entry"] * L["qty"]
                if self.trend_state is not None:
                    trend_pnl -= self.trend_state["side"] * self.cfg.funding_rate * self.trend_state["entry"] * self.trend_state["qty"]

            # --- Deploy new grid ---
            if self.grid_state is None and self.trend_state is None:
                if self._check_grid_allowed(i):
                    self._deploy_grid(i, equity)

            # --- Mark to market & liquidation ---
            unreal = 0.0
            notional = 0.0
            worst_loss = 0.0

            if self.grid_state is not None:
                for L in self.grid_state["levels"]:
                    if L["st"] == 1:
                        unreal += L["side"] * (cl - L["entry"]) * L["qty"]
                        notional += cl * L["qty"]
                        if L["side"] == 1:
                            worst_loss += (lo - cl) * L["qty"]
                        else:
                            worst_loss += (cl - hi) * L["qty"]

            if self.trend_state is not None:
                unreal += self.trend_state["side"] * (cl - self.trend_state["entry"]) * self.trend_state["qty"]
                notional += cl * self.trend_state["qty"]
                if self.trend_state["side"] == 1:
                    worst_loss += (lo - cl) * self.trend_state["qty"]
                else:
                    worst_loss += (cl - hi) * self.trend_state["qty"]

            equity = cash + unreal + grid_pnl + trend_pnl - fees

            if notional > 0 and equity + worst_loss <= self.cfg.mmr * notional:
                stats["liq"] = True
                equity = 0.0
                eq_curve.extend([0.0] * (n - i))
                break

            eq_curve.append(equity)
            peak = max(peak, equity)
            max_dd = max(max_dd, (peak - equity) / peak)

        # Close remaining at final close
        cl = df["close"].iloc[-1]
        if self.grid_state is not None and not stats["liq"]:
            for L in self.grid_state["levels"]:
                if L["st"] == 1:
                    grid_pnl += L["side"] * (cl - L["entry"]) * L["qty"] - self.cfg.taker_fee * cl * L["qty"]
        if self.trend_state is not None and not stats["liq"]:
            trend_pnl += self.trend_state["side"] * (cl - self.trend_state["entry"]) * self.trend_state["qty"] - self.cfg.taker_fee * cl * self.trend_state["qty"]

        final = 0.0 if stats["liq"] else cash + grid_pnl + trend_pnl - fees

        stats["trend_winrate"] = (stats["trend_wins"] / stats["trend_trades"]) if stats["trend_trades"] else np.nan

        return dict(
            final=final,
            ret=final / self.cfg.starting_capital - 1,
            max_dd=max_dd,
            grid_pnl=grid_pnl,
            trend_pnl=trend_pnl,
            fees=fees,
            bh=df["close"].iloc[-1] / df["close"].iloc[warm] - 1,
            **stats,
            equity=eq_curve[::24]  # Daily snapshots
        )


def create_hybrid_v2_config(**kwargs) -> HybridV2Config:
    """Factory for HybridV2Config with overrides."""
    return HybridV2Config(**kwargs)


def run_hybrid_v2_backtest(df: pd.DataFrame, config: Optional[HybridV2Config] = None, symbol: str = "BTCUSDT") -> Dict:
    """Convenience function to run hybrid v2 backtest."""
    if config is None:
        config = HybridV2Config()
    strat = HybridV2Strategy(config, symbol)
    return strat.run_backtest(df)