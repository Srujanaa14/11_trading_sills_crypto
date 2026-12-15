"""
Futures Risk Manager for Crypto Futures.
Adapted from day-trader-skill's trader-risk.
Handles position sizing, leverage, correlation, drawdown limits.
"""
import logging
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, field
from enum import Enum
from datetime import datetime, timezone, timedelta
import pandas as pd
import numpy as np

from data.regime import Regime
from data.symbols import SymbolInfo
from skills.entry import EntryOrder, EntrySignal
from skills.exit import Position, ExitSignal

logger = logging.getLogger(__name__)


class RiskAction(Enum):
    """Risk management actions."""
    ALLOW = "allow"
    REDUCE_SIZE = "reduce_size"
    REJECT = "reject"
    FLATTEN_ALL = "flatten_all"
    REDUCE_LEVERAGE = "reduce_leverage"


@dataclass
class RiskLimits:
    """Risk limits configuration."""
    # Per-position
    max_position_pct: float = 0.02          # 2% equity per position
    max_leverage: int = 10                   # Max leverage (locked at 10x)
    default_leverage: int = 10               # Default leverage (locked at 10x)
    min_leverage: int = 1                    # Min leverage

    # Portfolio
    max_portfolio_risk_pct: float = 0.06     # 6% total portfolio risk
    max_correlated_risk_pct: float = 0.03    # 3% in correlated assets
    max_sector_exposure_pct: float = 0.10    # 10% per sector (not used for crypto)
    max_single_symbol_pct: float = 0.05      # 5% in single symbol

    # Drawdown
    max_daily_drawdown_pct: float = 0.03     # 3% daily DD limit
    max_weekly_drawdown_pct: float = 0.05    # 5% weekly DD limit
    max_total_drawdown_pct: float = 0.10     # 10% total DD limit
    dd_recovery_pct: float = 0.5             # Resume at 50% recovery

    # Correlation
    correlation_threshold: float = 0.7       # Correlation threshold
    correlation_window: int = 168            # 1 week of hourly bars

    # Leverage utilization
    max_leverage_utilization: float = 0.5    # 50% of available margin
    margin_call_buffer: float = 0.2          # 20% buffer before margin call

    # Position limits
    max_open_positions: int = 10
    max_positions_per_regime: Dict[Regime, int] = field(default_factory=lambda: {
        Regime.RANGE: 5,
        Regime.TREND_UP: 3,
        Regime.TREND_DOWN: 3,
        Regime.NEUTRAL: 2
    })

    # Time-based
    min_time_between_trades_sec: int = 60    # Min 60s between trades same symbol
    cooldown_after_loss_sec: int = 300       # 5 min cooldown after stop loss

    # Funding
    max_funding_cost_pct: float = 0.001      # 0.1% max funding cost per day


@dataclass
class RiskMetrics:
    """Current risk metrics."""
    equity: float = 0
    used_margin: float = 0
    free_margin: float = 0
    margin_ratio: float = 0
    daily_pnl: float = 0
    daily_pnl_pct: float = 0
    weekly_pnl: float = 0
    weekly_pnl_pct: float = 0
    total_pnl: float = 0
    total_pnl_pct: float = 0
    max_drawdown_pct: float = 0
    current_drawdown_pct: float = 0
    open_positions: int = 0
    leverage_utilization: float = 0
    correlated_exposure: float = 0


@dataclass
class PositionRisk:
    """Risk assessment for a position."""
    symbol: str
    action: RiskAction
    max_quantity: float
    recommended_leverage: int
    risk_pct: float
    margin_required: float
    reason: str
    warnings: List[str] = field(default_factory=list)


class FuturesRiskManager:
    """
    Comprehensive risk management for Binance USDT-M futures.
    Features:
    - Position sizing based on equity risk
    - Leverage management with utilization caps
    - Correlation-based exposure limits
    - Drawdown circuit breakers
    - Regime-aware position limits
    - Funding cost monitoring
    """

    def __init__(
        self,
        client,  # BinanceClient
        universe,  # SymbolUniverse
        budget_manager,  # FuturesBudgetManager
        config: Optional[RiskLimits] = None
    ):
        self.client = client
        self.universe = universe
        self.budget_manager = budget_manager
        self.config = config or RiskLimits()

        # State
        self._equity_history: List[Tuple[datetime, float]] = []
        self._daily_start_equity: float = 0
        self._weekly_start_equity: float = 0
        self._peak_equity: float = 0
        self._last_trade_time: Dict[str, datetime] = {}
        self._cooldown_until: Dict[str, datetime] = {}
        self._correlation_matrix: Optional[pd.DataFrame] = None
        self._correlation_updated: Optional[datetime] = None

        # Metrics
        self._metrics = RiskMetrics()

    def initialize(self, equity: float):
        """Initialize with starting equity."""
        self._daily_start_equity = equity
        self._weekly_start_equity = equity
        self._peak_equity = equity
        self._equity_history.append((datetime.now(timezone.utc), equity))
        self._update_metrics()

    def update_equity(self, equity: float):
        """Update current equity and check drawdown limits."""
        now = datetime.now(timezone.utc)
        self._equity_history.append((now, equity))
        self._peak_equity = max(self._peak_equity, equity)

        # Check daily/weekly reset
        if self._equity_history:
            first = self._equity_history[0][0]
            if (now - first).days >= 1:
                self._daily_start_equity = equity
            if (now - first).days >= 7:
                self._weekly_start_equity = equity

        self._update_metrics()
        self._check_drawdown_circuit_breakers()

        # Clean old history (keep 30 days)
        cutoff = now - timedelta(days=30)
        self._equity_history = [(t, e) for t, e in self._equity_history if t > cutoff]

    def _update_metrics(self):
        """Update risk metrics from exchange."""
        try:
            account = self.client.get_account_info()
            self._metrics.equity = float(account.get("totalWalletBalance", 0))
            self._metrics.used_margin = float(account.get("totalPositionInitialMargin", 0))
            self._metrics.free_margin = float(account.get("availableBalance", 0))

            if self._metrics.equity > 0:
                self._metrics.margin_ratio = self._metrics.used_margin / self._metrics.equity
                self._metrics.leverage_utilization = self._metrics.used_margin / self._metrics.equity

            # PnL
            self._metrics.daily_pnl = self._metrics.equity - self._daily_start_equity
            self._metrics.daily_pnl_pct = self._metrics.daily_pnl / self._daily_start_equity if self._daily_start_equity > 0 else 0
            self._metrics.weekly_pnl = self._metrics.equity - self._weekly_start_equity
            self._metrics.weekly_pnl_pct = self._metrics.weekly_pnl / self._weekly_start_equity if self._weekly_start_equity > 0 else 0
            self._metrics.total_pnl = self._metrics.equity - self._equity_history[0][1] if self._equity_history else 0
            self._metrics.total_pnl_pct = self._metrics.total_pnl / self._equity_history[0][1] if self._equity_history else 0

            # Drawdown
            if self._peak_equity > 0:
                self._metrics.current_drawdown_pct = (self._peak_equity - self._metrics.equity) / self._peak_equity
            self._metrics.max_drawdown_pct = max(self._metrics.max_drawdown_pct, self._metrics.current_drawdown_pct)

            # Position count
            positions = self.client.get_position_info()
            self._metrics.open_positions = sum(1 for p in positions if float(p.get("positionAmt", 0)) != 0)

        except Exception as e:
            logger.error(f"Error updating risk metrics: {e}")

    def _check_drawdown_circuit_breakers(self):
        """Check and trigger circuit breakers."""
        dd = self._metrics.current_drawdown_pct

        if dd >= self.config.max_total_drawdown_pct:
            logger.critical(f"MAX TOTAL DRAWDOWN HIT: {dd:.2%} >= {self.config.max_total_drawdown_pct:.2%}")
            # Trigger FLATTEN_ALL via callback
        elif dd >= self.config.max_weekly_drawdown_pct:
            logger.warning(f"WEEKLY DRAWDOWN LIMIT: {dd:.2%} >= {self.config.max_weekly_drawdown_pct:.2%}")
        elif dd >= self.config.max_daily_drawdown_pct:
            logger.warning(f"DAILY DRAWDOWN LIMIT: {dd:.2%} >= {self.config.max_daily_drawdown_pct:.2%}")

    def assess_position(
        self,
        symbol: str,
        entry_price: float,
        stop_loss: float,
        direction: int,
        signal: EntrySignal,
        regime: Regime,
        atr: float,
        equity: Optional[float] = None
    ) -> PositionRisk:
        """
        Assess risk for a new position.
        Returns PositionRisk with sizing and leverage recommendations.
        """
        if equity is None:
            equity = self._metrics.equity

        info = self.universe.get_info(symbol)
        if not info:
            return PositionRisk(
                symbol=symbol,
                action=RiskAction.REJECT,
                max_quantity=0,
                recommended_leverage=1,
                risk_pct=0,
                margin_required=0,
                reason="Symbol not in universe"
            )

        warnings = []

        # 1. Check cooldown
        if symbol in self._cooldown_until:
            if datetime.now(timezone.utc) < self._cooldown_until[symbol]:
                return PositionRisk(
                    symbol=symbol,
                    action=RiskAction.REJECT,
                    max_quantity=0,
                    recommended_leverage=1,
                    risk_pct=0,
                    margin_required=0,
                    reason=f"Cooldown active until {self._cooldown_until[symbol]}"
                )

        # 2. Check min time between trades
        if symbol in self._last_trade_time:
            elapsed = (datetime.now(timezone.utc) - self._last_trade_time[symbol]).total_seconds()
            if elapsed < self.config.min_time_between_trades_sec:
                return PositionRisk(
                    symbol=symbol,
                    action=RiskAction.REJECT,
                    max_quantity=0,
                    recommended_leverage=1,
                    risk_pct=0,
                    margin_required=0,
                    reason=f"Min trade interval not met ({elapsed:.0f}s < {self.config.min_time_between_trades_sec}s)"
                )

        # 3. Check max positions
        if self._metrics.open_positions >= self.config.max_open_positions:
            return PositionRisk(
                symbol=symbol,
                action=RiskAction.REJECT,
                max_quantity=0,
                recommended_leverage=1,
                risk_pct=0,
                margin_required=0,
                reason=f"Max open positions reached ({self._metrics.open_positions})"
            )

        # 4. Check regime-specific position limits
        regime_positions = self._count_positions_by_regime(regime)
        max_regime = self.config.max_positions_per_regime.get(regime, 2)
        if regime_positions >= max_regime:
            return PositionRisk(
                symbol=symbol,
                action=RiskAction.REJECT,
                max_quantity=0,
                recommended_leverage=1,
                risk_pct=0,
                margin_required=0,
                reason=f"Max positions for regime {regime.name} reached ({regime_positions}/{max_regime})"
            )

        # 5. Calculate position size based on risk
        R = abs(entry_price - stop_loss)
        if R == 0:
            return PositionRisk(
                symbol=symbol,
                action=RiskAction.REJECT,
                max_quantity=0,
                recommended_leverage=1,
                risk_pct=0,
                margin_required=0,
                reason="Invalid stop loss (R=0)"
            )

        # Risk per trade
        risk_amount = equity * self.config.max_position_pct
        qty_by_risk = risk_amount / R

        # 6. Check leverage constraints
        notional = qty_by_risk * entry_price
        max_leverage = min(self.config.max_leverage, info.max_leverage)
        min_margin = notional / max_leverage

        # Use default leverage but respect max utilization
        target_leverage = min(self.config.default_leverage, max_leverage)
        margin_needed = notional / target_leverage

        # Check margin availability
        if margin_needed > self._metrics.free_margin * self.config.max_leverage_utilization:
            # Reduce size to fit margin
            max_notional = self._metrics.free_margin * self.config.max_leverage_utilization * target_leverage
            qty_by_risk = max_notional / entry_price
            margin_needed = max_notional / target_leverage
            warnings.append("Size reduced due to margin constraints")

        # 7. Check single symbol exposure
        current_exposure = self._get_symbol_exposure(symbol)
        new_exposure = current_exposure + notional
        max_symbol_exposure = equity * self.config.max_single_symbol_pct

        if new_exposure > max_symbol_exposure:
            # Reduce to fit
            allowed_notional = max_symbol_exposure - current_exposure
            if allowed_notional <= 0:
                return PositionRisk(
                    symbol=symbol,
                    action=RiskAction.REJECT,
                    max_quantity=0,
                    recommended_leverage=1,
                    risk_pct=0,
                    margin_required=0,
                    reason=f"Max symbol exposure reached"
                )
            qty_by_risk = allowed_notional / entry_price
            margin_needed = (qty_by_risk * entry_price) / target_leverage
            warnings.append("Size reduced due to single symbol exposure limit")

        # 8. Check correlated exposure
        correlated_exposure = self._get_correlated_exposure(symbol, equity)
        max_correlated = equity * self.config.max_correlated_risk_pct
        if correlated_exposure + notional > max_correlated:
            allowed_notional = max_correlated - correlated_exposure
            if allowed_notional <= 0:
                warnings.append("Correlated exposure limit reached")
            else:
                qty_by_risk = min(qty_by_risk, allowed_notional / entry_price)
                margin_needed = (qty_by_risk * entry_price) / target_leverage
                warnings.append("Size reduced due to correlated exposure limit")

        # 9. Apply lot size and min qty
        qty_by_risk = round(qty_by_risk / info.step_size) * info.step_size
        qty_by_risk = max(qty_by_risk, info.min_qty)

        # Recalculate with final qty
        final_notional = qty_by_risk * entry_price
        final_margin = final_notional / target_leverage
        final_risk_pct = (qty_by_risk * R) / equity if equity > 0 else 0

        # 10. Final validation
        if qty_by_risk < info.min_qty:
            return PositionRisk(
                symbol=symbol,
                action=RiskAction.REJECT,
                max_quantity=0,
                recommended_leverage=1,
                risk_pct=0,
                margin_required=0,
                reason=f"Quantity below minimum ({qty_by_risk} < {info.min_qty})"
            )

        if final_risk_pct > self.config.max_position_pct * 1.1:  # 10% buffer
            return PositionRisk(
                symbol=symbol,
                action=RiskAction.REJECT,
                max_quantity=0,
                recommended_leverage=1,
                risk_pct=0,
                margin_required=0,
                reason=f"Risk exceeds limit ({final_risk_pct:.2%} > {self.config.max_position_pct:.2%})"
            )

        return PositionRisk(
            symbol=symbol,
            action=RiskAction.ALLOW,
            max_quantity=qty_by_risk,
            recommended_leverage=target_leverage,
            risk_pct=final_risk_pct,
            margin_required=final_margin,
            reason="Position approved",
            warnings=warnings
        )

    def _count_positions_by_regime(self, regime: Regime) -> int:
        """Count open positions in a regime."""
        try:
            positions = self.client.get_position_info()
            count = 0
            for p in positions:
                amt = float(p.get("positionAmt", 0))
                if amt != 0:
                    sym = p.get("symbol")
                    # Get regime for symbol (simplified - would need regime detector)
                    # For now just count all
                    count += 1
            return count
        except Exception:
            return 0

    def _get_symbol_exposure(self, symbol: str) -> float:
        """Get current notional exposure for a symbol."""
        try:
            positions = self.client.get_position_info(symbol)
            for p in positions:
                amt = float(p.get("positionAmt", 0))
                if amt != 0:
                    return abs(amt) * float(p.get("markPrice", 0))
        except Exception:
            pass
        return 0

    def _get_correlated_exposure(self, symbol: str, equity: float) -> float:
        """Get exposure to correlated symbols."""
        # Update correlation matrix if needed
        self._update_correlation_matrix()

        if self._correlation_matrix is None or symbol not in self._correlation_matrix.columns:
            return 0

        try:
            positions = self.client.get_position_info()
            correlated_exposure = 0

            for p in positions:
                amt = float(p.get("positionAmt", 0))
                if amt == 0:
                    continue
                other_sym = p.get("symbol")
                if other_sym == symbol or other_sym not in self._correlation_matrix.columns:
                    continue

                corr = self._correlation_matrix.loc[symbol, other_sym]
                if abs(corr) >= self.config.correlation_threshold:
                    notional = abs(amt) * float(p.get("markPrice", 0))
                    correlated_exposure += notional

            return correlated_exposure
        except Exception:
            return 0

    def _update_correlation_matrix(self):
        """Update correlation matrix for all symbols."""
        now = datetime.now(timezone.utc)
        if (self._correlation_updated and
            (now - self._correlation_updated).total_seconds() < 3600):  # Update hourly
            return

        try:
            symbols = self.universe.get_all_symbols()[:20]  # Limit to top 20
            if len(symbols) < 2:
                return

            # Get returns for each symbol
            returns = {}
            for sym in symbols:
                df = self.client.get_klines_df(sym, "1h", limit=self.config.correlation_window + 1)
                if len(df) > self.config.correlation_window:
                    ret = df["close"].pct_change().dropna()
                    returns[sym] = ret.values[-self.config.correlation_window:]

            if len(returns) >= 2:
                # Align lengths
                min_len = min(len(v) for v in returns.values())
                aligned = {k: v[-min_len:] for k, v in returns.items()}
                df_returns = pd.DataFrame(aligned)
                self._correlation_matrix = df_returns.corr()
                self._correlation_updated = now

        except Exception as e:
            logger.error(f"Error updating correlation matrix: {e}")

    def check_position_risk(self, position: Position, current_price: float) -> List[str]:
        """Check risk for an open position. Returns warnings."""
        warnings = []

        # Check unrealized loss
        pnl_pct = position.unrealized_pnl_pct(current_price)
        if pnl_pct < -self.config.max_position_pct * 2:
            warnings.append(f"Position loss exceeds 2x risk limit: {pnl_pct:.2%}")

        # Check margin ratio
        if self._metrics.margin_ratio > (1 - self.config.margin_call_buffer):
            warnings.append(f"Margin ratio critical: {self._metrics.margin_ratio:.2%}")

        # Check funding cost
        if position.funding_rate != 0:
            daily_funding = position.funding_rate * 3  # 3 fundings per day
            if daily_funding > self.config.max_funding_cost_pct:
                warnings.append(f"High funding cost: {daily_funding:.4%} per day")

        # Check hold time
        hold_hours = (datetime.now(timezone.utc) - position.entry_time).total_seconds() / 3600
        if hold_hours > 168:  # 1 week
            warnings.append(f"Position held for {hold_hours:.1f} hours")

        return warnings

    def trigger_cooldown(self, symbol: str, reason: str = "Stop loss hit"):
        """Trigger cooldown for a symbol after a loss."""
        self._cooldown_until[symbol] = datetime.now(timezone.utc) + timedelta(
            seconds=self.config.cooldown_after_loss_sec
        )
        logger.warning(f"Cooldown triggered for {symbol}: {reason}")

    def record_trade(self, symbol: str):
        """Record trade time for rate limiting."""
        self._last_trade_time[symbol] = datetime.now(timezone.utc)

    def get_metrics(self) -> RiskMetrics:
        """Get current risk metrics."""
        return self._metrics

    def get_drawdown_status(self) -> Dict:
        """Get drawdown circuit breaker status."""
        dd = self._metrics.current_drawdown_pct
        return {
            "current_drawdown_pct": dd,
            "max_drawdown_pct": self._metrics.max_drawdown_pct,
            "daily_pnl_pct": self._metrics.daily_pnl_pct,
            "weekly_pnl_pct": self._metrics.weekly_pnl_pct,
            "daily_limit": self.config.max_daily_drawdown_pct,
            "weekly_limit": self.config.max_weekly_drawdown_pct,
            "total_limit": self.config.max_total_drawdown_pct,
            "daily_breached": dd >= self.config.max_daily_drawdown_pct,
            "weekly_breached": dd >= self.config.max_weekly_drawdown_pct,
            "total_breached": dd >= self.config.max_total_drawdown_pct,
            "recovery_target": self._peak_equity * (1 - self.config.max_total_drawdown_pct * self.config.dd_recovery_pct)
        }

    def should_flatten_all(self) -> bool:
        """Check if all positions should be flattened."""
        return self._metrics.current_drawdown_pct >= self.config.max_total_drawdown_pct

    def can_open_new_positions(self) -> Tuple[bool, str]:
        """Check if new positions can be opened."""
        if self.should_flatten_all():
            return False, "Total drawdown limit breached - flatten all"

        if self._metrics.current_drawdown_pct >= self.config.max_daily_drawdown_pct:
            return False, "Daily drawdown limit breached"

        if self._metrics.open_positions >= self.config.max_open_positions:
            return False, f"Max open positions ({self.config.max_open_positions}) reached"

        if self._metrics.margin_ratio > (1 - self.config.margin_call_buffer):
            return False, "Margin ratio too high"

        return True, "OK"


    # ------------------------------------------------------------------
    # Legacy-compatible interface used by engine.py
    # ------------------------------------------------------------------
    def set_portfolio_value(self, equity: float):
        """Legacy: initialise portfolio value / peak for drawdown tracking."""
        self._peak_equity = equity
        self._equity_history.append((datetime.now(timezone.utc), equity))

    def check_all_limits(self, equity: float, positions):
        """Legacy: return list of limit violations (dicts with 'type'/'symbol')."""
        violations = []
        for pos in positions or []:
            sym = getattr(pos, "symbol", pos.get("symbol", "?") if isinstance(pos, dict) else "?")
            amt = getattr(pos, "positionAmt", None)
            if amt is None and isinstance(pos, dict):
                amt = pos.get("positionAmt")
            if amt is not None and float(amt) != 0:
                violations.append({"type": "max_open_positions", "symbol": sym})
        # Only flag insufficient equity when positions are actually open.
        # With zero positions and zero equity there is nothing at risk, and
        # warning on every bar just floods the log (observed in paper mode
        # before the portfolio balance was seeded).
        if equity <= 0 and positions:
            violations.append({"type": "insufficient_equity", "symbol": "Portfolio"})
        return violations

    def check_risk(self, symbol: str, side: str, entry_price: float,
                   stop_loss: Optional[float], equity: float, positions) -> PositionRisk:
        """
        Simplified risk check for engine integration.
        Returns PositionRisk with action (ALLOW/REJECT), max_quantity, recommended_leverage.
        """
        # Determine direction from side
        direction = 1 if side.lower() == "long" else -1

        # Default ATR if not available (1% of entry price)
        atr = (entry_price - stop_loss) if stop_loss else entry_price * 0.01

        effective_sl = stop_loss or (entry_price * (0.98 if direction > 0 else 1.02))

        # Paper mode: size directly from the risk limits. The engine now
        # shares a real client/universe even in paper mode, so detect paper
        # by the absence of live credentials instead of None checks.
        is_paper = getattr(self, "paper_mode", False) or self.client is None
        # Client created with empty keys in paper mode has no api_key attribute
        # or an empty one; treat that as paper.
        if not is_paper and self.client is not None:
            api_key = getattr(self.client, "api_key", None)
            if api_key is not None and str(api_key).strip() == "":
                is_paper = True
        if is_paper:
            if equity <= 0:
                return PositionRisk(symbol=symbol, action=RiskAction.REJECT,
                                    max_quantity=0, recommended_leverage=10, risk_pct=0,
                                    margin_required=0, reason="Insufficient equity")
            r = abs(entry_price - effective_sl)
            if r <= 0:
                return PositionRisk(symbol=symbol, action=RiskAction.REJECT,
                                    max_quantity=0, recommended_leverage=10, risk_pct=0,
                                    margin_required=0, reason="Invalid stop loss (R=0)")
            qty = equity * self.config.max_position_pct / r
            notional = qty * entry_price
            max_notional = equity * self.config.max_single_symbol_pct
            if notional > max_notional:
                qty = max_notional / entry_price
                notional = max_notional
            leverage = min(10, self.config.max_leverage)  # locked at 10x
            return PositionRisk(
                symbol=symbol, action=RiskAction.ALLOW, max_quantity=qty,
                recommended_leverage=leverage,
                risk_pct=(qty * r) / equity if equity > 0 else 0,
                margin_required=notional / leverage,
                reason="Position approved (paper risk check)",
            )

        # Default regime (would need regime detector in production)
        from data.regime import Regime
        regime = Regime.NEUTRAL

        # Create a mock EntrySignal for the assessment
        from skills.entry import EntrySignal
        mock_signal = EntrySignal.TREND_BREAKOUT

        return self.assess_position(
            symbol=symbol,
            entry_price=entry_price,
            stop_loss=effective_sl,
            direction=direction,
            signal=mock_signal,
            regime=regime,
            atr=atr,
            equity=equity
        )

    def validate_entry(self, order, equity: float) -> bool:
        """Validate an entry order (used by RegimeAwareEntryTimer.process_setups).

        Wraps check_risk using the order's symbol/side/entry/stop. Returns
        True when the risk check allows the position. Paper mode routes
        through the paper branch of check_risk automatically.
        """
        try:
            side = "long" if getattr(order, "direction", 1) == 1 else "short"
            risk = self.check_risk(
                symbol=order.symbol,
                side=side,
                entry_price=float(order.entry_price),
                stop_loss=float(order.stop_loss) if getattr(order, "stop_loss", None) is not None else None,
                equity=float(equity),
                positions=None,
            )
            return risk.action == RiskAction.ALLOW
        except Exception as e:
            logger.error(f"validate_entry failed for {getattr(order, 'symbol', '?')}: {e}")
            return False

    def check_order(self, symbol: str, side: str, size: float, price: float,
                    equity: float, positions):
        """Legacy: return (allowed, reason) for a prospective order."""
        try:
            notional = abs(size) * float(price)
        except (TypeError, ValueError):
            notional = 0.0
        max_sym = equity * float(self.config.max_single_symbol_pct)
        if notional > max_sym:
            return False, f"Single-symbol exposure limit ({notional:.2f} > {max_sym:.2f})"
        if equity <= 0:
            return False, "Insufficient equity"
        if self._metrics.open_positions >= self.config.max_open_positions:
            return False, f"Max open positions ({self.config.max_open_positions}) reached"
        return True, "OK"


def create_risk_manager_from_config(
    client,
    universe,
    budget_manager,
    config: Dict,
    paper_mode: bool = False
) -> FuturesRiskManager:
    """Factory function to create risk manager from config."""
    risk_cfg = config.get("risk", {})
    cfg = RiskLimits(
        max_position_pct=risk_cfg.get("max_position_pct", 0.02),
        max_leverage=risk_cfg.get("max_leverage", 10),
        default_leverage=risk_cfg.get("default_leverage", 10),
        min_leverage=risk_cfg.get("min_leverage", 1),
        max_portfolio_risk_pct=risk_cfg.get("max_portfolio_risk_pct", 0.06),
        max_correlated_risk_pct=risk_cfg.get("max_correlated_risk_pct", 0.03),
        max_single_symbol_pct=risk_cfg.get("max_single_symbol_pct", 0.05),
        max_daily_drawdown_pct=risk_cfg.get("max_daily_drawdown_pct", 0.03),
        max_weekly_drawdown_pct=risk_cfg.get("max_weekly_drawdown_pct", 0.05),
        max_total_drawdown_pct=risk_cfg.get("max_total_drawdown_pct", 0.10),
        dd_recovery_pct=risk_cfg.get("dd_recovery_pct", 0.5),
        correlation_threshold=risk_cfg.get("correlation_threshold", 0.7),
        correlation_window=risk_cfg.get("correlation_window", 168),
        max_leverage_utilization=risk_cfg.get("max_leverage_utilization", 0.5),
        margin_call_buffer=risk_cfg.get("margin_call_buffer", 0.2),
        max_open_positions=risk_cfg.get("max_open_positions", 10),
        min_time_between_trades_sec=risk_cfg.get("min_time_between_trades_sec", 60),
        cooldown_after_loss_sec=risk_cfg.get("cooldown_after_loss_sec", 300),
        max_funding_cost_pct=risk_cfg.get("max_funding_cost_pct", 0.001)
    )
    manager = FuturesRiskManager(client, universe, budget_manager, cfg)
    manager.paper_mode = paper_mode
    return manager


# Backward-compatibility aliases for legacy imports
RiskManager = FuturesRiskManager
RiskConfig = RiskLimits
RiskLimit = RiskLimits
RiskLimitType = RiskAction
PositionSizer = FuturesRiskManager
PositionSizingMethod = RiskAction