"""
Futures Budget Manager for Crypto Futures.
Adapted from day-trader-skill's trader-budget.
Handles capital allocation, position budgeting, compound interest.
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
from skills.exit import Position
from skills.risk import RiskMetrics

logger = logging.getLogger(__name__)


class BudgetAction(Enum):
    """Budget allocation actions."""
    ALLOCATE = "allocate"
    REALLOCATE = "reallocate"
    WITHDRAW = "withdraw"
    REINVEST = "reinvest"
    RESERVE = "reserve"


@dataclass
class BudgetConfig:
    """Budget management configuration."""
    # Capital allocation
    reserve_pct: float = 0.10           # 10% cash reserve
    max_allocation_pct: float = 0.90    # 90% max allocated

    # Regime budgets
    regime_budget_pct: Dict[Regime, float] = field(default_factory=lambda: {
        Regime.RANGE: 0.40,        # 40% for grid trading
        Regime.TREND_UP: 0.30,     # 30% for long trends
        Regime.TREND_DOWN: 0.20,   # 20% for short trends
        Regime.NEUTRAL: 0.10       # 10% for neutral
    })

    # Strategy budgets
    strategy_budget_pct: Dict[str, float] = field(default_factory=lambda: {
        "grid": 0.45,
        "trend_pullback": 0.30,
        "trend_breakout": 0.15,
        "oversold_bounce": 0.05,
        "flag_continuation": 0.05
    })

    # Rebalancing
    rebalance_threshold_pct: float = 0.05   # 5% drift triggers rebalance
    rebalance_interval_hours: int = 24      # Daily rebalance check
    min_rebalance_interval_hours: int = 4   # Min 4h between rebalances

    # Compound growth
    compound_profits: bool = True           # Reinforce profits
    compound_threshold_pct: float = 0.05    # Reinvest when >5% profit
    max_compound_leverage: int = 15         # Max leverage with compounding

    # Risk budget
    risk_budget_per_trade_pct: float = 0.02  # 2% per trade
    max_daily_risk_pct: float = 0.06         # 6% daily risk budget
    risk_budget_recovery_hours: int = 24     # Risk budget resets daily

    # Withdrawal
    auto_withdraw_pct: float = 0.0          # Auto-withdraw % of profits (0=disabled)
    withdraw_threshold: float = 1000        # Min profit to withdraw
    withdraw_interval_days: int = 7         # Weekly withdrawal check

    # Emergency
    emergency_reserve_pct: float = 0.05     # 5% emergency reserve
    margin_call_reserve_pct: float = 0.15   # 15% reserve for margin calls


@dataclass
class Allocation:
    """Capital allocation for a strategy/regime/symbol."""
    category: str           # "regime", "strategy", "symbol"
    key: str                # Regime name, strategy name, or symbol
    allocated: float        # Allocated capital
    used: float            # Currently used
    available: float       # Available for new positions
    target_pct: float      # Target allocation %
    actual_pct: float      # Actual allocation %
    last_rebalance: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


# Backward-compatibility aliases
CapitalAllocation = Allocation
AllocationStrategy = Allocation


@dataclass
class BudgetState:
    """Current budget state."""
    total_equity: float = 0
    cash_reserve: float = 0
    emergency_reserve: float = 0
    margin_call_reserve: float = 0
    allocated_capital: float = 0
    used_capital: float = 0
    free_capital: float = 0
    daily_risk_used: float = 0
    daily_risk_budget: float = 0
    unrealized_pnl: float = 0
    realized_pnl_today: float = 0
    allocations: Dict[str, Allocation] = field(default_factory=dict)
    last_rebalance: Optional[datetime] = None
    last_withdrawal: Optional[datetime] = None


class FuturesBudgetManager:
    """
    Capital allocation and budget management for futures trading.
    Features:
    - Regime-based capital allocation
    - Strategy-based budgeting
    - Dynamic rebalancing
    - Compound growth management
    - Risk budget tracking
    - Automated profit withdrawal
    - Emergency reserves
    """

    def __init__(
        self,
        client,  # BinanceClient
        risk_manager,  # FuturesRiskManager
        config: Optional[BudgetConfig] = None
    ):
        self.client = client
        self.risk_manager = risk_manager
        self.config = config or BudgetConfig()

        # State
        self._state = BudgetState()
        self._trade_history: List[Dict] = []
        self._daily_risk_reset: datetime = datetime.now(timezone.utc)

    def initialize(self, equity: float):
        """Initialize budget with starting equity."""
        self._state.total_equity = equity
        self._calculate_reserves()
        self._initialize_allocations()
        self._state.daily_risk_budget = equity * self.config.max_daily_risk_pct
        self._daily_risk_reset = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
        logger.info(f"Budget initialized: equity={equity}, allocated={self._state.allocated_capital}, free={self._state.free_capital}")

    def _calculate_reserves(self):
        """Calculate reserve amounts."""
        equity = self._state.total_equity
        self._state.cash_reserve = equity * self.config.reserve_pct
        self._state.emergency_reserve = equity * self.config.emergency_reserve_pct
        self._state.margin_call_reserve = equity * self.config.margin_call_reserve_pct

        # Total allocated = equity - reserves
        total_reserves = self._state.cash_reserve + self._state.emergency_reserve + self._state.margin_call_reserve
        max_allocated = equity * self.config.max_allocation_pct
        self._state.allocated_capital = min(equity - total_reserves, max_allocated)
        self._state.free_capital = self._state.allocated_capital - self._state.used_capital

    def _initialize_allocations(self):
        """Initialize allocation buckets."""
        allocated = self._state.allocated_capital

        # Regime allocations
        for regime, pct in self.config.regime_budget_pct.items():
            key = f"regime_{regime.name}"
            self._state.allocations[key] = Allocation(
                category="regime",
                key=regime.name,
                allocated=allocated * pct,
                used=0,
                available=allocated * pct,
                target_pct=pct,
                actual_pct=pct
            )

        # Strategy allocations
        for strategy, pct in self.config.strategy_budget_pct.items():
            key = f"strategy_{strategy}"
            self._state.allocations[key] = Allocation(
                category="strategy",
                key=strategy,
                allocated=allocated * pct,
                used=0,
                available=allocated * pct,
                target_pct=pct,
                actual_pct=pct
            )

    def update_equity(self, equity: float):
        """Update equity and recalculate budgets."""
        old_equity = self._state.total_equity
        self._state.total_equity = equity

        # Check daily risk budget reset
        now = datetime.now(timezone.utc)
        if now >= self._daily_risk_reset + timedelta(days=1):
            self._state.daily_risk_used = 0
            self._daily_risk_reset = now.replace(hour=0, minute=0, second=0, microsecond=0)

        # Update reserves if equity changed significantly
        if abs(equity - old_equity) / old_equity > 0.01:  # 1% change
            self._calculate_reserves()
            self._update_allocations()

        # Update unrealized PnL
        self._update_unrealized_pnl()

        # Check rebalance
        self._check_rebalance()

        # Check withdrawal
        self._check_withdrawal()

    def _update_unrealized_pnl(self):
        """Update unrealized PnL from open positions."""
        try:
            positions = self.client.get_position_info()
            total_unrealized = 0
            for p in positions:
                amt = float(p.get("positionAmt", 0))
                if amt != 0:
                    unrealized = float(p.get("unRealizedProfit", 0))
                    total_unrealized += unrealized
            self._state.unrealized_pnl = total_unrealized
        except Exception as e:
            logger.error(f"Error updating unrealized PnL: {e}")

    def _update_allocations(self):
        """Update allocation amounts after equity change."""
        allocated = self._state.allocated_capital

        for key, alloc in self._state.allocations.items():
            alloc.allocated = allocated * alloc.target_pct
            alloc.available = alloc.allocated - alloc.used
            alloc.actual_pct = alloc.allocated / allocated if allocated > 0 else 0

    def _check_rebalance(self):
        """Check if rebalancing is needed."""
        now = datetime.now(timezone.utc)

        # Check interval
        if self._state.last_rebalance:
            hours_since = (now - self._state.last_rebalance).total_seconds() / 3600
            if hours_since < self.config.min_rebalance_interval_hours:
                return

        # Check daily interval
        if self._state.last_rebalance:
            hours_since = (now - self._state.last_rebalance).total_seconds() / 3600
            if hours_since < self.config.rebalance_interval_hours:
                # Check threshold
                needs_rebalance = False
                for alloc in self._state.allocations.values():
                    if abs(alloc.actual_pct - alloc.target_pct) > self.config.rebalance_threshold_pct:
                        needs_rebalance = True
                        break
                if not needs_rebalance:
                    return
        else:
            # First rebalance
            pass

        self._rebalance()

    def _rebalance(self):
        """Rebalance allocations to targets."""
        logger.info("Rebalancing budget allocations")

        allocated = self._state.allocated_capital

        for key, alloc in self._state.allocations.items():
            target_amount = allocated * alloc.target_pct
            diff = target_amount - alloc.allocated

            if abs(diff) > allocated * 0.01:  # Only rebalance if >1% difference
                # This is a notional rebalance - actual position changes handled by risk manager
                alloc.allocated = target_amount
                alloc.available = alloc.allocated - alloc.used
                alloc.actual_pct = alloc.target_pct
                alloc.last_rebalance = datetime.now(timezone.utc)

        self._state.last_rebalance = datetime.now(timezone.utc)

    def _check_withdrawal(self):
        """Check if profit withdrawal is due."""
        if self.config.auto_withdraw_pct <= 0:
            return

        now = datetime.now(timezone.utc)

        if self._state.last_withdrawal:
            days_since = (now - self._state.last_withdrawal).days
            if days_since < self.config.withdraw_interval_days:
                return

        # Check profit threshold
        total_profit = self._state.realized_pnl_today + self._state.unrealized_pnl
        if total_profit >= self.config.withdraw_threshold:
            withdraw_amount = total_profit * self.config.auto_withdraw_pct
            # In production, this would trigger actual withdrawal
            logger.info(f"Auto-withdrawal triggered: {withdraw_amount:.2f} USDT")
            self._state.last_withdrawal = now

    def request_allocation(
        self,
        symbol: str,
        strategy: str,
        regime: Regime,
        required_capital: float,
        risk_amount: float
    ) -> Tuple[bool, float, str]:
        """
        Request capital allocation for a new position.
        Returns (approved, allocated_amount, reason).
        """
        # Check daily risk budget
        if self._state.daily_risk_used + risk_amount > self._state.daily_risk_budget:
            return False, 0, f"Daily risk budget exceeded ({self._state.daily_risk_used + risk_amount:.2f} > {self._state.daily_risk_budget:.2f})"

        # Check free capital
        if required_capital > self._state.free_capital:
            return False, 0, f"Insufficient free capital ({required_capital:.2f} > {self._state.free_capital:.2f})"

        # Check regime allocation
        regime_key = f"regime_{regime.name}"
        if regime_key in self._state.allocations:
            regime_alloc = self._state.allocations[regime_key]
            if regime_alloc.used + required_capital > regime_alloc.allocated:
                return False, 0, f"Regime {regime.name} budget exhausted ({regime_alloc.used:.2f} + {required_capital:.2f} > {regime_alloc.allocated:.2f})"

        # Check strategy allocation
        strategy_key = f"strategy_{strategy}"
        if strategy_key in self._state.allocations:
            strategy_alloc = self._state.allocations[strategy_key]
            if strategy_alloc.used + required_capital > strategy_alloc.allocated:
                return False, 0, f"Strategy {strategy} budget exhausted ({strategy_alloc.used:.2f} + {required_capital:.2f} > {strategy_alloc.allocated:.2f})"

        # All approved - allocate
        self._state.used_capital += required_capital
        self._state.free_capital = self._state.allocated_capital - self._state.used_capital
        self._state.daily_risk_used += risk_amount

        if regime_key in self._state.allocations:
            self._state.allocations[regime_key].used += required_capital
            self._state.allocations[regime_key].available = (
                self._state.allocations[regime_key].allocated -
                self._state.allocations[regime_key].used
            )

        if strategy_key in self._state.allocations:
            self._state.allocations[strategy_key].used += required_capital
            self._state.allocations[strategy_key].available = (
                self._state.allocations[strategy_key].allocated -
                self._state.allocations[strategy_key].used
            )

        return True, required_capital, "Allocation approved"

    def release_allocation(
        self,
        symbol: str,
        strategy: str,
        regime: Regime,
        released_capital: float,
        risk_amount: float,
        realized_pnl: float = 0
    ):
        """Release capital when position closes."""
        self._state.used_capital = max(0, self._state.used_capital - released_capital)
        self._state.free_capital = self._state.allocated_capital - self._state.used_capital
        self._state.daily_risk_used = max(0, self._state.daily_risk_used - risk_amount)
        self._state.realized_pnl_today += realized_pnl

        regime_key = f"regime_{regime.name}"
        if regime_key in self._state.allocations:
            self._state.allocations[regime_key].used = max(0, self._state.allocations[regime_key].used - released_capital)
            self._state.allocations[regime_key].available = (
                self._state.allocations[regime_key].allocated -
                self._state.allocations[regime_key].used
            )

        strategy_key = f"strategy_{strategy}"
        if strategy_key in self._state.allocations:
            self._state.allocations[strategy_key].used = max(0, self._state.allocations[strategy_key].used - released_capital)
            self._state.allocations[strategy_key].available = (
                self._state.allocations[strategy_key].allocated -
                self._state.allocations[strategy_key].used
            )

        # Record trade
        self._trade_history.append({
            "timestamp": datetime.now(timezone.utc),
            "symbol": symbol,
            "strategy": strategy,
            "regime": regime.name,
            "capital": released_capital,
            "pnl": realized_pnl
        })

        # Compound profits if enabled
        if self.config.compound_profits and realized_pnl > 0:
            self._compound_profits(realized_pnl)

    def _compound_profits(self, profit: float):
        """Reinvest profits into allocations."""
        if profit / self._state.total_equity < self.config.compound_threshold_pct:
            return

        # Increase allocated capital with profits
        additional_allocation = profit * 0.5  # Reinvest 50% of profits
        self._state.allocated_capital += additional_allocation
        self._state.free_capital += additional_allocation

        # Distribute proportionally
        for alloc in self._state.allocations.values():
            increment = additional_allocation * alloc.target_pct
            alloc.allocated += increment
            alloc.available += increment

        logger.info(f"Compounded {additional_allocation:.2f} USDT from profits")

    def get_allocation_for_symbol(self, symbol: str) -> float:
        """Get current allocation used for a symbol."""
        try:
            positions = self.client.get_position_info(symbol)
            for p in positions:
                amt = float(p.get("positionAmt", 0))
                if amt != 0:
                    notional = abs(amt) * float(p.get("markPrice", 0))
                    return notional
        except Exception:
            pass
        return 0

    def get_state(self) -> BudgetState:
        """Get current budget state."""
        return self._state

    def get_allocation_summary(self) -> Dict:
        """Get summary of all allocations."""
        summary = {
            "total_equity": self._state.total_equity,
            "allocated_capital": self._state.allocated_capital,
            "used_capital": self._state.used_capital,
            "free_capital": self._state.free_capital,
            "cash_reserve": self._state.cash_reserve,
            "emergency_reserve": self._state.emergency_reserve,
            "margin_call_reserve": self._state.margin_call_reserve,
            "daily_risk_used": self._state.daily_risk_used,
            "daily_risk_budget": self._state.daily_risk_budget,
            "unrealized_pnl": self._state.unrealized_pnl,
            "realized_pnl_today": self._state.realized_pnl_today,
            "allocations": {}
        }

        for key, alloc in self._state.allocations.items():
            summary["allocations"][key] = {
                "category": alloc.category,
                "key": alloc.key,
                "allocated": alloc.allocated,
                "used": alloc.used,
                "available": alloc.available,
                "target_pct": alloc.target_pct,
                "actual_pct": alloc.actual_pct,
                "utilization_pct": alloc.used / alloc.allocated if alloc.allocated > 0 else 0
            }

        return summary

    def can_afford_position(self, margin_required: float, risk_amount: float) -> Tuple[bool, str]:
        """Quick check if position can be afforded."""
        # Check free capital (margin)
        if margin_required > self._state.free_capital:
            return False, f"Insufficient margin capacity: need {margin_required:.2f}, have {self._state.free_capital:.2f}"

        # Check daily risk budget
        if self._state.daily_risk_used + risk_amount > self._state.daily_risk_budget:
            return False, f"Daily risk budget exceeded"

        # Check emergency reserve
        if self._state.used_capital + margin_required > self._state.allocated_capital - self._state.emergency_reserve:
            return False, "Would breach emergency reserve"

        return True, "OK"

    def get_risk_budget_remaining(self) -> float:
        """Get remaining daily risk budget."""
        return max(0, self._state.daily_risk_budget - self._state.daily_risk_used)

    def get_capital_efficiency(self) -> float:
        """Get capital efficiency (used / allocated)."""
        if self._state.allocated_capital == 0:
            return 0
        return self._state.used_capital / self._state.allocated_capital

    def force_rebalance(self):
        """Force immediate rebalance."""
        self._state.last_rebalance = None
        self._check_rebalance()


def create_budget_manager_from_config(
    client,
    risk_manager,
    config: Dict
) -> FuturesBudgetManager:
    """Factory function to create budget manager from config."""
    budget_cfg = config.get("budget", {})
    cfg = BudgetConfig(
        reserve_pct=budget_cfg.get("reserve_pct", 0.10),
        max_allocation_pct=budget_cfg.get("max_allocation_pct", 0.90),
        rebalance_threshold_pct=budget_cfg.get("rebalance_threshold_pct", 0.05),
        rebalance_interval_hours=budget_cfg.get("rebalance_interval_hours", 24),
        min_rebalance_interval_hours=budget_cfg.get("min_rebalance_interval_hours", 4),
        compound_profits=budget_cfg.get("compound_profits", True),
        compound_threshold_pct=budget_cfg.get("compound_threshold_pct", 0.05),
        max_compound_leverage=budget_cfg.get("max_compound_leverage", 15),
        risk_budget_per_trade_pct=budget_cfg.get("risk_budget_per_trade_pct", 0.02),
        max_daily_risk_pct=budget_cfg.get("max_daily_risk_pct", 0.06),
        risk_budget_recovery_hours=budget_cfg.get("risk_budget_recovery_hours", 24),
        auto_withdraw_pct=budget_cfg.get("auto_withdraw_pct", 0.0),
        withdraw_threshold=budget_cfg.get("withdraw_threshold", 1000),
        withdraw_interval_days=budget_cfg.get("withdraw_interval_days", 7),
        emergency_reserve_pct=budget_cfg.get("emergency_reserve_pct", 0.05),
        margin_call_reserve_pct=budget_cfg.get("margin_call_reserve_pct", 0.15)
    )
    return FuturesBudgetManager(client, risk_manager, cfg)


# Backward-compatibility alias
BudgetManager = FuturesBudgetManager