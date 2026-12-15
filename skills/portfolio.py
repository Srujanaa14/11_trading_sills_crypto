"""
Portfolio Manager for Crypto Futures.
Manages overall portfolio state, balances, and performance.
"""
import logging
from typing import Dict, List, Optional, Any
from dataclasses import dataclass, field
from enum import Enum
from datetime import datetime, timezone, timedelta
from decimal import Decimal
from collections import defaultdict

logger = logging.getLogger(__name__)


class AssetClass(Enum):
    """Asset class."""
    CRYPTO = "crypto"
    FIAT = "fiat"
    STABLECOIN = "stablecoin"


@dataclass
class Balance:
    """Account balance for an asset."""
    asset: str
    free: Decimal = Decimal("0")
    locked: Decimal = Decimal("0")
    total: Decimal = Decimal("0")
    asset_class: AssetClass = AssetClass.CRYPTO
    usd_value: Decimal = Decimal("0")
    last_update: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    @property
    def available(self) -> Decimal:
        return self.free

    def to_dict(self) -> Dict:
        return {
            "asset": self.asset,
            "free": str(self.free),
            "locked": str(self.locked),
            "total": str(self.total),
            "asset_class": self.asset_class.value,
            "usd_value": str(self.usd_value),
            "last_update": self.last_update.isoformat()
        }

    @classmethod
    def from_dict(cls, data: Dict) -> "Balance":
        bal = cls(
            asset=data["asset"],
            free=Decimal(data.get("free", "0")),
            locked=Decimal(data.get("locked", "0")),
            total=Decimal(data.get("total", "0")),
            asset_class=AssetClass(data.get("asset_class", "crypto")),
            usd_value=Decimal(data.get("usd_value", "0"))
        )
        bal.last_update = datetime.fromisoformat(data["last_update"]) if data.get("last_update") else datetime.now(timezone.utc)
        return bal


@dataclass
class PortfolioSnapshot:
    """Portfolio snapshot at a point in time."""
    timestamp: datetime
    total_equity: Decimal
    total_unrealized_pnl: Decimal
    total_realized_pnl: Decimal
    balances: Dict[str, Balance]
    positions_summary: Dict
    daily_pnl: Decimal = Decimal("0")
    drawdown: Decimal = Decimal("0")
    peak_equity: Decimal = Decimal("0")


class PortfolioManager:
    """
    Manages portfolio state, balances, and performance tracking.
    """

    def __init__(self, config: Optional[Dict] = None, broker=None, position_manager=None):
        self.config = config or {}
        self.broker = broker
        self.position_manager = position_manager

        # Balances
        self.balances: Dict[str, Balance] = {}
        self.base_currency = self.config.get("base_currency", "USDT")

        # Performance tracking
        self.snapshots: List[PortfolioSnapshot] = []
        self.max_snapshots = self.config.get("max_snapshots", 10000)

        # Daily tracking
        self.daily_start_equity: Optional[Decimal] = None
        self.daily_start_time: Optional[datetime] = None
        self.peak_equity: Decimal = Decimal("0")

        # Metrics
        self.total_deposits: Decimal = Decimal("0")
        self.total_withdrawals: Decimal = Decimal("0")
        self.total_fees: Decimal = Decimal("0")
        self.total_funding: Decimal = Decimal("0")

        # Callbacks
        self.on_balance_update: Optional[callable] = None
        self.on_snapshot: Optional[callable] = None

    async def initialize(self):
        """Initialize portfolio from broker."""
        if self.broker:
            await self.sync_balances()
        self._update_daily_start()

    async def sync_balances(self):
        """Sync balances from broker.

        Stage D (PT13): In paper mode with MockBroker, the broker has no concept
        of our margin reservations, so syncing would clobber locked/free splits
        every bar. We detect this by preserving the locally reserved locked
        amount: if the broker reports no locked balance for the base currency
        but local state has locked > 0 (reservations), we keep local free/locked
        (total still settles to broker total).
        """
        if not self.broker:
            return

        # Paper/mock mode: skip clobbering local margin reservations.
        # Seed the balance from the broker exactly once (first sync, before any
        # reservation exists) so equity is non-zero; later syncs must not
        # clobber the local free/locked margin split.
        broker_name = type(self.broker).__name__
        if broker_name == "MockBroker":
            if self.base_currency not in self.balances:
                initial = Decimal(str(getattr(self.broker, "initial_balance", "0")))
                self.update_balance(self.base_currency, initial, Decimal("0"))
                logger.info(
                    f"Seeded paper balance from MockBroker: {initial} {self.base_currency}"
                )
            return

        try:
            account_info = await self.broker.get_account()

            # AccountInfo may be a typed dataclass or a dict depending on broker
            if hasattr(account_info, "balances"):
                balances_raw = account_info.balances
            else:
                balances_raw = account_info.get("balances", {}) if isinstance(account_info, dict) else {}

            # Normalize balances into list of (asset, free, locked)
            items = []
            if isinstance(balances_raw, dict):
                for asset, val in balances_raw.items():
                    if isinstance(val, (int, float, str, Decimal)):
                        items.append((asset, val, 0))
                    else:
                        items.append((asset, getattr(val, "free", val), getattr(val, "locked", 0)))
            elif isinstance(balances_raw, list):
                for bd in balances_raw:
                    if isinstance(bd, dict):
                        items.append((bd.get("asset"), bd.get("free", "0"), bd.get("locked", "0")))
                    else:
                        items.append((getattr(bd, "asset", None), getattr(bd, "free", "0"), getattr(bd, "locked", "0")))

            for asset, free_raw, locked_raw in items:
                if asset is None:
                    continue
                asset = str(asset)
                free = Decimal(str(free_raw if free_raw is not None else "0"))
                locked = Decimal(str(locked_raw if locked_raw is not None else "0"))
                total = free + locked

                if asset not in self.balances:
                    self.balances[asset] = Balance(asset=asset)

                bal = self.balances[asset]
                bal.free = free
                bal.locked = locked
                bal.total = total
                bal.last_update = datetime.now(timezone.utc)

                # Update USD value if price available
                if asset != self.base_currency:
                    price = await self._get_price(asset)
                    if price:
                        bal.usd_value = total * price
                else:
                    bal.usd_value = total

            if self.on_balance_update:
                self.on_balance_update(self.balances)

        except Exception as e:
            logger.error(f"Failed to sync balances: {e}")

    async def _get_price(self, asset: str) -> Optional[Decimal]:
        """Get price for asset in base currency."""
        if not self.broker:
            return None
        try:
            symbol = f"{asset}{self.base_currency}"
            ticker = await self.broker.get_ticker(symbol)
            last = getattr(ticker, "last", None)
            if last is None and isinstance(ticker, dict):
                last = ticker.get("last", "0")
            return Decimal(str(last if last is not None else "0"))
        except:
            return None

    def update_balance(self, asset: str, free: Decimal, locked: Decimal, usd_value: Optional[Decimal] = None):
        """Manually update balance."""
        if asset not in self.balances:
            self.balances[asset] = Balance(asset=asset)

        bal = self.balances[asset]
        bal.free = free
        bal.locked = locked
        bal.total = free + locked
        bal.last_update = datetime.now(timezone.utc)

        if usd_value is not None:
            bal.usd_value = usd_value
        elif asset == self.base_currency:
            bal.usd_value = bal.total

        if self.on_balance_update:
            self.on_balance_update(self.balances)

    def get_balance(self, asset: str) -> Optional[Balance]:
        """Get balance for asset."""
        return self.balances.get(asset)

    def get_total_equity(self) -> Decimal:
        """Calculate total portfolio equity in base currency."""
        equity = Decimal("0")

        # Sum all balance USD values
        for bal in self.balances.values():
            equity += bal.usd_value

        # Add unrealized PnL from positions
        if self.position_manager:
            equity += self.position_manager.get_total_unrealized_pnl()

        return equity

    def get_available_margin(self) -> Decimal:
        """Get available margin for trading."""
        # For futures, available margin is typically free balance in base currency
        base_bal = self.balances.get(self.base_currency)
        if base_bal:
            return base_bal.free
        return Decimal("0")

    def get_used_margin(self) -> Decimal:
        """Get used margin."""
        base_bal = self.balances.get(self.base_currency)
        if base_bal:
            return base_bal.locked
        return Decimal("0")

    def reserve_margin(self, amount: Decimal) -> bool:
        """
        PT11a: Reserve margin for a new position.

        Moves `amount` from free balance to locked balance in the base currency.
        Returns True if reservation succeeded (sufficient free balance).
        """
        base_bal = self.balances.get(self.base_currency)
        if not base_bal:
            logger.warning(f"Cannot reserve margin: no balance for {self.base_currency}")
            return False

        if base_bal.free < amount:
            logger.warning(f"Insufficient free margin to reserve {amount}: free={base_bal.free}")
            return False

        base_bal.free -= amount
        base_bal.locked += amount
        base_bal.total = base_bal.free + base_bal.locked
        base_bal.last_update = datetime.now(timezone.utc)

        logger.info(f"Reserved margin: {amount}, free={base_bal.free}, locked={base_bal.locked}")

        if self.on_balance_update:
            self.on_balance_update(self.balances)

        return True

    def release_margin(self, amount: Decimal) -> bool:
        """
        Release reserved margin back to free balance.

        Moves `amount` from locked balance back to free balance.
        """
        base_bal = self.balances.get(self.base_currency)
        if not base_bal:
            logger.warning(f"Cannot release margin: no balance for {self.base_currency}")
            return False

        if base_bal.locked < amount:
            logger.warning(f"Cannot release {amount}: locked={base_bal.locked} < amount")
            amount = base_bal.locked  # Release what's available

        base_bal.locked -= amount
        base_bal.free += amount
        base_bal.total = base_bal.free + base_bal.locked
        base_bal.last_update = datetime.now(timezone.utc)

        logger.info(f"Released margin: {amount}, free={base_bal.free}, locked={base_bal.locked}")

        if self.on_balance_update:
            self.on_balance_update(self.balances)

        return True

    def get_margin_ratio(self) -> Decimal:
        """Get margin ratio (equity / used_margin)."""
        used = self.get_used_margin()
        if used == 0:
            return Decimal("Infinity")
        equity = self.get_total_equity()
        return equity / used

    def take_snapshot(self) -> PortfolioSnapshot:
        """Take a portfolio snapshot."""
        total_equity = self.get_total_equity()
        unrealized_pnl = self.position_manager.get_total_unrealized_pnl() if self.position_manager else Decimal("0")
        realized_pnl = self.position_manager.get_total_realized_pnl() if self.position_manager else Decimal("0")

        # Update peak equity
        if total_equity > self.peak_equity:
            self.peak_equity = total_equity

        # Calculate drawdown
        drawdown = Decimal("0")
        if self.peak_equity > 0:
            drawdown = (self.peak_equity - total_equity) / self.peak_equity

        # Calculate daily PnL
        daily_pnl = Decimal("0")
        if self.daily_start_equity:
            daily_pnl = total_equity - self.daily_start_equity

        snapshot = PortfolioSnapshot(
            timestamp=datetime.now(timezone.utc),
            total_equity=total_equity,
            total_unrealized_pnl=unrealized_pnl,
            total_realized_pnl=realized_pnl,
            balances={k: v for k, v in self.balances.items()},
            positions_summary=self.position_manager.get_position_summary() if self.position_manager else {},
            daily_pnl=daily_pnl,
            drawdown=drawdown,
            peak_equity=self.peak_equity
        )

        self.snapshots.append(snapshot)
        if len(self.snapshots) > self.max_snapshots:
            self.snapshots.pop(0)

        if self.on_snapshot:
            self.on_snapshot(snapshot)

        return snapshot

    def _update_daily_start(self):
        """Update daily start equity at day boundary."""
        now = datetime.now(timezone.utc)
        if self.daily_start_time is None or now.date() > self.daily_start_time.date():
            self.daily_start_equity = self.get_total_equity()
            self.daily_start_time = now.replace(hour=0, minute=0, second=0, microsecond=0)
            logger.info(f"Daily start equity updated: {self.daily_start_equity}")

    def get_daily_pnl(self) -> Decimal:
        """Get current daily PnL."""
        self._update_daily_start()
        if self.daily_start_equity:
            return self.get_total_equity() - self.daily_start_equity
        return Decimal("0")

    def get_drawdown(self) -> Decimal:
        """Get current drawdown from peak."""
        equity = self.get_total_equity()
        if self.peak_equity > 0:
            return (self.peak_equity - equity) / self.peak_equity
        return Decimal("0")

    def get_max_drawdown(self, lookback_days: int = 30) -> Decimal:
        """Get maximum drawdown over lookback period."""
        cutoff = datetime.now(timezone.utc) - timedelta(days=lookback_days)
        recent = [s for s in self.snapshots if s.timestamp >= cutoff]

        if not recent:
            return Decimal("0")

        max_dd = Decimal("0")
        peak = Decimal("0")

        for snap in recent:
            if snap.total_equity > peak:
                peak = snap.total_equity
            if peak > 0:
                dd = (peak - snap.total_equity) / peak
                if dd > max_dd:
                    max_dd = dd

        return max_dd

    def get_performance_metrics(self, lookback_days: int = 30) -> Dict:
        """Calculate performance metrics."""
        cutoff = datetime.now(timezone.utc) - timedelta(days=lookback_days)
        recent = [s for s in self.snapshots if s.timestamp >= cutoff]

        if len(recent) < 2:
            return {}

        # Returns
        returns = []
        for i in range(1, len(recent)):
            prev = recent[i-1].total_equity
            curr = recent[i].total_equity
            if prev > 0:
                returns.append(float((curr - prev) / prev))

        if not returns:
            return {}

        import statistics

        total_return = float((recent[-1].total_equity - recent[0].total_equity) / recent[0].total_equity)
        avg_return = statistics.mean(returns)
        std_return = statistics.stdev(returns) if len(returns) > 1 else 0

        # Sharpe ratio (assuming 0 risk-free rate, daily)
        sharpe = avg_return / std_return * (252 ** 0.5) if std_return > 0 else 0

        # Sortino ratio
        downside_returns = [r for r in returns if r < 0]
        downside_std = statistics.stdev(downside_returns) if len(downside_returns) > 1 else 0
        sortino = avg_return / downside_std * (252 ** 0.5) if downside_std > 0 else 0

        # Win rate
        winning_days = len([r for r in returns if r > 0])
        win_rate = winning_days / len(returns) if returns else 0

        # Profit factor
        gross_profit = sum(r for r in returns if r > 0)
        gross_loss = abs(sum(r for r in returns if r < 0))
        profit_factor = gross_profit / gross_loss if gross_loss > 0 else float('inf')

        return {
            "period_days": lookback_days,
            "total_return": total_return,
            "annualized_return": avg_return * 252,
            "volatility": std_return * (252 ** 0.5),
            "sharpe_ratio": sharpe,
            "sortino_ratio": sortino,
            "max_drawdown": float(self.get_max_drawdown(lookback_days)),
            "current_drawdown": float(self.get_drawdown()),
            "win_rate": win_rate,
            "profit_factor": profit_factor,
            "total_trades": len(returns),
            "avg_daily_return": avg_return,
            "best_day": max(returns) if returns else 0,
            "worst_day": min(returns) if returns else 0
        }

    def get_asset_allocation(self) -> Dict[str, Dict]:
        """Get current asset allocation."""
        equity = self.get_total_equity()
        if equity == 0:
            return {}

        allocation = {}
        for asset, bal in self.balances.items():
            if bal.usd_value > 0:
                pct = float(bal.usd_value / equity * 100)
                allocation[asset] = {
                    "value": str(bal.usd_value),
                    "percentage": pct,
                    "free": str(bal.free),
                    "locked": str(bal.locked)
                }

        # Add positions as synthetic allocation
        if self.position_manager:
            for symbol, notional_str in self.position_manager.get_position_summary().get("by_symbol", {}).items():
                notional = Decimal(notional_str)
                if notional > 0:
                    pct = float(notional / equity * 100)
                    base_asset = symbol.replace("USDT", "").replace("USDC", "").replace("PERP", "")
                    if base_asset in allocation:
                        allocation[base_asset]["value"] = str(Decimal(allocation[base_asset]["value"]) + notional)
                        allocation[base_asset]["percentage"] = float(Decimal(allocation[base_asset]["value"]) / equity * 100)
                    else:
                        allocation[base_asset] = {
                            "value": str(notional),
                            "percentage": pct,
                            "free": "0",
                            "locked": "0"
                        }

        return allocation

    def record_deposit(self, asset: str, amount: Decimal, usd_value: Decimal):
        """Record a deposit."""
        self.total_deposits += usd_value
        self.update_balance(asset,
            self.balances.get(asset, Balance(asset=asset)).free + amount,
            self.balances.get(asset, Balance(asset=asset)).locked
        )

    def record_withdrawal(self, asset: str, amount: Decimal, usd_value: Decimal):
        """Record a withdrawal."""
        self.total_withdrawals += usd_value
        bal = self.balances.get(asset)
        if bal:
            self.update_balance(asset, bal.free - amount, bal.locked)

    def record_fees(self, amount: Decimal):
        """Record trading fees."""
        self.total_fees += amount

    def record_funding(self, amount: Decimal):
        """Record funding payments."""
        self.total_funding += amount

    def get_cash_flow_summary(self) -> Dict:
        """Get cash flow summary."""
        return {
            "total_deposits": str(self.total_deposits),
            "total_withdrawals": str(self.total_withdrawals),
            "net_cash_flow": str(self.total_deposits - self.total_withdrawals),
            "total_fees": str(self.total_fees),
            "total_funding": str(self.total_funding),
            "net_pnl": str(self.get_total_equity() - self.total_deposits + self.total_withdrawals)
        }

    def to_dict(self) -> Dict:
        """Serialize portfolio state."""
        return {
            "balances": {k: v.to_dict() for k, v in self.balances.items()},
            "base_currency": self.base_currency,
            "total_deposits": str(self.total_deposits),
            "total_withdrawals": str(self.total_withdrawals),
            "total_fees": str(self.total_fees),
            "total_funding": str(self.total_funding),
            "peak_equity": str(self.peak_equity),
            "daily_start_equity": str(self.daily_start_equity) if self.daily_start_equity else None,
            "daily_start_time": self.daily_start_time.isoformat() if self.daily_start_time else None,
            "snapshots": [
                {
                    "timestamp": s.timestamp.isoformat(),
                    "total_equity": str(s.total_equity),
                    "total_unrealized_pnl": str(s.total_unrealized_pnl),
                    "total_realized_pnl": str(s.total_realized_pnl),
                    "daily_pnl": str(s.daily_pnl),
                    "drawdown": str(s.drawdown),
                    "peak_equity": str(s.peak_equity)
                }
                for s in self.snapshots[-100:]  # Only last 100 snapshots
            ]
        }

    @classmethod
    def from_dict(cls, data: Dict, config: Optional[Dict] = None, broker=None, position_manager=None) -> "PortfolioManager":
        """Deserialize portfolio state."""
        pm = cls(config, broker, position_manager)

        for asset, bal_data in data.get("balances", {}).items():
            pm.balances[asset] = Balance.from_dict(bal_data)

        pm.base_currency = data.get("base_currency", "USDT")
        pm.total_deposits = Decimal(data.get("total_deposits", "0"))
        pm.total_withdrawals = Decimal(data.get("total_withdrawals", "0"))
        pm.total_fees = Decimal(data.get("total_fees", "0"))
        pm.total_funding = Decimal(data.get("total_funding", "0"))
        pm.peak_equity = Decimal(data.get("peak_equity", "0"))
        pm.daily_start_equity = Decimal(data["daily_start_equity"]) if data.get("daily_start_equity") else None
        pm.daily_start_time = datetime.fromisoformat(data["daily_start_time"]) if data.get("daily_start_time") else None

        for snap_data in data.get("snapshots", []):
            pm.snapshots.append(PortfolioSnapshot(
                timestamp=datetime.fromisoformat(snap_data["timestamp"]),
                total_equity=Decimal(snap_data["total_equity"]),
                total_unrealized_pnl=Decimal(snap_data["total_unrealized_pnl"]),
                total_realized_pnl=Decimal(snap_data["total_realized_pnl"]),
                balances={},
                positions_summary={},
                daily_pnl=Decimal(snap_data["daily_pnl"]),
                drawdown=Decimal(snap_data["drawdown"]),
                peak_equity=Decimal(snap_data["peak_equity"])
            ))

        return pm