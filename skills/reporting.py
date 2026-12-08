"""
Reporting Engine for Crypto Futures.
Generates performance reports, trade analysis, and risk metrics.
"""
import logging
from typing import Dict, List, Optional, Any
from dataclasses import dataclass, field
from enum import Enum
from datetime import datetime, timezone, timedelta
from decimal import Decimal
from collections import defaultdict
import json
import statistics

logger = logging.getLogger(__name__)


class ReportFormat(Enum):
    """Report output format."""
    JSON = "json"
    HTML = "html"
    MARKDOWN = "markdown"
    TEXT = "text"


class ReportPeriod(Enum):
    """Report period."""
    DAILY = "daily"
    WEEKLY = "weekly"
    MONTHLY = "monthly"
    QUARTERLY = "quarterly"
    YEARLY = "yearly"
    ALL_TIME = "all_time"
    CUSTOM = "custom"


@dataclass
class TradeRecord:
    """Individual trade record."""
    trade_id: str
    symbol: str
    side: str  # "buy" or "sell"
    quantity: Decimal
    entry_price: Decimal
    exit_price: Decimal
    entry_time: datetime
    exit_time: datetime
    pnl: Decimal
    fees: Decimal
    strategy: str
    position_id: str
    exit_reason: str
    duration_sec: int
    mae: Decimal = Decimal("0")  # Maximum Adverse Excursion
    mfe: Decimal = Decimal("0")  # Maximum Favorable Excursion

    def to_dict(self) -> Dict:
        return {
            "trade_id": self.trade_id,
            "symbol": self.symbol,
            "side": self.side,
            "quantity": str(self.quantity),
            "entry_price": str(self.entry_price),
            "exit_price": str(self.exit_price),
            "entry_time": self.entry_time.isoformat(),
            "exit_time": self.exit_time.isoformat(),
            "pnl": str(self.pnl),
            "fees": str(self.fees),
            "strategy": self.strategy,
            "position_id": self.position_id,
            "exit_reason": self.exit_reason,
            "duration_sec": self.duration_sec,
            "mae": str(self.mae),
            "mfe": str(self.mfe)
        }


@dataclass
class PerformanceMetrics:
    """Performance metrics container."""
    period_start: datetime
    period_end: datetime
    total_trades: int = 0
    winning_trades: int = 0
    losing_trades: int = 0
    total_pnl: Decimal = Decimal("0")
    gross_profit: Decimal = Decimal("0")
    gross_loss: Decimal = Decimal("0")
    net_profit: Decimal = Decimal("0")
    total_fees: Decimal = Decimal("0")
    total_volume: Decimal = Decimal("0")

    win_rate: float = 0.0
    avg_win: Decimal = Decimal("0")
    avg_loss: Decimal = Decimal("0")
    profit_factor: float = 0.0
    expectancy: Decimal = Decimal("0")

    max_drawdown: Decimal = Decimal("0")
    max_drawdown_pct: float = 0.0
    current_drawdown: Decimal = Decimal("0")

    sharpe_ratio: float = 0.0
    sortino_ratio: float = 0.0
    calmar_ratio: float = 0.0

    avg_trade_duration: float = 0.0
    avg_mae: Decimal = Decimal("0")
    avg_mfe: Decimal = Decimal("0")
    mae_mfe_ratio: float = 0.0

    best_trade: Decimal = Decimal("0")
    worst_trade: Decimal = Decimal("0")
    largest_win: Decimal = Decimal("0")
    largest_loss: Decimal = Decimal("0")
    consecutive_wins: int = 0
    consecutive_losses: int = 0
    max_consecutive_wins: int = 0
    max_consecutive_losses: int = 0

    def to_dict(self) -> Dict:
        return {
            "period_start": self.period_start.isoformat(),
            "period_end": self.period_end.isoformat(),
            "total_trades": self.total_trades,
            "winning_trades": self.winning_trades,
            "losing_trades": self.losing_trades,
            "total_pnl": str(self.total_pnl),
            "gross_profit": str(self.gross_profit),
            "gross_loss": str(self.gross_loss),
            "net_profit": str(self.net_profit),
            "total_fees": str(self.total_fees),
            "total_volume": str(self.total_volume),
            "win_rate": self.win_rate,
            "avg_win": str(self.avg_win),
            "avg_loss": str(self.avg_loss),
            "profit_factor": self.profit_factor,
            "expectancy": str(self.expectancy),
            "max_drawdown": str(self.max_drawdown),
            "max_drawdown_pct": self.max_drawdown_pct,
            "current_drawdown": str(self.current_drawdown),
            "sharpe_ratio": self.sharpe_ratio,
            "sortino_ratio": self.sortino_ratio,
            "calmar_ratio": self.calmar_ratio,
            "avg_trade_duration": self.avg_trade_duration,
            "avg_mae": str(self.avg_mae),
            "avg_mfe": str(self.avg_mfe),
            "mae_mfe_ratio": self.mae_mfe_ratio,
            "best_trade": str(self.best_trade),
            "worst_trade": str(self.worst_trade),
            "largest_win": str(self.largest_win),
            "largest_loss": str(self.largest_loss),
            "consecutive_wins": self.consecutive_wins,
            "consecutive_losses": self.consecutive_losses,
            "max_consecutive_wins": self.max_consecutive_wins,
            "max_consecutive_losses": self.max_consecutive_losses
        }


class ReportingEngine:
    """
    Generates comprehensive trading reports.
    """

    def __init__(self, config: Optional[Dict] = None):
        self.config = config or {}
        self.trades: List[TradeRecord] = []
        self.equity_curve: List[Dict] = []  # [{"timestamp": ..., "equity": ...}]
        self.daily_returns: List[Dict] = []  # [{"date": ..., "return": ...}]

        # Callbacks
        self.on_report_generated: Optional[callable] = None

    def add_trade(self, trade: TradeRecord):
        """Add a trade record."""
        self.trades.append(trade)

    def add_equity_point(self, timestamp: datetime, equity: Decimal):
        """Add equity curve point."""
        self.equity_curve.append({"timestamp": timestamp.isoformat(), "equity": str(equity)})

    def add_daily_return(self, date: datetime, return_pct: Decimal):
        """Add daily return."""
        self.daily_returns.append({"date": date.isoformat(), "return": str(return_pct)})

    def generate_report(
        self,
        period: ReportPeriod = ReportPeriod.ALL_TIME,
        start_date: Optional[datetime] = None,
        end_date: Optional[datetime] = None,
        format: ReportFormat = ReportFormat.JSON,
        strategies: Optional[List[str]] = None,
        symbols: Optional[List[str]] = None
    ) -> Dict:
        """Generate comprehensive performance report."""

        # Filter trades
        filtered_trades = self._filter_trades(
            period, start_date, end_date, strategies, symbols
        )

        if not filtered_trades:
            return {"error": "No trades in selected period"}

        # Calculate metrics
        metrics = self._calculate_metrics(filtered_trades)

        # Build report
        report = {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "period": period.value,
            "period_start": metrics.period_start.isoformat(),
            "period_end": metrics.period_end.isoformat(),
            "filters": {
                "strategies": strategies,
                "symbols": symbols
            },
            "summary": self._generate_summary(metrics),
            "metrics": metrics.to_dict(),
            "by_strategy": self._analyze_by_strategy(filtered_trades),
            "by_symbol": self._analyze_by_symbol(filtered_trades),
            "by_side": self._analyze_by_side(filtered_trades),
            "by_exit_reason": self._analyze_by_exit_reason(filtered_trades),
            "monthly_returns": self._calculate_monthly_returns(filtered_trades),
            "trade_list": [t.to_dict() for t in filtered_trades[-100:]]  # Last 100 trades
        }

        if format == ReportFormat.HTML:
            report["html"] = self._render_html(report)
        elif format == ReportFormat.MARKDOWN:
            report["markdown"] = self._render_markdown(report)
        elif format == ReportFormat.TEXT:
            report["text"] = self._render_text(report)

        if self.on_report_generated:
            self.on_report_generated(report)

        return report

    def _filter_trades(
        self,
        period: ReportPeriod,
        start_date: Optional[datetime],
        end_date: Optional[datetime],
        strategies: Optional[List[str]],
        symbols: Optional[List[str]]
    ) -> List[TradeRecord]:
        """Filter trades by criteria."""
        now = datetime.now(timezone.utc)

        # Determine date range
        if period == ReportPeriod.DAILY:
            start = now.replace(hour=0, minute=0, second=0, microsecond=0)
            end = now
        elif period == ReportPeriod.WEEKLY:
            start = now - timedelta(days=now.weekday())
            start = start.replace(hour=0, minute=0, second=0, microsecond=0)
            end = now
        elif period == ReportPeriod.MONTHLY:
            start = now.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
            end = now
        elif period == ReportPeriod.QUARTERLY:
            quarter = (now.month - 1) // 3
            start = now.replace(month=quarter * 3 + 1, day=1, hour=0, minute=0, second=0, microsecond=0)
            end = now
        elif period == ReportPeriod.YEARLY:
            start = now.replace(month=1, day=1, hour=0, minute=0, second=0, microsecond=0)
            end = now
        elif period == ReportPeriod.CUSTOM:
            start = start_date or now - timedelta(days=30)
            end = end_date or now
        else:  # ALL_TIME
            start = datetime(1970, 1, 1, tzinfo=timezone.utc)
            end = now

        # Override with explicit dates
        if start_date:
            start = start_date
        if end_date:
            end = end_date

        filtered = []
        for trade in self.trades:
            if trade.exit_time < start or trade.exit_time > end:
                continue
            if strategies and trade.strategy not in strategies:
                continue
            if symbols and trade.symbol not in symbols:
                continue
            filtered.append(trade)

        return filtered

    def _calculate_metrics(self, trades: List[TradeRecord]) -> PerformanceMetrics:
        """Calculate performance metrics from trades."""
        if not trades:
            return PerformanceMetrics(
                period_start=datetime.now(timezone.utc),
                period_end=datetime.now(timezone.utc)
            )

        metrics = PerformanceMetrics(
            period_start=min(t.exit_time for t in trades),
            period_end=max(t.exit_time for t in trades)
        )

        metrics.total_trades = len(trades)

        # Basic PnL
        pnls = [t.pnl for t in trades]
        metrics.total_pnl = sum(pnls)
        metrics.gross_profit = sum(p for p in pnls if p > 0)
        metrics.gross_loss = abs(sum(p for p in pnls if p < 0))
        metrics.net_profit = metrics.gross_profit - metrics.gross_loss
        metrics.total_fees = sum(t.fees for t in trades)
        metrics.total_volume = sum(t.quantity * t.entry_price for t in trades)

        # Win/Loss
        winning = [t for t in trades if t.pnl > 0]
        losing = [t for t in trades if t.pnl < 0]
        metrics.winning_trades = len(winning)
        metrics.losing_trades = len(losing)
        metrics.win_rate = metrics.winning_trades / metrics.total_trades if metrics.total_trades > 0 else 0

        # Average win/loss
        metrics.avg_win = sum(t.pnl for t in winning) / len(winning) if winning else Decimal("0")
        metrics.avg_loss = sum(t.pnl for t in losing) / len(losing) if losing else Decimal("0")

        # Profit factor
        metrics.profit_factor = float(metrics.gross_profit / metrics.gross_loss) if metrics.gross_loss > 0 else float('inf')

        # Expectancy
        if metrics.total_trades > 0:
            metrics.expectancy = (metrics.gross_profit - metrics.gross_loss) / Decimal(str(metrics.total_trades))

        # Best/Worst trades
        metrics.best_trade = max(pnls) if pnls else Decimal("0")
        metrics.worst_trade = min(pnls) if pnls else Decimal("0")
        metrics.largest_win = max((t.pnl for t in winning), default=Decimal("0"))
        metrics.largest_loss = min((t.pnl for t in losing), default=Decimal("0"))

        # Consecutive wins/losses
        consec_wins = 0
        consec_losses = 0
        max_consec_wins = 0
        max_consec_losses = 0

        for t in trades:
            if t.pnl > 0:
                consec_wins += 1
                consec_losses = 0
                max_consec_wins = max(max_consec_wins, consec_wins)
            else:
                consec_losses += 1
                consec_wins = 0
                max_consec_losses = max(max_consec_losses, consec_losses)

        metrics.consecutive_wins = consec_wins
        metrics.consecutive_losses = consec_losses
        metrics.max_consecutive_wins = max_consec_wins
        metrics.max_consecutive_losses = max_consec_losses

        # Trade duration
        durations = [t.duration_sec for t in trades]
        metrics.avg_trade_duration = statistics.mean(durations) if durations else 0

        # MAE/MFE
        maes = [t.mae for t in trades]
        mfes = [t.mfe for t in trades]
        metrics.avg_mae = sum(maes) / len(maes) if maes else Decimal("0")
        metrics.avg_mfe = sum(mfes) / len(mfes) if mfes else Decimal("0")
        metrics.mae_mfe_ratio = float(metrics.avg_mae / metrics.avg_mfe) if metrics.avg_mfe > 0 else 0

        # Drawdown from equity curve
        self._calculate_drawdown_metrics(metrics)

        # Risk-adjusted returns
        self._calculate_risk_metrics(metrics)

        return metrics

    def _calculate_drawdown_metrics(self, metrics: PerformanceMetrics):
        """Calculate drawdown metrics from equity curve."""
        if not self.equity_curve:
            return

        # Filter equity curve to period
        period_curve = [
            p for p in self.equity_curve
            if datetime.fromisoformat(p["timestamp"]) >= metrics.period_start
            and datetime.fromisoformat(p["timestamp"]) <= metrics.period_end
        ]

        if not period_curve:
            return

        peak = Decimal("0")
        max_dd = Decimal("0")
        max_dd_pct = 0.0

        for point in period_curve:
            equity = Decimal(point["equity"])
            if equity > peak:
                peak = equity
            if peak > 0:
                dd = peak - equity
                dd_pct = float(dd / peak)
                if dd > max_dd:
                    max_dd = dd
                if dd_pct > max_dd_pct:
                    max_dd_pct = dd_pct

        metrics.max_drawdown = max_dd
        metrics.max_drawdown_pct = max_dd_pct

        # Current drawdown
        if self.equity_curve:
            current_equity = Decimal(self.equity_curve[-1]["equity"])
            all_time_peak = max(Decimal(p["equity"]) for p in self.equity_curve)
            if all_time_peak > 0:
                metrics.current_drawdown = all_time_peak - current_equity

    def _calculate_risk_metrics(self, metrics: PerformanceMetrics):
        """Calculate Sharpe, Sortino, Calmar ratios."""
        if not self.daily_returns:
            return

        # Filter to period
        period_returns = [
            Decimal(r["return"]) for r in self.daily_returns
            if datetime.fromisoformat(r["date"]) >= metrics.period_start.date()
            and datetime.fromisoformat(r["date"]) <= metrics.period_end.date()
        ]

        if len(period_returns) < 2:
            return

        returns = [float(r) for r in period_returns]
        avg_return = statistics.mean(returns)
        std_return = statistics.stdev(returns) if len(returns) > 1 else 0

        # Sharpe (assuming 0 risk-free, daily)
        if std_return > 0:
            metrics.sharpe_ratio = avg_return / std_return * (252 ** 0.5)

        # Sortino
        downside = [r for r in returns if r < 0]
        downside_std = statistics.stdev(downside) if len(downside) > 1 else 0
        if downside_std > 0:
            metrics.sortino_ratio = avg_return / downside_std * (252 ** 0.5)

        # Calmar
        if metrics.max_drawdown_pct > 0:
            annual_return = avg_return * 252
            metrics.calmar_ratio = annual_return / metrics.max_drawdown_pct

    def _generate_summary(self, metrics: PerformanceMetrics) -> Dict:
        """Generate executive summary."""
        return {
            "total_trades": metrics.total_trades,
            "win_rate_pct": round(metrics.win_rate * 100, 2),
            "net_profit": str(metrics.net_profit),
            "profit_factor": round(metrics.profit_factor, 2) if metrics.profit_factor != float('inf') else "inf",
            "max_drawdown_pct": round(metrics.max_drawdown_pct * 100, 2),
            "sharpe_ratio": round(metrics.sharpe_ratio, 2),
            "avg_trade_duration_hours": round(metrics.avg_trade_duration / 3600, 2),
            "expectancy_per_trade": str(metrics.expectancy)
        }

    def _analyze_by_strategy(self, trades: List[TradeRecord]) -> Dict:
        """Analyze performance by strategy."""
        by_strategy = defaultdict(list)
        for t in trades:
            by_strategy[t.strategy].append(t)

        result = {}
        for strategy, strat_trades in by_strategy.items():
            pnls = [t.pnl for t in strat_trades]
            winning = [t for t in strat_trades if t.pnl > 0]
            losing = [t for t in strat_trades if t.pnl < 0]

            result[strategy] = {
                "trades": len(strat_trades),
                "wins": len(winning),
                "losses": len(losing),
                "win_rate": len(winning) / len(strat_trades) if strat_trades else 0,
                "total_pnl": str(sum(pnls)),
                "avg_pnl": str(sum(pnls) / len(pnls)) if pnls else "0",
                "best_trade": str(max(pnls)) if pnls else "0",
                "worst_trade": str(min(pnls)) if pnls else "0",
                "avg_duration_hours": statistics.mean([t.duration_sec for t in strat_trades]) / 3600 if strat_trades else 0
            }

        return result

    def _analyze_by_symbol(self, trades: List[TradeRecord]) -> Dict:
        """Analyze performance by symbol."""
        by_symbol = defaultdict(list)
        for t in trades:
            by_symbol[t.symbol].append(t)

        result = {}
        for symbol, sym_trades in by_symbol.items():
            pnls = [t.pnl for t in sym_trades]
            winning = [t for t in sym_trades if t.pnl > 0]

            result[symbol] = {
                "trades": len(sym_trades),
                "wins": len(winning),
                "win_rate": len(winning) / len(sym_trades) if sym_trades else 0,
                "total_pnl": str(sum(pnls)),
                "avg_pnl": str(sum(pnls) / len(pnls)) if pnls else "0",
                "volume": str(sum(t.quantity * t.entry_price for t in sym_trades))
            }

        return result

    def _analyze_by_side(self, trades: List[TradeRecord]) -> Dict:
        """Analyze performance by side (long/short)."""
        by_side = defaultdict(list)
        for t in trades:
            by_side[t.side].append(t)

        result = {}
        for side, side_trades in by_side.items():
            pnls = [t.pnl for t in side_trades]
            winning = [t for t in side_trades if t.pnl > 0]

            result[side] = {
                "trades": len(side_trades),
                "wins": len(winning),
                "win_rate": len(winning) / len(side_trades) if side_trades else 0,
                "total_pnl": str(sum(pnls)),
                "avg_pnl": str(sum(pnls) / len(pnls)) if pnls else "0"
            }

        return result

    def _analyze_by_exit_reason(self, trades: List[TradeRecord]) -> Dict:
        """Analyze performance by exit reason."""
        by_reason = defaultdict(list)
        for t in trades:
            by_reason[t.exit_reason].append(t)

        result = {}
        for reason, reason_trades in by_reason.items():
            pnls = [t.pnl for t in reason_trades]
            winning = [t for t in reason_trades if t.pnl > 0]

            result[reason] = {
                "trades": len(reason_trades),
                "wins": len(winning),
                "win_rate": len(winning) / len(reason_trades) if reason_trades else 0,
                "total_pnl": str(sum(pnls)),
                "avg_pnl": str(sum(pnls) / len(pnls)) if pnls else "0"
            }

        return result

    def _calculate_monthly_returns(self, trades: List[TradeRecord]) -> Dict:
        """Calculate monthly returns."""
        by_month = defaultdict(Decimal)

        for t in trades:
            month_key = t.exit_time.strftime("%Y-%m")
            by_month[month_key] += t.pnl

        return {k: str(v) for k, v in sorted(by_month.items())}

    def _render_html(self, report: Dict) -> str:
        """Render report as HTML."""
        html = f"""
        <!DOCTYPE html>
        <html>
        <head>
            <title>Trading Performance Report</title>
            <style>
                body {{ font-family: Arial, sans-serif; margin: 20px; }}
                .summary {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 15px; margin-bottom: 30px; }}
                .metric {{ background: #f5f5f5; padding: 15px; border-radius: 5px; }}
                .metric h3 {{ margin: 0 0 5px 0; font-size: 14px; color: #666; }}
                .metric .value {{ font-size: 24px; font-weight: bold; }}
                .positive {{ color: green; }}
                .negative {{ color: red; }}
                table {{ width: 100%; border-collapse: collapse; margin-bottom: 20px; }}
                th, td {{ padding: 10px; text-align: left; border-bottom: 1px solid #ddd; }}
                th {{ background: #f0f0f0; }}
            </style>
        </head>
        <body>
            <h1>Trading Performance Report</h1>
            <p>Generated: {report['generated_at']}</p>
            <p>Period: {report['period']} ({report['period_start']} to {report['period_end']})</p>

            <div class="summary">
        """

        summary = report['summary']
        for key, value in summary.items():
            css_class = "positive" if isinstance(value, (int, float)) and value > 0 else "negative" if isinstance(value, (int, float)) and value < 0 else ""
            html += f"""
                <div class="metric">
                    <h3>{key.replace('_', ' ').title()}</h3>
                    <div class="value {css_class}">{value}</div>
                </div>
            """

        html += """
            </div>

            <h2>By Strategy</h2>
            <table>
                <tr><th>Strategy</th><th>Trades</th><th>Win Rate</th><th>Total PnL</th><th>Avg PnL</th></tr>
        """

        for strat, data in report['by_strategy'].items():
            html += f"""
                <tr>
                    <td>{strat}</td>
                    <td>{data['trades']}</td>
                    <td>{data['win_rate']*100:.1f}%</td>
                    <td>{data['total_pnl']}</td>
                    <td>{data['avg_pnl']}</td>
                </tr>
            """

        html += """
            </table>

            <h2>By Symbol</h2>
            <table>
                <tr><th>Symbol</th><th>Trades</th><th>Win Rate</th><th>Total PnL</th><th>Volume</th></tr>
        """

        for symbol, data in report['by_symbol'].items():
            html += f"""
                <tr>
                    <td>{symbol}</td>
                    <td>{data['trades']}</td>
                    <td>{data['win_rate']*100:.1f}%</td>
                    <td>{data['total_pnl']}</td>
                    <td>{data['volume']}</td>
                </tr>
            """

        html += """
            </table>
        </body>
        </html>
        """

        return html

    def _render_markdown(self, report: Dict) -> str:
        """Render report as Markdown."""
        md = f"# Trading Performance Report\n\n"
        md += f"**Generated:** {report['generated_at']}\n\n"
        md += f"**Period:** {report['period']} ({report['period_start']} to {report['period_end']})\n\n"

        md += "## Summary\n\n"
        for key, value in report['summary'].items():
            md += f"- **{key.replace('_', ' ').title()}:** {value}\n"

        md += "\n## By Strategy\n\n"
        md += "| Strategy | Trades | Win Rate | Total PnL | Avg PnL |\n"
        md += "|----------|--------|----------|-----------|---------|\n"
        for strat, data in report['by_strategy'].items():
            md += f"| {strat} | {data['trades']} | {data['win_rate']*100:.1f}% | {data['total_pnl']} | {data['avg_pnl']} |\n"

        md += "\n## By Symbol\n\n"
        md += "| Symbol | Trades | Win Rate | Total PnL | Volume |\n"
        md += "|--------|--------|----------|-----------|--------|\n"
        for symbol, data in report['by_symbol'].items():
            md += f"| {symbol} | {data['trades']} | {data['win_rate']*100:.1f}% | {data['total_pnl']} | {data['volume']} |\n"

        return md

    def _render_text(self, report: Dict) -> str:
        """Render report as plain text."""
        lines = [
            "=" * 60,
            "TRADING PERFORMANCE REPORT",
            "=" * 60,
            f"Generated: {report['generated_at']}",
            f"Period: {report['period']} ({report['period_start']} to {report['period_end']})",
            "",
            "SUMMARY",
            "-" * 20
        ]

        for key, value in report['summary'].items():
            lines.append(f"  {key.replace('_', ' ').title()}: {value}")

        lines.extend(["", "BY STRATEGY", "-" * 20])
        lines.append(f"{'Strategy':<20} {'Trades':>8} {'Win%':>8} {'PnL':>15} {'Avg':>15}")
        for strat, data in report['by_strategy'].items():
            lines.append(f"{strat:<20} {data['trades']:>8} {data['win_rate']*100:>7.1f}% {data['total_pnl']:>15} {data['avg_pnl']:>15}")

        lines.extend(["", "BY SYMBOL", "-" * 20])
        lines.append(f"{'Symbol':<15} {'Trades':>8} {'Win%':>8} {'PnL':>15} {'Volume':>15}")
        for symbol, data in report['by_symbol'].items():
            lines.append(f"{symbol:<15} {data['trades']:>8} {data['win_rate']*100:>7.1f}% {data['total_pnl']:>15} {data['volume']:>15}")

        return "\n".join(lines)

    def export_trades(self, format: ReportFormat = ReportFormat.JSON) -> str:
        """Export all trades."""
        if format == ReportFormat.JSON:
            return json.dumps([t.to_dict() for t in self.trades], indent=2)
        elif format == ReportFormat.MARKDOWN:
            md = "# Trade History\n\n"
            md += "| Trade ID | Symbol | Side | Qty | Entry | Exit | PnL | Strategy | Duration |\n"
            md += "|----------|--------|------|-----|-------|------|-----|----------|----------|\n"
            for t in self.trades:
                md += f"| {t.trade_id} | {t.symbol} | {t.side} | {t.quantity} | {t.entry_price} | {t.exit_price} | {t.pnl} | {t.strategy} | {t.duration_sec}s |\n"
            return md
        return ""

    def get_trade_statistics(self) -> Dict:
        """Get overall trade statistics."""
        if not self.trades:
            return {}

        return {
            "total_trades": len(self.trades),
            "total_pnl": str(sum(t.pnl for t in self.trades)),
            "win_rate": len([t for t in self.trades if t.pnl > 0]) / len(self.trades),
            "avg_pnl": str(sum(t.pnl for t in self.trades) / len(self.trades)),
            "strategies": list(set(t.strategy for t in self.trades)),
            "symbols": list(set(t.symbol for t in self.trades)),
            "date_range": {
                "first": min(t.exit_time for t in self.trades).isoformat(),
                "last": max(t.exit_time for t in self.trades).isoformat()
            }
        }


def create_trade_from_position(position, exit_price: Decimal, exit_reason: str) -> TradeRecord:
    """Create a trade record from a closed position."""
    if position.side.value == "long":
        pnl = (exit_price - position.entry_price) * position.size
        side = "buy"
    else:
        pnl = (position.entry_price - exit_price) * position.size
        side = "sell"

    return TradeRecord(
        trade_id=f"trade_{position.position_id}",
        symbol=position.symbol,
        side=side,
        quantity=position.size,
        entry_price=position.entry_price,
        exit_price=exit_price,
        entry_time=position.entry_time,
        exit_time=position.exit_time or datetime.now(timezone.utc),
        pnl=pnl - position.fees_paid,
        fees=position.fees_paid,
        strategy=position.strategy,
        position_id=position.position_id,
        exit_reason=exit_reason,
        duration_sec=int((position.exit_time - position.entry_time).total_seconds()) if position.exit_time else 0,
        mae=Decimal("0"),  # Would need tick data
        mfe=Decimal("0")
    )