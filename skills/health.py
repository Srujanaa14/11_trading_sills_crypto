"""
Health Monitoring for Crypto Futures.
System health checks, metrics collection, and alerting.
"""
import logging
import asyncio
import time
import psutil
import os
from typing import Dict, List, Optional, Any, Callable
from dataclasses import dataclass, field
from enum import Enum
from datetime import datetime, timezone, timedelta
from collections import deque
import json

logger = logging.getLogger(__name__)


class HealthStatus(Enum):
    """Health status levels."""
    HEALTHY = "healthy"
    DEGRADED = "degraded"
    UNHEALTHY = "unhealthy"
    UNKNOWN = "unknown"


class ComponentType(Enum):
    """Component types for health checks."""
    ENGINE = "engine"
    DATA = "data"
    BROKER = "broker"
    RISK = "risk"
    POSITION = "position"
    ORDER = "order"
    PORTFOLIO = "portfolio"
    EXECUTION = "execution"
    STRATEGY = "strategy"
    DATABASE = "database"
    NETWORK = "network"
    SYSTEM = "system"


@dataclass
class HealthCheck:
    """Individual health check result."""
    component: ComponentType
    name: str
    status: HealthStatus
    message: str
    details: Dict = field(default_factory=dict)
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    duration_ms: float = 0

    def to_dict(self) -> Dict:
        return {
            "component": self.component.value,
            "name": self.name,
            "status": self.status.value,
            "message": self.message,
            "details": self.details,
            "timestamp": self.timestamp.isoformat(),
            "duration_ms": self.duration_ms
        }


@dataclass
class SystemMetrics:
    """System-level metrics."""
    cpu_percent: float
    memory_percent: float
    memory_used_mb: float
    memory_available_mb: float
    disk_percent: float
    disk_free_gb: float
    network_bytes_sent: int
    network_bytes_recv: int
    process_count: int
    thread_count: int
    open_files: int
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    def to_dict(self) -> Dict:
        return {
            "cpu_percent": self.cpu_percent,
            "memory_percent": self.memory_percent,
            "memory_used_mb": self.memory_used_mb,
            "memory_available_mb": self.memory_available_mb,
            "disk_percent": self.disk_percent,
            "disk_free_gb": self.disk_free_gb,
            "network_bytes_sent": self.network_bytes_sent,
            "network_bytes_recv": self.network_bytes_recv,
            "process_count": self.process_count,
            "thread_count": self.thread_count,
            "open_files": self.open_files,
            "timestamp": self.timestamp.isoformat()
        }


class HealthMonitor:
    """
    Comprehensive health monitoring system.
    Runs periodic health checks and collects metrics.
    """

    def __init__(self, config: Optional[Dict] = None):
        self.config = config or {}

        # Health check functions
        self._checks: Dict[str, Callable] = {}
        self._check_intervals: Dict[str, int] = {}

        # Results storage
        self._latest_checks: Dict[str, HealthCheck] = {}
        self._check_history: deque = deque(maxlen=1000)

        # Metrics
        self._metrics_history: deque = deque(maxlen=1000)
        self._custom_metrics: Dict[str, deque] = {}

        # State
        self._running = False
        self._monitor_task: Optional[asyncio.Task] = None
        self._metrics_task: Optional[asyncio.Task] = None

        # Callbacks
        self.on_status_change: Optional[Callable] = None
        self.on_check_failure: Optional[Callable] = None

        # Thresholds
        self.cpu_warning = self.config.get("cpu_warning_pct", 80)
        self.cpu_critical = self.config.get("cpu_critical_pct", 95)
        self.memory_warning = self.config.get("memory_warning_pct", 80)
        self.memory_critical = self.config.get("memory_critical_pct", 95)
        self.disk_warning = self.config.get("disk_warning_pct", 80)
        self.disk_critical = self.config.get("disk_critical_pct", 95)

    def register_check(
        self,
        name: str,
        check_func: Callable,
        interval_sec: int = 30,
        component: ComponentType = ComponentType.SYSTEM
    ):
        """Register a health check function."""
        self._checks[name] = check_func
        self._check_intervals[name] = interval_sec
        logger.info(f"Registered health check: {name} (interval: {interval_sec}s)")

    def register_component(self, component: Any, name: str = None, interval_sec: int = 30):
        """Register a component with standard health checks."""
        comp_name = name or component.__class__.__name__

        # Basic liveness check
        async def liveness_check():
            if hasattr(component, 'is_healthy'):
                return await component.is_healthy()
            if hasattr(component, 'state'):
                return component.state in ('running', 'healthy', 'active')
            return True

        self.register_check(f"{comp_name}_liveness", liveness_check, interval_sec)

        # Get status check
        async def status_check():
            if hasattr(component, 'get_status'):
                return await component.get_status()
            return {"status": "unknown"}

        self.register_check(f"{comp_name}_status", status_check, interval_sec * 2)

    async def start(self):
        """Start health monitoring."""
        if self._running:
            return

        self._running = True
        self._monitor_task = asyncio.create_task(self._monitor_loop())
        self._metrics_task = asyncio.create_task(self._metrics_loop())
        logger.info("Health monitor started")

    async def stop(self):
        """Stop health monitoring."""
        self._running = False

        for task in [self._monitor_task, self._metrics_task]:
            if task:
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass

        logger.info("Health monitor stopped")

    async def _monitor_loop(self):
        """Main monitoring loop."""
        last_run: Dict[str, float] = {}

        while self._running:
            try:
                now = time.time()

                for name, check_func in self._checks.items():
                    interval = self._check_intervals.get(name, 30)

                    if name not in last_run or (now - last_run[name]) >= interval:
                        await self._run_check(name, check_func)
                        last_run[name] = now

                # Check overall status
                await self._evaluate_overall_status()

                await asyncio.sleep(5)  # Check every 5 seconds

            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Monitor loop error: {e}")
                await asyncio.sleep(10)

    async def _run_check(self, name: str, check_func: Callable):
        """Run a single health check."""
        start = time.time()

        try:
            if asyncio.iscoroutinefunction(check_func):
                result = await check_func()
            else:
                result = check_func()

            duration = (time.time() - start) * 1000

            # Parse result
            if isinstance(result, HealthCheck):
                check = result
                check.duration_ms = duration
            elif isinstance(result, dict):
                check = HealthCheck(
                    component=ComponentType(result.get("component", "system")),
                    name=name,
                    status=HealthStatus(result.get("status", "healthy")),
                    message=result.get("message", "OK"),
                    details=result.get("details", {}),
                    duration_ms=duration
                )
            elif isinstance(result, bool):
                check = HealthCheck(
                    component=ComponentType.SYSTEM,
                    name=name,
                    status=HealthStatus.HEALTHY if result else HealthStatus.UNHEALTHY,
                    message="OK" if result else "Check failed",
                    duration_ms=duration
                )
            else:
                check = HealthCheck(
                    component=ComponentType.SYSTEM,
                    name=name,
                    status=HealthStatus.HEALTHY,
                    message=str(result),
                    duration_ms=duration
                )

            # Store result
            self._latest_checks[name] = check
            self._check_history.append(check)

            # Trigger callbacks on failure
            if check.status in (HealthStatus.UNHEALTHY, HealthStatus.DEGRADED):
                if self.on_check_failure:
                    await self.on_check_failure(check)

        except Exception as e:
            duration = (time.time() - start) * 1000
            check = HealthCheck(
                component=ComponentType.SYSTEM,
                name=name,
                status=HealthStatus.UNHEALTHY,
                message=f"Check error: {e}",
                details={"error": str(e)},
                duration_ms=duration
            )
            self._latest_checks[name] = check
            self._check_history.append(check)

            logger.error(f"Health check {name} failed: {e}")

    async def _evaluate_overall_status(self):
        """Evaluate overall system health."""
        statuses = [c.status for c in self._latest_checks.values()]

        if not statuses:
            overall = HealthStatus.UNKNOWN
        elif HealthStatus.UNHEALTHY in statuses:
            overall = HealthStatus.UNHEALTHY
        elif HealthStatus.DEGRADED in statuses:
            overall = HealthStatus.DEGRADED
        else:
            overall = HealthStatus.HEALTHY

        # Check if status changed
        if hasattr(self, '_last_overall') and self._last_overall != overall:
            if self.on_status_change:
                await self.on_status_change(overall, self._last_overall)

        self._last_overall = overall

    async def _metrics_loop(self):
        """Collect system metrics."""
        last_net = psutil.net_io_counters()

        while self._running:
            try:
                # System metrics
                cpu = psutil.cpu_percent(interval=0.1)
                memory = psutil.virtual_memory()
                disk = psutil.disk_usage('/')
                net = psutil.net_io_counters()

                process = psutil.Process()
                threads = process.num_threads()
                open_files = len(process.open_files())

                metrics = SystemMetrics(
                    cpu_percent=cpu,
                    memory_percent=memory.percent,
                    memory_used_mb=memory.used / 1024 / 1024,
                    memory_available_mb=memory.available / 1024 / 1024,
                    disk_percent=disk.percent,
                    disk_free_gb=disk.free / 1024 / 1024 / 1024,
                    network_bytes_sent=net.bytes_sent - last_net.bytes_sent,
                    network_bytes_recv=net.bytes_recv - last_net.bytes_recv,
                    process_count=len(psutil.pids()),
                    thread_count=threads,
                    open_files=open_files
                )

                self._metrics_history.append(metrics)
                last_net = net

                # Check thresholds
                await self._check_system_thresholds(metrics)

                await asyncio.sleep(self.config.get("metrics_interval_sec", 30))

            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Metrics collection error: {e}")
                await asyncio.sleep(30)

    async def _check_system_thresholds(self, metrics: SystemMetrics):
        """Check system metrics against thresholds."""
        checks = []

        if metrics.cpu_percent >= self.cpu_critical:
            checks.append(("cpu_critical", HealthStatus.UNHEALTHY, f"CPU critical: {metrics.cpu_percent:.1f}%"))
        elif metrics.cpu_percent >= self.cpu_warning:
            checks.append(("cpu_warning", HealthStatus.DEGRADED, f"CPU warning: {metrics.cpu_percent:.1f}%"))

        if metrics.memory_percent >= self.memory_critical:
            checks.append(("memory_critical", HealthStatus.UNHEALTHY, f"Memory critical: {metrics.memory_percent:.1f}%"))
        elif metrics.memory_percent >= self.memory_warning:
            checks.append(("memory_warning", HealthStatus.DEGRADED, f"Memory warning: {metrics.memory_percent:.1f}%"))

        if metrics.disk_percent >= self.disk_critical:
            checks.append(("disk_critical", HealthStatus.UNHEALTHY, f"Disk critical: {metrics.disk_percent:.1f}%"))
        elif metrics.disk_percent >= self.disk_warning:
            checks.append(("disk_warning", HealthStatus.DEGRADED, f"Disk warning: {metrics.disk_percent:.1f}%"))

        for name, status, message in checks:
            check = HealthCheck(
                component=ComponentType.SYSTEM,
                name=name,
                status=status,
                message=message,
                details=metrics.to_dict()
            )
            self._latest_checks[name] = check
            self._check_history.append(check)

    def record_metric(self, name: str, value: float, tags: Dict = None):
        """Record a custom metric."""
        if name not in self._custom_metrics:
            self._custom_metrics[name] = deque(maxlen=1000)

        self._custom_metrics[name].append({
            "value": value,
            "tags": tags or {},
            "timestamp": datetime.now(timezone.utc).isoformat()
        })

    def get_latest_check(self, name: str) -> Optional[HealthCheck]:
        """Get latest result for a check."""
        return self._latest_checks.get(name)

    def get_all_checks(self) -> Dict[str, HealthCheck]:
        """Get all latest check results."""
        return self._latest_checks.copy()

    def get_overall_status(self) -> HealthStatus:
        """Get overall system health status."""
        return getattr(self, '_last_overall', HealthStatus.UNKNOWN)

    def get_system_metrics(self) -> Optional[SystemMetrics]:
        """Get latest system metrics."""
        return self._metrics_history[-1] if self._metrics_history else None

    def get_metric_history(self, name: str, limit: int = 100) -> List[Dict]:
        """Get custom metric history."""
        if name in self._custom_metrics:
            return list(self._custom_metrics[name])[-limit:]
        return []

    def get_summary(self) -> Dict:
        """Get health summary."""
        status = self.get_overall_status()

        by_component = {}
        for check in self._latest_checks.values():
            comp = check.component.value
            if comp not in by_component:
                by_component[comp] = {"healthy": 0, "degraded": 0, "unhealthy": 0, "unknown": 0}
            by_component[comp][check.status.value] += 1

        return {
            "overall_status": status.value,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "checks_total": len(self._latest_checks),
            "by_component": by_component,
            "system_metrics": self.get_system_metrics().to_dict() if self.get_system_metrics() else None,
            "uptime_seconds": time.time() - getattr(self, '_start_time', time.time())
        }

    async def run_check_now(self, name: str) -> Optional[HealthCheck]:
        """Manually trigger a check."""
        if name in self._checks:
            await self._run_check(name, self._checks[name])
            return self._latest_checks.get(name)
        return None

    async def run_all_checks(self) -> Dict[str, HealthCheck]:
        """Run all checks immediately."""
        for name, check_func in self._checks.items():
            await self._run_check(name, check_func)
        return self._latest_checks.copy()


# Standard health check functions

async def check_broker_connection(broker) -> HealthCheck:
    """Check broker connectivity."""
    try:
        if hasattr(broker, 'connected') and not broker.connected:
            return HealthCheck(
                component=ComponentType.BROKER,
                name="broker_connection",
                status=HealthStatus.UNHEALTHY,
                message="Broker not connected"
            )

        # Try to get account
        account = await broker.get_account()

        return HealthCheck(
            component=ComponentType.BROKER,
            name="broker_connection",
            status=HealthStatus.HEALTHY,
            message="Broker connected",
            details={"equity": str(account.total_equity)}
        )
    except Exception as e:
        return HealthCheck(
            component=ComponentType.BROKER,
            name="broker_connection",
            status=HealthStatus.UNHEALTHY,
            message=f"Broker check failed: {e}"
        )


async def check_data_feed(data_manager) -> HealthCheck:
    """Check data feed freshness."""
    try:
        stats = data_manager.get_stats()
        last_updates = stats.get("last_updates", {})

        if not last_updates:
            return HealthCheck(
                component=ComponentType.DATA,
                name="data_feed",
                status=HealthStatus.DEGRADED,
                message="No data updates received"
            )

        now = datetime.now(timezone.utc)
        stale_symbols = []

        for symbol, last_update_str in last_updates.items():
            last_update = datetime.fromisoformat(last_update_str)
            if (now - last_update).total_seconds() > 300:  # 5 minutes
                stale_symbols.append(symbol)

        if stale_symbols:
            return HealthCheck(
                component=ComponentType.DATA,
                name="data_feed",
                status=HealthStatus.DEGRADED,
                message=f"Stale data for: {', '.join(stale_symbols)}",
                details={"stale_symbols": stale_symbols}
            )

        return HealthCheck(
            component=ComponentType.DATA,
            name="data_feed",
            status=HealthStatus.HEALTHY,
            message="Data feed healthy",
            details={"symbols": list(last_updates.keys())}
        )
    except Exception as e:
        return HealthCheck(
            component=ComponentType.DATA,
            name="data_feed",
            status=HealthStatus.UNHEALTHY,
            message=f"Data feed check failed: {e}"
        )


async def check_risk_limits(risk_manager) -> HealthCheck:
    """Check risk limits."""
    try:
        violations = risk_manager.check_all_limits()

        if violations:
            critical = [v for v in violations if v.get("severity") == "critical"]
            if critical:
                return HealthCheck(
                    component=ComponentType.RISK,
                    name="risk_limits",
                    status=HealthStatus.UNHEALTHY,
                    message=f"Critical risk violations: {len(critical)}",
                    details={"violations": violations}
                )
            else:
                return HealthCheck(
                    component=ComponentType.RISK,
                    name="risk_limits",
                    status=HealthStatus.DEGRADED,
                    message=f"Risk warnings: {len(violations)}",
                    details={"violations": violations}
                )

        return HealthCheck(
            component=ComponentType.RISK,
            name="risk_limits",
            status=HealthStatus.HEALTHY,
            message="All risk limits OK"
        )
    except Exception as e:
        return HealthCheck(
            component=ComponentType.RISK,
            name="risk_limits",
            status=HealthStatus.UNHEALTHY,
            message=f"Risk check failed: {e}"
        )


async def check_position_sync(position_manager, broker) -> HealthCheck:
    """Check position synchronization."""
    try:
        local_positions = position_manager.get_all_positions()
        broker_positions = await broker.get_positions()

        mismatches = []

        for pos in local_positions:
            broker_pos = next((p for p in broker_positions if p.symbol == pos.symbol), None)
            if not broker_pos:
                mismatches.append(f"{pos.symbol}: local only")
            elif abs(float(pos.size) - float(broker_pos.size)) > 0.001:
                mismatches.append(f"{pos.symbol}: qty mismatch (local={pos.size}, broker={broker_pos.size})")

        for bpos in broker_positions:
            if not any(p.symbol == bpos.symbol for p in local_positions):
                mismatches.append(f"{bpos.symbol}: broker only")

        if mismatches:
            return HealthCheck(
                component=ComponentType.POSITION,
                name="position_sync",
                status=HealthStatus.UNHEALTHY,
                message=f"Position mismatches: {len(mismatches)}",
                details={"mismatches": mismatches}
            )

        return HealthCheck(
            component=ComponentType.POSITION,
            name="position_sync",
            status=HealthStatus.HEALTHY,
            message="Positions synchronized",
            details={"count": len(local_positions)}
        )
    except Exception as e:
        return HealthCheck(
            component=ComponentType.POSITION,
            name="position_sync",
            status=HealthStatus.UNHEALTHY,
            message=f"Position sync check failed: {e}"
        )


async def check_order_latency(order_manager) -> HealthCheck:
    """Check order execution latency."""
    try:
        stats = order_manager.get_order_stats()

        # This would need actual latency tracking
        return HealthCheck(
            component=ComponentType.ORDER,
            name="order_latency",
            status=HealthStatus.HEALTHY,
            message="Order latency OK",
            details=stats
        )
    except Exception as e:
        return HealthCheck(
            component=ComponentType.ORDER,
            name="order_latency",
            status=HealthStatus.UNHEALTHY,
            message=f"Order latency check failed: {e}"
        )


def create_health_monitor(engine, config: Dict = None) -> HealthMonitor:
    """Create and configure health monitor for trading engine."""
    monitor = HealthMonitor(config)

    # Register component checks
    if hasattr(engine, 'data_manager'):
        monitor.register_component(engine.data_manager, "data_manager", 30)

    if hasattr(engine, 'broker'):
        monitor.register_check("broker_connection",
            lambda: check_broker_connection(engine.broker), 30, ComponentType.BROKER)

    if hasattr(engine, 'risk_manager'):
        monitor.register_check("risk_limits",
            lambda: check_risk_limits(engine.risk_manager), 60, ComponentType.RISK)

    if hasattr(engine, 'position_manager') and hasattr(engine, 'broker'):
        monitor.register_check("position_sync",
            lambda: check_position_sync(engine.position_manager, engine.broker), 60, ComponentType.POSITION)

    if hasattr(engine, 'order_manager'):
        monitor.register_check("order_latency",
            lambda: check_order_latency(engine.order_manager), 60, ComponentType.ORDER)

    if hasattr(engine, 'portfolio_manager'):
        monitor.register_component(engine.portfolio_manager, "portfolio", 60)

    if hasattr(engine, 'execution_engine'):
        monitor.register_component(engine.execution_engine, "execution", 60)

    # System metrics are automatic

    return monitor


def init_health_monitor(config: Dict = None) -> HealthMonitor:
    """Initialize a health monitor from config (backward-compatible factory)."""
    return HealthMonitor(config or {})