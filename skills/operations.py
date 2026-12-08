"""
Operations Module for Crypto Futures.
Operational utilities: scheduling, maintenance, deployment helpers.
"""
import logging
import asyncio
import json
import subprocess
import os
import signal
from typing import Dict, List, Optional, Any, Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone, timedelta
from pathlib import Path
from enum import Enum
import sys

logger = logging.getLogger(__name__)


class MaintenanceTask(Enum):
    """Maintenance task types."""
    DAILY_RESET = "daily_reset"
    WEEKLY_REPORT = "weekly_report"
    CLEANUP_LOGS = "cleanup_logs"
    CLEANUP_SNAPSHOTS = "cleanup_snapshots"
    BACKUP_STATE = "backup_state"
    HEALTH_CHECK = "health_check"
    RISK_REVIEW = "risk_review"
    PERFORMANCE_ANALYSIS = "performance_analysis"


@dataclass
class ScheduledTask:
    """Scheduled task definition."""
    name: str
    task_type: MaintenanceTask
    cron_expression: str  # cron-style schedule
    callback: Callable
    enabled: bool = True
    last_run: Optional[datetime] = None
    next_run: Optional[datetime] = None
    run_count: int = 0
    timeout_sec: int = 300

    def to_dict(self) -> Dict:
        return {
            "name": self.name,
            "task_type": self.task_type.value,
            "cron_expression": self.cron_expression,
            "enabled": self.enabled,
            "last_run": self.last_run.isoformat() if self.last_run else None,
            "next_run": self.next_run.isoformat() if self.next_run else None,
            "run_count": self.run_count
        }


class TaskScheduler:
    """
    Cron-like task scheduler for maintenance operations.
    """

    def __init__(self):
        self.tasks: Dict[str, ScheduledTask] = {}
        self._running = False
        self._scheduler_task: Optional[asyncio.Task] = None

    def add_task(self, task: ScheduledTask):
        """Add a scheduled task."""
        self.tasks[task.name] = task
        logger.info(f"Added scheduled task: {task.name} ({task.cron_expression})")

    def remove_task(self, name: str) -> bool:
        """Remove a scheduled task."""
        if name in self.tasks:
            del self.tasks[name]
            return True
        return False

    def enable_task(self, name: str, enabled: bool = True):
        """Enable/disable a task."""
        if name in self.tasks:
            self.tasks[name].enabled = enabled

    async def start(self):
        """Start the scheduler."""
        if self._running:
            return

        self._running = True
        self._scheduler_task = asyncio.create_task(self._scheduler_loop())
        logger.info("Task scheduler started")

    async def stop(self):
        """Stop the scheduler."""
        self._running = False

        if self._scheduler_task:
            self._scheduler_task.cancel()
            try:
                await self._scheduler_task
            except asyncio.CancelledError:
                pass

        logger.info("Task scheduler stopped")

    async def _scheduler_loop(self):
        """Main scheduler loop."""
        while self._running:
            try:
                now = datetime.now(timezone.utc)

                for task in self.tasks.values():
                    if not task.enabled:
                        continue

                    if self._should_run(task, now):
                        await self._run_task(task)

                await asyncio.sleep(30)  # Check every 30 seconds

            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Scheduler loop error: {e}")
                await asyncio.sleep(60)

    def _should_run(self, task: ScheduledTask, now: datetime) -> bool:
        """Check if task should run (simple cron evaluation)."""
        # Simple implementation - in production use croniter or similar
        if task.last_run is None:
            return True

        # Parse cron expression (simplified: only supports daily at specific time)
        # Format: "HH:MM" for daily, or "DOW HH:MM" for weekly
        parts = task.cron_expression.split()

        if len(parts) == 1:
            # Daily at HH:MM
            target_time = parts[0]
            target_hour, target_min = map(int, target_time.split(":"))

            # Check if we're past the target time today
            target_today = now.replace(hour=target_hour, minute=target_min, second=0, microsecond=0)
            if task.last_run < target_today <= now:
                return True

        elif len(parts) == 2:
            # Weekly: DOW HH:MM
            target_dow = int(parts[0])  # 0=Monday
            target_time = parts[1]
            target_hour, target_min = map(int, target_time.split(":"))

            if now.weekday() == target_dow:
                target_today = now.replace(hour=target_hour, minute=target_min, second=0, microsecond=0)
                if task.last_run < target_today <= now:
                    return True

        return False

    async def _run_task(self, task: ScheduledTask):
        """Run a scheduled task."""
        logger.info(f"Running scheduled task: {task.name}")

        try:
            if asyncio.iscoroutinefunction(task.callback):
                await asyncio.wait_for(task.callback(), timeout=task.timeout_sec)
            else:
                task.callback()

            task.last_run = datetime.now(timezone.utc)
            task.run_count += 1
            logger.info(f"Task completed: {task.name}")

        except asyncio.TimeoutError:
            logger.error(f"Task timeout: {task.name}")
        except Exception as e:
            logger.error(f"Task failed: {task.name} - {e}")

    def get_tasks(self) -> List[Dict]:
        """Get all tasks status."""
        return [task.to_dict() for task in self.tasks.values()]

    async def run_task_now(self, name: str) -> bool:
        """Manually trigger a task."""
        if name in self.tasks:
            await self._run_task(self.tasks[name])
            return True
        return False


class DeploymentManager:
    """
    Deployment and release management.
    """

    def __init__(self, config: Optional[Dict] = None):
        self.config = config or {}
        self.deploy_dir = Path(self.config.get("deploy_dir", "deploy"))
        self.deploy_dir.mkdir(parents=True, exist_ok=True)

        # Release info
        self.current_version = self.config.get("version", "1.0.0")
        self.release_history: List[Dict] = []

    def create_release_package(self, version: str, source_dir: Path) -> Path:
        """Create a release package."""
        import tarfile

        package_path = self.deploy_dir / f"release_{version}.tar.gz"

        with tarfile.open(package_path, "w:gz") as tar:
            tar.add(source_dir, arcname=f"algo-bot-{version}")

        # Record release
        release_info = {
            "version": version,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "package": str(package_path),
            "size_bytes": package_path.stat().st_size
        }
        self.release_history.append(release_info)

        logger.info(f"Created release package: {package_path}")
        return package_path

    def deploy_release(self, version: str, target_dir: Path) -> bool:
        """Deploy a release to target directory."""
        import tarfile

        package_path = self.deploy_dir / f"release_{version}.tar.gz"

        if not package_path.exists():
            logger.error(f"Release package not found: {package_path}")
            return False

        try:
            # Backup current deployment
            if target_dir.exists():
                backup_dir = target_dir.parent / f"{target_dir.name}_backup_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
                shutil.move(str(target_dir), str(backup_dir))
                logger.info(f"Backed up current deployment to {backup_dir}")

            # Extract new release
            target_dir.mkdir(parents=True, exist_ok=True)
            with tarfile.open(package_path, "r:gz") as tar:
                tar.extractall(target_dir)

            logger.info(f"Deployed release {version} to {target_dir}")
            return True

        except Exception as e:
            logger.error(f"Deployment failed: {e}")
            return False

    def rollback(self, target_dir: Path, backup_dir: Path) -> bool:
        """Rollback to a backup."""
        try:
            if target_dir.exists():
                shutil.rmtree(target_dir)

            shutil.move(str(backup_dir), str(target_dir))
            logger.info(f"Rolled back to {backup_dir}")
            return True
        except Exception as e:
            logger.error(f"Rollback failed: {e}")
            return False

    def list_releases(self) -> List[Dict]:
        """List available releases."""
        releases = []
        for pkg in self.deploy_dir.glob("release_*.tar.gz"):
            version = pkg.stem.replace("release_", "").replace(".tar", "")
            releases.append({
                "version": version,
                "file": str(pkg),
                "size": pkg.stat().st_size,
                "created": datetime.fromtimestamp(pkg.stat().st_mtime, tz=timezone.utc).isoformat()
            })
        return sorted(releases, key=lambda r: r["created"], reverse=True)


class ProcessManager:
    """
    Process management for the trading bot.
    Handles startup, shutdown, monitoring, and restart policies.
    """

    def __init__(self, config: Optional[Dict] = None):
        self.config = config or {}
        self.processes: Dict[str, Dict] = {}
        self.restart_policies: Dict[str, Dict] = {}
        self._monitor_task: Optional[asyncio.Task] = None
        self._running = False

    def register_process(
        self,
        name: str,
        command: List[str],
        cwd: Optional[str] = None,
        env: Optional[Dict] = None,
        restart_policy: str = "on_failure",  # never, on_failure, always
        max_restarts: int = 5,
        restart_delay: int = 10
    ):
        """Register a managed process."""
        self.processes[name] = {
            "command": command,
            "cwd": cwd,
            "env": env or os.environ.copy(),
            "process": None,
            "start_time": None,
            "restart_count": 0,
            "status": "stopped"
        }

        self.restart_policies[name] = {
            "policy": restart_policy,
            "max_restarts": max_restarts,
            "restart_delay": restart_delay
        }

        logger.info(f"Registered process: {name}")

    async def start_process(self, name: str) -> bool:
        """Start a managed process."""
        if name not in self.processes:
            return False

        proc_info = self.processes[name]

        if proc_info["process"] and proc_info["process"].poll() is None:
            logger.warning(f"Process {name} already running")
            return True

        try:
            proc = await asyncio.create_subprocess_exec(
                *proc_info["command"],
                cwd=proc_info["cwd"],
                env=proc_info["env"],
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE
            )

            proc_info["process"] = proc
            proc_info["start_time"] = datetime.now(timezone.utc)
            proc_info["status"] = "running"

            # Start output monitoring
            asyncio.create_task(self._monitor_output(name, proc))

            logger.info(f"Started process: {name} (PID: {proc.pid})")
            return True

        except Exception as e:
            logger.error(f"Failed to start process {name}: {e}")
            proc_info["status"] = "failed"
            return False

    async def stop_process(self, name: str, timeout: int = 30) -> bool:
        """Stop a managed process."""
        if name not in self.processes:
            return False

        proc_info = self.processes[name]
        proc = proc_info["process"]

        if not proc:
            return True

        try:
            proc.terminate()
            try:
                await asyncio.wait_for(proc.wait(), timeout=timeout)
            except asyncio.TimeoutError:
                proc.kill()
                await proc.wait()

            proc_info["process"] = None
            proc_info["status"] = "stopped"
            logger.info(f"Stopped process: {name}")
            return True

        except Exception as e:
            logger.error(f"Failed to stop process {name}: {e}")
            return False

    async def restart_process(self, name: str) -> bool:
        """Restart a managed process."""
        await self.stop_process(name)
        await asyncio.sleep(2)
        return await self.start_process(name)

    async def _monitor_output(self, name: str, proc):
        """Monitor process output."""
        async def read_stream(stream, prefix):
            while True:
                line = await stream.readline()
                if not line:
                    break
                logger.info(f"[{name}] {prefix}: {line.decode().rstrip()}")

        await asyncio.gather(
            read_stream(proc.stdout, "OUT"),
            read_stream(proc.stderr, "ERR")
        )

        # Process exited
        exit_code = await proc.wait()
        proc_info = self.processes[name]
        proc_info["status"] = "exited" if exit_code == 0 else "crashed"

        logger.info(f"Process {name} exited with code {exit_code}")

        # Handle restart policy
        policy = self.restart_policies[name]
        if policy["policy"] == "always" or \
           (policy["policy"] == "on_failure" and exit_code != 0):

            if proc_info["restart_count"] < policy["max_restarts"]:
                proc_info["restart_count"] += 1
                logger.info(f"Restarting {name} (attempt {proc_info['restart_count']})")
                await asyncio.sleep(policy["restart_delay"])
                await self.start_process(name)
            else:
                logger.error(f"Max restarts reached for {name}")

    def get_process_status(self, name: str) -> Optional[Dict]:
        """Get process status."""
        if name not in self.processes:
            return None

        proc_info = self.processes[name].copy()
        proc = proc_info["process"]

        if proc:
            proc_info["pid"] = proc.pid
            proc_info["running"] = proc.poll() is None

        proc_info.pop("process", None)
        return proc_info

    def get_all_status(self) -> Dict:
        """Get all process statuses."""
        return {name: self.get_process_status(name) for name in self.processes}


class MaintenanceManager:
    """
    Maintenance operations manager.
    """

    def __init__(self, engine, config: Optional[Dict] = None):
        self.engine = engine
        self.config = config or {}
        self.scheduler = TaskScheduler()
        self._setup_default_tasks()

    def _setup_default_tasks(self):
        """Setup default maintenance tasks."""
        # Daily reset at midnight UTC
        self.scheduler.add_task(ScheduledTask(
            name="daily_reset",
            task_type=MaintenanceTask.DAILY_RESET,
            cron_expression="00:00",
            callback=self._daily_reset
        ))

        # Weekly report on Monday 01:00 UTC
        self.scheduler.add_task(ScheduledTask(
            name="weekly_report",
            task_type=MaintenanceTask.WEEKLY_REPORT,
            cron_expression="0 01:00",
            callback=self._weekly_report
        ))

        # Daily log cleanup
        self.scheduler.add_task(ScheduledTask(
            name="cleanup_logs",
            task_type=MaintenanceTask.CLEANUP_LOGS,
            cron_expression="02:00",
            callback=self._cleanup_logs
        ))

        # Daily snapshot cleanup
        self.scheduler.add_task(ScheduledTask(
            name="cleanup_snapshots",
            task_type=MaintenanceTask.CLEANUP_SNAPSHOTS,
            cron_expression="03:00",
            callback=self._cleanup_snapshots
        ))

        # Hourly backup
        self.scheduler.add_task(ScheduledTask(
            name="backup_state",
            task_type=MaintenanceTask.BACKUP_STATE,
            cron_expression="*:00",  # Every hour (simplified)
            callback=self._backup_state
        ))

    async def start(self):
        """Start maintenance manager."""
        await self.scheduler.start()
        logger.info("Maintenance manager started")

    async def stop(self):
        """Stop maintenance manager."""
        await self.scheduler.stop()
        logger.info("Maintenance manager stopped")

    async def _daily_reset(self):
        """Perform daily reset operations."""
        logger.info("Running daily reset")

        # Reset daily metrics
        if hasattr(self.engine, 'portfolio_manager'):
            self.engine.portfolio_manager._update_daily_start()

        if hasattr(self.engine, 'risk_manager'):
            self.engine.risk_manager.reset_daily_counters()

        # Generate daily report
        if hasattr(self.engine, 'reporting_engine'):
            report = self.engine.reporting_engine.generate_report(period="daily")
            logger.info(f"Daily report: {report.get('summary', {})}")

    async def _weekly_report(self):
        """Generate weekly report."""
        logger.info("Running weekly report")

        if hasattr(self.engine, 'reporting_engine'):
            report = self.engine.reporting_engine.generate_report(period="weekly")
            # Could send via alerts
            logger.info(f"Weekly report generated: {report.get('summary', {})}")

    async def _cleanup_logs(self):
        """Cleanup old log files."""
        logger.info("Running log cleanup")

        log_dir = Path("logs")
        if log_dir.exists():
            # Keep last 30 days
            cutoff = datetime.now() - timedelta(days=30)
            for log_file in log_dir.glob("*.log.*"):
                try:
                    mtime = datetime.fromtimestamp(log_file.stat().st_mtime)
                    if mtime < cutoff:
                        log_file.unlink()
                        logger.info(f"Deleted old log: {log_file}")
                except Exception as e:
                    logger.error(f"Failed to delete log {log_file}: {e}")

    async def _cleanup_snapshots(self):
        """Cleanup old snapshots."""
        logger.info("Running snapshot cleanup")

        if hasattr(self.engine, 'persistence'):
            # Cleanup is automatic in persistence manager
            stats = self.engine.persistence.get_storage_stats()
            logger.info(f"Snapshot stats: {stats}")

    async def _backup_state(self):
        """Backup engine state."""
        logger.info("Running state backup")

        if hasattr(self.engine, 'persistence'):
            await self.engine.persistence.create_snapshot(
                tags={"backup": True, "auto": True}
            )


# Backward-compatibility alias
OperationsManager = MaintenanceManager


# System utilities

def get_system_info() -> Dict:
    """Get system information."""
    import platform

    return {
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "cpu_count": os.cpu_count(),
        "memory_total_gb": round(psutil.virtual_memory().total / 1024**3, 2),
        "disk_total_gb": round(psutil.disk_usage('/').total / 1024**3, 2),
        "hostname": platform.node(),
        "pid": os.getpid()
    }


def setup_signal_handlers(shutdown_callback: Callable):
    """Setup signal handlers for graceful shutdown."""
    def signal_handler(signum, frame):
        logger.info(f"Received signal {signum}")
        asyncio.create_task(shutdown_callback())

    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

    # Windows doesn't have SIGHUP
    if hasattr(signal, 'SIGHUP'):
        signal.signal(signal.SIGHUP, signal_handler)


async def run_with_graceful_shutdown(coro, shutdown_callback: Callable):
    """Run coroutine with graceful shutdown handling."""
    setup_signal_handlers(shutdown_callback)

    try:
        await coro
    except asyncio.CancelledError:
        logger.info("Shutdown requested")
    finally:
        await shutdown_callback()


# Environment validation

def validate_environment() -> Dict:
    """Validate runtime environment."""
    issues = []
    warnings = []

    # Check Python version
    if sys.version_info < (3, 10):
        issues.append("Python 3.10+ required")

    # Check required packages
    required_packages = [
        "pandas", "numpy", "aiohttp", "pyyaml", "click",
        "pydantic", "redis", "psutil"
    ]

    for pkg in required_packages:
        try:
            __import__(pkg)
        except ImportError:
            warnings.append(f"Optional package not installed: {pkg}")

    # Check disk space
    disk = psutil.disk_usage('/')
    if disk.free / disk.total < 0.1:
        warnings.append("Low disk space (< 10%)")

    # Check memory
    mem = psutil.virtual_memory()
    if mem.available < 1024**3:  # < 1GB
        warnings.append("Low available memory (< 1GB)")

    return {
        "valid": len(issues) == 0,
        "issues": issues,
        "warnings": warnings,
        "system": get_system_info()
    }


# Import psutil for system info
try:
    import psutil
except ImportError:
    psutil = None
    logger.warning("psutil not installed, system monitoring limited")