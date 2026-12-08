"""
Logging Configuration for Crypto Futures.
Centralized logging setup with structured output, rotation, and formatting.
"""
import logging
import logging.handlers
import sys
import json
import os
from datetime import datetime, timezone
from typing import Dict, Optional, Any
from pathlib import Path
import traceback


class JSONFormatter(logging.Formatter):
    """JSON log formatter for structured logging."""

    def __init__(self, include_extra: bool = True):
        super().__init__()
        self.include_extra = include_extra

    def format(self, record: logging.LogRecord) -> str:
        log_obj = {
            "timestamp": datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "module": record.module,
            "function": record.funcName,
            "line": record.lineno
        }

        # Add exception info
        if record.exc_info:
            log_obj["exception"] = {
                "type": record.exc_info[0].__name__,
                "message": str(record.exc_info[1]),
                "traceback": traceback.format_exception(*record.exc_info)
            }

        # Add extra fields
        if self.include_extra:
            for key, value in record.__dict__.items():
                if key not in {
                    "name", "msg", "args", "levelname", "levelno", "pathname",
                    "filename", "module", "lineno", "funcName", "created",
                    "msecs", "relativeCreated", "thread", "threadName",
                    "processName", "process", "exc_info", "exc_text", "stack_info",
                    "getMessage", "message"
                }:
                    try:
                        json.dumps(value)  # Test serializability
                        log_obj[key] = value
                    except (TypeError, ValueError):
                        log_obj[key] = str(value)

        return json.dumps(log_obj)


class ColoredFormatter(logging.Formatter):
    """Colored console formatter."""

    COLORS = {
        "DEBUG": "\033[36m",      # Cyan
        "INFO": "\033[32m",       # Green
        "WARNING": "\033[33m",    # Yellow
        "ERROR": "\033[31m",      # Red
        "CRITICAL": "\033[35m\033[1m",  # Magenta bold
        "RESET": "\033[0m"
    }

    def __init__(self, fmt: Optional[str] = None):
        super().__init__(fmt or "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s")

    def format(self, record: logging.LogRecord) -> str:
        color = self.COLORS.get(record.levelname, "")
        reset = self.COLORS["RESET"]

        # Color the level name
        record.levelname = f"{color}{record.levelname}{reset}"

        return super().format(record)


class TradingLogger:
    """
    Centralized logging manager for the trading bot.
    Handles multiple outputs, rotation, and structured logging.
    """

    def __init__(self, config: Optional[Dict] = None):
        self.config = config or {}
        self.loggers: Dict[str, logging.Logger] = {}
        self._initialized = False

    def setup(self):
        """Setup logging based on configuration."""
        if self._initialized:
            return

        # Root logger
        root_logger = logging.getLogger()
        root_logger.setLevel(self.config.get("level", "INFO"))

        # Clear existing handlers
        root_logger.handlers.clear()

        # Console handler
        if self.config.get("console", True):
            console_handler = logging.StreamHandler(sys.stdout)
            console_handler.setLevel(self.config.get("console_level", "INFO"))

            if self.config.get("json_console", False):
                console_handler.setFormatter(JSONFormatter())
            else:
                console_handler.setFormatter(ColoredFormatter(
                    self.config.get("console_format", "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s")
                ))

            root_logger.addHandler(console_handler)

        # File handler (general)
        log_dir = Path(self.config.get("log_dir", "logs"))
        log_dir.mkdir(parents=True, exist_ok=True)

        if self.config.get("file", True):
            file_handler = logging.handlers.RotatingFileHandler(
                log_dir / "trading.log",
                maxBytes=self.config.get("max_file_size_mb", 10) * 1024 * 1024,
                backupCount=self.config.get("backup_count", 10),
                encoding="utf-8"
            )
            file_handler.setLevel(self.config.get("file_level", "DEBUG"))
            file_handler.setFormatter(JSONFormatter())
            root_logger.addHandler(file_handler)

        # Error file handler (ERROR and above only)
        if self.config.get("error_file", True):
            error_handler = logging.handlers.RotatingFileHandler(
                log_dir / "errors.log",
                maxBytes=self.config.get("max_file_size_mb", 10) * 1024 * 1024,
                backupCount=self.config.get("backup_count", 10),
                encoding="utf-8"
            )
            error_handler.setLevel(logging.ERROR)
            error_handler.setFormatter(JSONFormatter())
            root_logger.addHandler(error_handler)

        # Trade log (separate file for trade events)
        if self.config.get("trade_log", True):
            trade_handler = logging.handlers.RotatingFileHandler(
                log_dir / "trades.log",
                maxBytes=self.config.get("max_file_size_mb", 10) * 1024 * 1024,
                backupCount=self.config.get("backup_count", 10),
                encoding="utf-8"
            )
            trade_handler.setLevel(logging.INFO)
            trade_handler.setFormatter(JSONFormatter())

            # Create trade logger
            trade_logger = logging.getLogger("trades")
            trade_logger.setLevel(logging.INFO)
            trade_logger.addHandler(trade_handler)
            trade_logger.propagate = False  # Don't send to root

        # Performance log
        if self.config.get("perf_log", True):
            perf_handler = logging.handlers.RotatingFileHandler(
                log_dir / "performance.log",
                maxBytes=self.config.get("max_file_size_mb", 10) * 1024 * 1024,
                backupCount=self.config.get("backup_count", 10),
                encoding="utf-8"
            )
            perf_handler.setLevel(logging.INFO)
            perf_handler.setFormatter(JSONFormatter())

            perf_logger = logging.getLogger("performance")
            perf_logger.setLevel(logging.INFO)
            perf_logger.addHandler(perf_handler)
            perf_logger.propagate = False

        # Audit log (for compliance)
        if self.config.get("audit_log", False):
            audit_handler = logging.handlers.RotatingFileHandler(
                log_dir / "audit.log",
                maxBytes=self.config.get("max_file_size_mb", 10) * 1024 * 1024,
                backupCount=self.config.get("backup_count", 50),
                encoding="utf-8"
            )
            audit_handler.setLevel(logging.INFO)
            audit_handler.setFormatter(JSONFormatter())

            audit_logger = logging.getLogger("audit")
            audit_logger.setLevel(logging.INFO)
            audit_logger.addHandler(audit_handler)
            audit_logger.propagate = False

        # Set specific logger levels
        for logger_name, level in self.config.get("loggers", {}).items():
            logging.getLogger(logger_name).setLevel(level)

        self._initialized = True

        # Log startup
        logger = logging.getLogger(__name__)
        logger.info("Logging system initialized", extra={
            "config": {k: v for k, v in self.config.items() if k != "loggers"}
        })

    def get_logger(self, name: str) -> logging.Logger:
        """Get or create a logger."""
        if name not in self.loggers:
            self.loggers[name] = logging.getLogger(name)
        return self.loggers[name]

    def get_trade_logger(self) -> logging.Logger:
        """Get trade-specific logger."""
        return logging.getLogger("trades")

    def get_perf_logger(self) -> logging.Logger:
        """Get performance logger."""
        return logging.getLogger("performance")

    def get_audit_logger(self) -> logging.Logger:
        """Get audit logger."""
        return logging.getLogger("audit")

    def set_level(self, level: str):
        """Change log level for all handlers."""
        root_logger = logging.getLogger()
        root_logger.setLevel(level)
        for handler in root_logger.handlers:
            handler.setLevel(level)


def setup_logging(config: Optional[Dict] = None) -> TradingLogger:
    """Convenience function to setup logging."""
    default_config = {
        "level": "INFO",
        "console": True,
        "console_level": "INFO",
        "json_console": False,
        "file": True,
        "file_level": "DEBUG",
        "error_file": True,
        "trade_log": True,
        "perf_log": True,
        "audit_log": False,
        "log_dir": "logs",
        "max_file_size_mb": 10,
        "backup_count": 10,
        "loggers": {
            "urllib3": "WARNING",
            "asyncio": "WARNING",
            "aiohttp": "WARNING"
        }
    }

    if config:
        default_config.update(config)

    trading_logger = TradingLogger(default_config)
    trading_logger.setup()
    return trading_logger


class StructuredLogger:
    """
    Wrapper for structured logging with context.
    Provides convenient methods for trading-specific logging.
    """

    def __init__(self, logger: logging.Logger, context: Dict = None):
        self.logger = logger
        self.context = context or {}

    def bind(self, **kwargs) -> "StructuredLogger":
        """Create new logger with additional context."""
        new_context = self.context.copy()
        new_context.update(kwargs)
        return StructuredLogger(self.logger, new_context)

    def _log(self, level: int, message: str, **kwargs):
        extra = self.context.copy()
        extra.update(kwargs)
        self.logger.log(level, message, extra=extra)

    def debug(self, message: str, **kwargs):
        self._log(logging.DEBUG, message, **kwargs)

    def info(self, message: str, **kwargs):
        self._log(logging.INFO, message, **kwargs)

    def warning(self, message: str, **kwargs):
        self._log(logging.WARNING, message, **kwargs)

    def error(self, message: str, **kwargs):
        self._log(logging.ERROR, message, **kwargs)

    def critical(self, message: str, **kwargs):
        self._log(logging.CRITICAL, message, **kwargs)

    def exception(self, message: str, **kwargs):
        self._log(logging.ERROR, message, **kwargs)

    # Trading-specific methods

    def trade(self, message: str, symbol: str = None, side: str = None,
              quantity: float = None, price: float = None, pnl: float = None,
              strategy: str = None, **kwargs):
        """Log a trade event."""
        extra = {
            "event_type": "trade",
            "symbol": symbol,
            "side": side,
            "quantity": quantity,
            "price": price,
            "pnl": pnl,
            "strategy": strategy
        }
        extra.update(kwargs)
        self._log(logging.INFO, message, **extra)

    def order(self, message: str, symbol: str = None, order_id: str = None,
              side: str = None, order_type: str = None, quantity: float = None,
              price: float = None, status: str = None, **kwargs):
        """Log an order event."""
        extra = {
            "event_type": "order",
            "symbol": symbol,
            "order_id": order_id,
            "side": side,
            "order_type": order_type,
            "quantity": quantity,
            "price": price,
            "status": status
        }
        extra.update(kwargs)
        self._log(logging.INFO, message, **extra)

    def position(self, message: str, symbol: str = None, side: str = None,
                 size: float = None, entry_price: float = None,
                 unrealized_pnl: float = None, action: str = None, **kwargs):
        """Log a position event."""
        extra = {
            "event_type": "position",
            "symbol": symbol,
            "side": side,
            "size": size,
            "entry_price": entry_price,
            "unrealized_pnl": unrealized_pnl,
            "action": action
        }
        extra.update(kwargs)
        self._log(logging.INFO, message, **extra)

    def risk(self, message: str, check_type: str = None, symbol: str = None,
             value: float = None, limit: float = None, action: str = None, **kwargs):
        """Log a risk event."""
        extra = {
            "event_type": "risk",
            "check_type": check_type,
            "symbol": symbol,
            "value": value,
            "limit": limit,
            "action": action
        }
        extra.update(kwargs)
        self._log(logging.WARNING, message, **extra)

    def performance(self, message: str, metric: str = None, value: float = None,
                    period: str = None, **kwargs):
        """Log a performance metric."""
        extra = {
            "event_type": "performance",
            "metric": metric,
            "value": value,
            "period": period
        }
        extra.update(kwargs)
        perf_logger = logging.getLogger("performance")
        perf_logger.log(logging.INFO, message, extra=extra)

    def audit(self, message: str, action: str = None, user: str = None,
              resource: str = None, result: str = None, **kwargs):
        """Log an audit event."""
        extra = {
            "event_type": "audit",
            "action": action,
            "user": user,
            "resource": resource,
            "result": result
        }
        extra.update(kwargs)
        audit_logger = logging.getLogger("audit")
        audit_logger.log(logging.INFO, message, extra=extra)

    def signal(self, message: str, symbol: str = None, strategy: str = None,
               action: str = None, strength: str = None, **kwargs):
        """Log a trading signal."""
        extra = {
            "event_type": "signal",
            "symbol": symbol,
            "strategy": strategy,
            "action": action,
            "strength": strength
        }
        extra.update(kwargs)
        self._log(logging.INFO, message, **extra)


def get_structured_logger(name: str, context: Dict = None) -> StructuredLogger:
    """Get a structured logger for a module."""
    logger = logging.getLogger(name)
    return StructuredLogger(logger, context)


# Context manager for temporary log level changes
class temporary_log_level:
    """Temporarily change log level."""

    def __init__(self, logger: logging.Logger, level: int):
        self.logger = logger
        self.new_level = level
        self.old_level = logger.level

    def __enter__(self):
        self.logger.setLevel(self.new_level)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.logger.setLevel(self.old_level)