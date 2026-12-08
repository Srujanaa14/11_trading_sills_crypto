"""
Alert Manager for Crypto Futures.
Adapted from day-trader-skill's trader-alerts.
Handles multi-channel notifications (Telegram, Discord, Email, Webhook).
"""
import logging
import asyncio
import json
import smtplib
from typing import Dict, List, Optional, Any, Callable, Tuple
from dataclasses import dataclass, field
from enum import Enum
from datetime import datetime, timezone, timedelta
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
import aiohttp

logger = logging.getLogger(__name__)


class AlertLevel(Enum):
    """Alert severity levels."""
    DEBUG = "debug"
    INFO = "info"
    WARNING = "warning"
    ERROR = "error"
    CRITICAL = "critical"


class AlertChannel(Enum):
    """Notification channels."""
    TELEGRAM = "telegram"
    DISCORD = "discord"
    EMAIL = "email"
    WEBHOOK = "webhook"
    CONSOLE = "console"
    FILE = "file"


@dataclass
class AlertConfig:
    """Alert manager configuration."""
    # Channels enabled
    channels: List[AlertChannel] = field(default_factory=lambda: [AlertChannel.CONSOLE, AlertChannel.FILE])

    # Telegram
    telegram_bot_token: str = ""
    telegram_chat_ids: List[str] = field(default_factory=list)
    telegram_parse_mode: str = "HTML"

    # Discord
    discord_webhook_urls: List[str] = field(default_factory=list)

    # Email
    email_smtp_host: str = "smtp.gmail.com"
    email_smtp_port: int = 587
    email_username: str = ""
    email_password: str = ""
    email_from: str = ""
    email_to: List[str] = field(default_factory=list)
    email_use_tls: bool = True

    # Webhook
    webhook_urls: List[str] = field(default_factory=list)
    webhook_secret: str = ""
    webhook_timeout_sec: int = 10

    # File
    log_file: str = "trader_alerts.log"
    log_level: str = "INFO"
    log_max_size_mb: int = 10
    log_backup_count: int = 5

    # Filtering
    min_level: AlertLevel = AlertLevel.INFO
    symbol_filters: List[str] = field(default_factory=list)  # Empty = all
    strategy_filters: List[str] = field(default_factory=list)
    regime_filters: List[str] = field(default_factory=list)

    # Rate limiting
    max_alerts_per_minute: int = 30
    cooldown_same_alert_sec: int = 60
    batch_interval_sec: int = 60  # Batch alerts

    # Templates
    use_templates: bool = True
    template_dir: str = "templates"


@dataclass
class Alert:
    """Alert message."""
    id: str
    level: AlertLevel
    title: str
    message: str
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    symbol: Optional[str] = None
    strategy: Optional[str] = None
    regime: Optional[str] = None
    metadata: Dict = field(default_factory=dict)
    channels: List[AlertChannel] = field(default_factory=list)
    sent: Dict[AlertChannel, bool] = field(default_factory=dict)
    retries: Dict[AlertChannel, int] = field(default_factory=dict)

    def to_dict(self) -> Dict:
        return {
            "id": self.id,
            "level": self.level.value,
            "title": self.title,
            "message": self.message,
            "timestamp": self.timestamp.isoformat(),
            "symbol": self.symbol,
            "strategy": self.strategy,
            "regime": self.regime,
            "metadata": self.metadata,
            "channels": [c.value for c in self.channels],
            "sent": {c.value: v for c, v in self.sent.items()}
        }


class AlertManager:
    """
    Multi-channel alert manager for trading notifications.
    Features:
    - Multiple channels (Telegram, Discord, Email, Webhook, Console, File)
    - Rate limiting and deduplication
    - Alert batching
    - Template support
    - Symbol/strategy/regime filtering
    - Async delivery with retries
    """

    def __init__(self, config: Optional[AlertConfig] = None):
        self.config = config or AlertConfig()

        # State
        self._alert_queue: asyncio.Queue = asyncio.Queue()
        self._sent_alerts: Dict[str, datetime] = {}  # For deduplication
        self._alert_counts: Dict[str, int] = {}  # For rate limiting
        self._batch_buffer: List[Alert] = []
        self._last_batch_send: datetime = datetime.now(timezone.utc)

        # Handlers
        self._channel_handlers: Dict[AlertChannel, Callable] = {
            AlertChannel.TELEGRAM: self._send_telegram,
            AlertChannel.DISCORD: self._send_discord,
            AlertChannel.EMAIL: self._send_email,
            AlertChannel.WEBHOOK: self._send_webhook,
            AlertChannel.CONSOLE: self._send_console,
            AlertChannel.FILE: self._send_file
        }

        # Template cache
        self._templates: Dict[str, str] = {}

        # Background tasks
        self._processor_task: Optional[asyncio.Task] = None
        self._batch_task: Optional[asyncio.Task] = None
        self._running = False

        # Session for HTTP requests
        self._session: Optional[aiohttp.ClientSession] = None

    async def start(self):
        """Start alert manager background tasks."""
        if self._running:
            return

        self._running = True
        self._session = aiohttp.ClientSession()

        self._processor_task = asyncio.create_task(self._process_queue())
        self._batch_task = asyncio.create_task(self._batch_sender())

        logger.info("Alert manager started")

    async def stop(self):
        """Stop alert manager."""
        self._running = False

        if self._processor_task:
            self._processor_task.cancel()
            try:
                await self._processor_task
            except asyncio.CancelledError:
                pass

        if self._batch_task:
            self._batch_task.cancel()
            try:
                await self._batch_task
            except asyncio.CancelledError:
                pass

        # Flush remaining alerts
        await self._flush_batch()

        if self._session:
            await self._session.close()

        logger.info("Alert manager stopped")

    def send_alert(
        self,
        level: AlertLevel,
        title: str,
        message: str,
        symbol: Optional[str] = None,
        strategy: Optional[str] = None,
        regime: Optional[str] = None,
        metadata: Dict = None,
        channels: Optional[List[AlertChannel]] = None
    ) -> str:
        """Queue an alert for delivery."""
        # Check level filter
        if level.value < self.config.min_level.value:
            return ""

        # Check filters
        if not self._passes_filters(symbol, strategy, regime):
            return ""

        # Check deduplication
        dedup_key = f"{title}:{symbol}:{strategy}"
        if dedup_key in self._sent_alerts:
            if (datetime.now(timezone.utc) - self._sent_alerts[dedup_key]).total_seconds() < self.config.cooldown_same_alert_sec:
                return ""

        # Check rate limit
        minute_key = datetime.now(timezone.utc).strftime("%Y%m%d%H%M")
        if self._alert_counts.get(minute_key, 0) >= self.config.max_alerts_per_minute:
            logger.warning("Alert rate limit exceeded")
            return ""

        # Create alert
        alert = Alert(
            id=f"alert_{datetime.now(timezone.utc).timestamp()}",
            level=level,
            title=title,
            message=message,
            symbol=symbol,
            strategy=strategy,
            regime=regime,
            metadata=metadata or {},
            channels=channels or self.config.channels
        )

        # Queue for async processing
        try:
            self._alert_queue.put_nowait(alert)
        except asyncio.QueueFull:
            logger.error("Alert queue full, dropping alert")

        return alert.id

    def _passes_filters(self, symbol: Optional[str], strategy: Optional[str], regime: Optional[str]) -> bool:
        """Check if alert passes filters."""
        if self.config.symbol_filters and symbol and symbol not in self.config.symbol_filters:
            return False
        if self.config.strategy_filters and strategy and strategy not in self.config.strategy_filters:
            return False
        if self.config.regime_filters and regime and regime not in self.config.regime_filters:
            return False
        return True

    async def _process_queue(self):
        """Process alert queue."""
        while self._running:
            try:
                alert = await asyncio.wait_for(self._alert_queue.get(), timeout=1.0)
                await self._deliver_alert(alert)
            except asyncio.TimeoutError:
                continue
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Error processing alert: {e}")

    async def _deliver_alert(self, alert: Alert):
        """Deliver alert to all configured channels."""
        # Update rate limit
        minute_key = alert.timestamp.strftime("%Y%m%d%H%M")
        self._alert_counts[minute_key] = self._alert_counts.get(minute_key, 0) + 1

        # Update dedup
        dedup_key = f"{alert.title}:{alert.symbol}:{alert.strategy}"
        self._sent_alerts[dedup_key] = alert.timestamp

        # Clean old dedup entries
        cutoff = datetime.now(timezone.utc) - timedelta(seconds=self.config.cooldown_same_alert_sec * 2)
        self._sent_alerts = {k: v for k, v in self._sent_alerts.items() if v > cutoff}

        # Deliver to each channel
        for channel in alert.channels:
            handler = self._channel_handlers.get(channel)
            if handler:
                success = await self._send_with_retry(alert, channel, handler)
                alert.sent[channel] = success

                if not success:
                    alert.retries[channel] = alert.retries.get(channel, 0) + 1

        # Log
        logger.log(
            getattr(logging, alert.level.value.upper(), logging.INFO),
            f"Alert: {alert.title} - {alert.message}"
        )

    async def _send_with_retry(self, alert: Alert, channel: AlertChannel, handler: Callable, max_retries: int = 3) -> bool:
        """Send alert with retry logic."""
        for attempt in range(max_retries):
            try:
                await handler(alert)
                return True
            except Exception as e:
                logger.warning(f"Alert send failed ({channel.value}, attempt {attempt+1}): {e}")
                if attempt < max_retries - 1:
                    await asyncio.sleep(2 ** attempt)  # Exponential backoff
        return False

    # === Channel Handlers ===

    async def _send_telegram(self, alert: Alert):
        """Send alert via Telegram."""
        if not self.config.telegram_bot_token or not self.config.telegram_chat_ids:
            raise ValueError("Telegram not configured")

        message = self._format_telegram(alert)

        url = f"https://api.telegram.org/bot{self.config.telegram_bot_token}/sendMessage"

        for chat_id in self.config.telegram_chat_ids:
            payload = {
                "chat_id": chat_id,
                "text": message,
                "parse_mode": self.config.telegram_parse_mode,
                "disable_web_page_preview": True
            }

            async with self._session.post(url, json=payload) as resp:
                if resp.status != 200:
                    text = await resp.text()
                    raise Exception(f"Telegram API error: {resp.status} - {text}")

    async def _send_discord(self, alert: Alert):
        """Send alert via Discord webhook."""
        if not self.config.discord_webhook_urls:
            raise ValueError("Discord not configured")

        embed = self._format_discord(alert)

        for webhook_url in self.config.discord_webhook_urls:
            payload = {"embeds": [embed]}

            async with self._session.post(webhook_url, json=payload) as resp:
                if resp.status not in (200, 204):
                    text = await resp.text()
                    raise Exception(f"Discord webhook error: {resp.status} - {text}")

    async def _send_email(self, alert: Alert):
        """Send alert via email."""
        if not self.config.email_username or not self.config.email_to:
            raise ValueError("Email not configured")

        subject, body = self._format_email(alert)

        msg = MIMEMultipart()
        msg["From"] = self.config.email_from or self.config.email_username
        msg["To"] = ", ".join(self.config.email_to)
        msg["Subject"] = subject
        msg.attach(MIMEText(body, "html"))

        # Use thread pool for SMTP (blocking)
        loop = asyncio.get_event_loop()
        await loop.run_in_executor(None, self._send_smtp, msg)

    def _send_smtp(self, msg: MIMEMultipart):
        """Send email via SMTP (blocking)."""
        with smtplib.SMTP(self.config.email_smtp_host, self.config.email_smtp_port) as server:
            if self.config.email_use_tls:
                server.starttls()
            server.login(self.config.email_username, self.config.email_password)
            server.send_message(msg)

    async def _send_webhook(self, alert: Alert):
        """Send alert via webhook."""
        if not self.config.webhook_urls:
            raise ValueError("Webhook not configured")

        payload = alert.to_dict()

        headers = {"Content-Type": "application/json"}
        if self.config.webhook_secret:
            headers["X-Webhook-Secret"] = self.config.webhook_secret

        for url in self.config.webhook_urls:
            async with self._session.post(
                url,
                json=payload,
                headers=headers,
                timeout=aiohttp.ClientTimeout(total=self.config.webhook_timeout_sec)
            ) as resp:
                if resp.status >= 400:
                    text = await resp.text()
                    raise Exception(f"Webhook error: {resp.status} - {text}")

    async def _send_console(self, alert: Alert):
        """Send alert to console."""
        color_map = {
            AlertLevel.DEBUG: "\033[90m",
            AlertLevel.INFO: "\033[92m",
            AlertLevel.WARNING: "\033[93m",
            AlertLevel.ERROR: "\033[91m",
            AlertLevel.CRITICAL: "\033[95m\033[1m"
        }
        reset = "\033[0m"
        color = color_map.get(alert.level, "")

        timestamp = alert.timestamp.strftime("%H:%M:%S")
        symbol = f" [{alert.symbol}]" if alert.symbol else ""
        strategy = f" ({alert.strategy})" if alert.strategy else ""

        print(f"{color}[{timestamp}]{reset} {alert.level.value.upper()}{symbol}{strategy}: {alert.title}")
        if alert.message:
            print(f"  {alert.message}")

    async def _send_file(self, alert: Alert):
        """Write alert to log file."""
        import os
        from logging.handlers import RotatingFileHandler

        # Ensure directory exists
        os.makedirs(os.path.dirname(self.config.log_file) or ".", exist_ok=True)

        # Use rotating file handler
        handler = RotatingFileHandler(
            self.config.log_file,
            maxBytes=self.config.log_max_size_mb * 1024 * 1024,
            backupCount=self.config.log_backup_count
        )

        log_entry = json.dumps(alert.to_dict()) + "\n"
        handler.stream.write(log_entry)
        handler.stream.flush()
        handler.close()

    # === Formatters ===

    def _format_telegram(self, alert: Alert) -> str:
        """Format alert for Telegram."""
        level_emoji = {
            AlertLevel.DEBUG: "🔍",
            AlertLevel.INFO: "ℹ️",
            AlertLevel.WARNING: "⚠️",
            AlertLevel.ERROR: "❌",
            AlertLevel.CRITICAL: "🚨"
        }
        emoji = level_emoji.get(alert.level, "📢")

        lines = [f"{emoji} <b>{alert.title}</b>"]

        if alert.symbol:
            lines.append(f"📊 <b>Symbol:</b> {alert.symbol}")
        if alert.strategy:
            lines.append(f"🎯 <b>Strategy:</b> {alert.strategy}")
        if alert.regime:
            lines.append(f"📈 <b>Regime:</b> {alert.regime}")

        lines.append(f"💬 {alert.message}")

        if alert.metadata:
            lines.append("<b>Details:</b>")
            for k, v in alert.metadata.items():
                lines.append(f"  • {k}: {v}")

        lines.append(f"⏰ {alert.timestamp.strftime('%Y-%m-%d %H:%M:%S UTC')}")

        return "\n".join(lines)

    def _format_discord(self, alert: Alert) -> Dict:
        """Format alert for Discord embed."""
        color_map = {
            AlertLevel.DEBUG: 0x808080,
            AlertLevel.INFO: 0x00FF00,
            AlertLevel.WARNING: 0xFFFF00,
            AlertLevel.ERROR: 0xFF0000,
            AlertLevel.CRITICAL: 0xFF00FF
        }

        fields = []
        if alert.symbol:
            fields.append({"name": "Symbol", "value": alert.symbol, "inline": True})
        if alert.strategy:
            fields.append({"name": "Strategy", "value": alert.strategy, "inline": True})
        if alert.regime:
            fields.append({"name": "Regime", "value": alert.regime, "inline": True})

        for k, v in alert.metadata.items():
            fields.append({"name": k, "value": str(v), "inline": True})

        return {
            "title": alert.title,
            "description": alert.message,
            "color": color_map.get(alert.level, 0x0099FF),
            "fields": fields,
            "timestamp": alert.timestamp.isoformat(),
            "footer": {"text": "Crypto Futures Bot"}
        }

    def _format_email(self, alert: Alert) -> Tuple[str, str]:
        """Format alert for email."""
        subject = f"[{alert.level.value.upper()}] {alert.title}"

        html = f"""
        <html>
        <body>
            <h2>{alert.title}</h2>
            <p><strong>Level:</strong> {alert.level.value.upper()}</p>
            <p><strong>Time:</strong> {alert.timestamp.strftime('%Y-%m-%d %H:%M:%S UTC')}</p>
        """

        if alert.symbol:
            html += f"<p><strong>Symbol:</strong> {alert.symbol}</p>"
        if alert.strategy:
            html += f"<p><strong>Strategy:</strong> {alert.strategy}</p>"
        if alert.regime:
            html += f"<p><strong>Regime:</strong> {alert.regime}</p>"

        html += f"<p><strong>Message:</strong> {alert.message}</p>"

        if alert.metadata:
            html += "<h3>Details</h3><ul>"
            for k, v in alert.metadata.items():
                html += f"<li><strong>{k}:</strong> {v}</li>"
            html += "</ul>"

        html += "</body></html>"

        return subject, html

    # === Batching ===

    async def _batch_sender(self):
        """Send batched alerts periodically."""
        while self._running:
            try:
                await asyncio.sleep(self.config.batch_interval_sec)
                await self._flush_batch()
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Batch sender error: {e}")

    async def _flush_batch(self):
        """Flush batched alerts."""
        if not self._batch_buffer:
            return

        # Create summary alert
        batch_alert = Alert(
            id=f"batch_{datetime.now(timezone.utc).timestamp()}",
            level=AlertLevel.INFO,
            title=f"Alert Batch Summary ({len(self._batch_buffer)} alerts)",
            message=self._format_batch_summary(),
            metadata={"count": len(self._batch_buffer), "alerts": [a.to_dict() for a in self._batch_buffer]}
        )

        # Send via console and file
        await self._send_console(batch_alert)
        await self._send_file(batch_alert)

        self._batch_buffer.clear()
        self._last_batch_send = datetime.now(timezone.utc)

    def _format_batch_summary(self) -> str:
        """Format batch summary."""
        if not self._batch_buffer:
            return "No alerts in batch"

        by_level = {}
        by_symbol = {}

        for alert in self._batch_buffer:
            by_level[alert.level.value] = by_level.get(alert.level.value, 0) + 1
            if alert.symbol:
                by_symbol[alert.symbol] = by_symbol.get(alert.symbol, 0) + 1

        lines = ["Alert Batch Summary:"]
        lines.append("By Level: " + ", ".join(f"{k}={v}" for k, v in by_level.items()))
        if by_symbol:
            lines.append("By Symbol: " + ", ".join(f"{k}={v}" for k, v in by_symbol.items()))

        return "\n".join(lines)

    # === Convenience Methods ===

    def info(self, title: str, message: str, **kwargs):
        """Send info alert."""
        self.send_alert(AlertLevel.INFO, title, message, **kwargs)

    def warning(self, title: str, message: str, **kwargs):
        """Send warning alert."""
        self.send_alert(AlertLevel.WARNING, title, message, **kwargs)

    def error(self, title: str, message: str, **kwargs):
        """Send error alert."""
        self.send_alert(AlertLevel.ERROR, title, message, **kwargs)

    def critical(self, title: str, message: str, **kwargs):
        """Send critical alert."""
        self.send_alert(AlertLevel.CRITICAL, title, message, **kwargs)

    # Trading-specific alerts
    def entry_signal(self, symbol: str, strategy: str, direction: str, price: float, **kwargs):
        """Send entry signal alert."""
        self.info(
            title=f"Entry Signal: {symbol}",
            message=f"{direction} signal at {price}",
            symbol=symbol,
            strategy=strategy,
            metadata={"price": price, "direction": direction, **kwargs}
        )

    def exit_signal(self, symbol: str, strategy: str, signal: str, price: float, pnl: float, **kwargs):
        """Send exit signal alert."""
        level = AlertLevel.INFO if pnl >= 0 else AlertLevel.WARNING
        self.send_alert(
            level=level,
            title=f"Exit Signal: {symbol}",
            message=f"{signal} at {price} | PnL: {pnl:.2f}",
            symbol=symbol,
            strategy=strategy,
            metadata={"price": price, "signal": signal, "pnl": pnl, **kwargs}
        )

    def position_update(self, symbol: str, action: str, **kwargs):
        """Send position update alert."""
        self.info(
            title=f"Position {action}: {symbol}",
            message=f"Position {action} for {symbol}",
            symbol=symbol,
            metadata={"action": action, **kwargs}
        )

    def risk_alert(self, title: str, message: str, **kwargs):
        """Send risk alert."""
        self.warning(title, message, **kwargs)

    def system_alert(self, title: str, message: str, level: AlertLevel = AlertLevel.INFO, **kwargs):
        """Send system alert."""
        self.send_alert(level, title, message, **kwargs)

    def get_stats(self) -> Dict:
        """Get alert manager statistics."""
        return {
            "queue_size": self._alert_queue.qsize(),
            "batch_buffer_size": len(self._batch_buffer),
            "sent_alerts_count": len(self._sent_alerts),
            "rate_limit_counts": self._alert_counts,
            "channels_enabled": [c.value for c in self.config.channels],
            "running": self._running
        }


def create_alert_manager_from_config(config: Dict) -> AlertManager:
    """Factory function to create alert manager from config."""
    alerts_cfg = config.get("alerts", {})
    cfg = AlertConfig(
        channels=[AlertChannel(c) for c in alerts_cfg.get("channels", ["console", "file"])],
        telegram_bot_token=alerts_cfg.get("telegram_bot_token", ""),
        telegram_chat_ids=alerts_cfg.get("telegram_chat_ids", []),
        discord_webhook_urls=alerts_cfg.get("discord_webhook_urls", []),
        email_smtp_host=alerts_cfg.get("email_smtp_host", "smtp.gmail.com"),
        email_smtp_port=alerts_cfg.get("email_smtp_port", 587),
        email_username=alerts_cfg.get("email_username", ""),
        email_password=alerts_cfg.get("email_password", ""),
        email_from=alerts_cfg.get("email_from", ""),
        email_to=alerts_cfg.get("email_to", []),
        webhook_urls=alerts_cfg.get("webhook_urls", []),
        webhook_secret=alerts_cfg.get("webhook_secret", ""),
        log_file=alerts_cfg.get("log_file", "trader_alerts.log"),
        min_level=AlertLevel(alerts_cfg.get("min_level", "info")),
        symbol_filters=alerts_cfg.get("symbol_filters", []),
        strategy_filters=alerts_cfg.get("strategy_filters", []),
        regime_filters=alerts_cfg.get("regime_filters", []),
        max_alerts_per_minute=alerts_cfg.get("max_alerts_per_minute", 30),
        cooldown_same_alert_sec=alerts_cfg.get("cooldown_same_alert_sec", 60),
        batch_interval_sec=alerts_cfg.get("batch_interval_sec", 60)
    )
    return AlertManager(cfg)


def init_alerts(config: Dict = None) -> AlertManager:
    """Initialize an alert manager from config (backward-compatible factory)."""
    return create_alert_manager_from_config({"alerts": config or {}})