"""
Main Trading Engine for Crypto Futures.
Orchestrates all components: strategies, risk, execution, portfolio, data.
"""
import logging
import asyncio
from typing import Dict, List, Optional, Any, Callable
from dataclasses import dataclass, field
from enum import Enum
from datetime import datetime, timezone, timedelta
from decimal import Decimal
import signal
import hashlib
import uuid

from .strategy_base import Signal, SignalAction, SignalStrength
from .scanner import RegimeGatedScanner, ScannerConfig, TradeSetup, SetupType, SetupQuality
from .entry import RegimeAwareEntryTimer, EntryConfig, EntryOrder, EntrySignal, EntryStatus
from .risk import RiskAction  # For centralized risk gate
from .events import (
    EventType, SetupDetectedEvent, EntryOrderCreatedEvent, EntryFilledEvent,
    EntryTerminatedEvent, SignalGeneratedEvent, RiskDecisionEvent,
    OrderEvent, PositionEvent, RegimeChangedEvent
)
from .event_bus import EventBus
from .trade_state import TradeStateMachine
from data.binance import BinanceClient
from data.symbols import SymbolUniverse
from .broker import create_broker

logger = logging.getLogger(__name__)


class EngineState(Enum):
    """Engine state."""
    STOPPED = "stopped"
    STARTING = "starting"
    RUNNING = "running"
    PAUSED = "paused"
    STOPPING = "stopping"
    ERROR = "error"


class EngineMode(Enum):
    """Engine operating mode."""
    LIVE = "live"
    PAPER = "paper"
    BACKTEST = "backtest"


@dataclass
class EngineConfig:
    """Engine configuration."""
    mode: EngineMode = EngineMode.PAPER
    name: str = "crypto-futures-bot"

    # Trading
    symbols: List[str] = field(default_factory=list)
    timeframe: str = "1h"

    # Capital
    initial_capital: Decimal = Decimal("100000")
    base_currency: str = "USDT"

    # Risk
    max_total_exposure_pct: Decimal = Decimal("1.0")
    max_position_size_pct: Decimal = Decimal("0.1")
    max_leverage: Decimal = Decimal("10")
    daily_loss_limit_pct: Decimal = Decimal("0.05")
    max_drawdown_pct: Decimal = Decimal("0.20")

    # Execution
    default_execution_algo: str = "adaptive"
    max_slippage_bps: Decimal = Decimal("50")

    # Data
    data_provider: str = "binance"  # Paper mode uses real Binance market data
    lookback_bars: int = 500

    # Scanner
    scan_interval_sec: int = 900  # 15 minutes default

    # Reporting
    report_interval_sec: int = 300  # 5 minutes
    snapshot_interval_sec: int = 60

    # Persistence
    state_file: str = "engine_state.json"
    save_state_interval_sec: int = 300

    # Broker
    broker_type: str = "mock"  # "mock" | "binance"
    broker_config: Dict = field(default_factory=dict)  # env-var credentials, testnet default, leverage lock
    broker_instance: Optional[Any] = None  # shared broker instance from Bot2 (single broker across app)
    # LIVE stop behavior: False (default) = cancel orders, leave positions open on the
    # exchange, and warn loudly. True = place reduce-only market orders to close everything.
    close_all_on_stop: bool = False


class TradingEngine:
    """
    Main trading engine orchestrating all components.
    """

    def __init__(self, config: EngineConfig):
        self.config = config
        self.state = EngineState.STOPPED
        self.mode = config.mode

        # Core components (initialized in start)
        self.data_manager = None
        self.broker = None
        self.risk_manager = None
        self.position_manager = None
        self.order_manager = None
        self.portfolio_manager = None
        self.execution_engine = None
        self.alert_manager = None
        self.reporting_engine = None

        # Scanner and Entry components
        self.scanner: Optional[RegimeGatedScanner] = None
        self.entry_timer: Optional[RegimeAwareEntryTimer] = None
        self.symbol_universe: Optional[SymbolUniverse] = None
        self.binance_client: Optional[BinanceClient] = None
        self._scanner_config: Optional[ScannerConfig] = None
        self._entry_config: Optional[EntryConfig] = None

        # Strategies
        self.strategies: Dict[str, Any] = {}
        self.strategy_configs: Dict[str, Any] = {}

        # State
        self.start_time: Optional[datetime] = None
        self.last_report_time: Optional[datetime] = None
        self.last_snapshot_time: Optional[datetime] = None
        self.last_state_save: Optional[datetime] = None
        self.last_scan_time: Optional[datetime] = None

        # Tasks
        self._main_task: Optional[asyncio.Task] = None
        self._report_task: Optional[asyncio.Task] = None
        self._snapshot_task: Optional[asyncio.Task] = None
        self._state_save_task: Optional[asyncio.Task] = None
        self._scan_task: Optional[asyncio.Task] = None

        # Callbacks
        self.on_state_change: Optional[Callable] = None
        self.on_error: Optional[Callable] = None
        self.on_trade: Optional[Callable] = None
        self.on_position_change: Optional[Callable] = None

        # R02: double-init guard
        self._initialized = False

        # Phase 2: Event Bus and Trade State Machine
        self.event_bus: Optional[EventBus] = None
        self.trade_state_machine: Optional[TradeStateMachine] = None

        # Metrics
        self.metrics = {
            "trades": 0,
            "errors": 0,
            "uptime_sec": 0,
            "last_bar_time": None
        }

    async def initialize(self):
        """Initialize all components.
        R02: exactly once — returns early if already initialized.
        """
        if self._initialized:
            logger.warning(f"Engine '{self.config.name}' already initialized; skipping duplicate initialize()")
            return

        logger.info(f"Initializing engine: {self.config.name}")

        # Import components locally to avoid circular imports
        from .data_manager import DataManager, MockDataProvider, DataFrequency, BinanceRestProvider, BinanceWebSocketProvider
        from .position_manager import PositionManager
        from .order_manager import OrderManager
        from .portfolio import PortfolioManager
        from .execution import ExecutionEngine, ExecutionParams
        from .alerts import AlertManager, AlertConfig, AlertChannel
        from .reporting import ReportingEngine
        from .risk import FuturesRiskManager, RiskLimits
        from data.binance import BinanceClient
        from data.symbols import SymbolUniverse

        # ── Step 1: Create BinanceClient (production, unauthenticated for market data) ──
        self.binance_client = BinanceClient(api_key="", api_secret="", testnet=False)
        logger.info("BinanceClient created (production, unauthenticated)")

        # ── Step 2: Create SymbolUniverse (shared across all components) ──
        # Read universe config from engine config (set via main.py / config.yaml)
        u_cfg = getattr(self.config, "universe", {}) or {}
        universe_config = {
            "universe": {
                "quote": u_cfg.get("quote", "USDT"),
                "min_24h_volume_usd": u_cfg.get("min_24h_volume_usd", 0),  # 0 = no filter
                "max_pairs": u_cfg.get("max_pairs", 0),  # 0 = no limit (all pairs)
                "include_settling": u_cfg.get("include_settling", False),
            }
        }
        self.symbol_universe = SymbolUniverse(self.binance_client, universe_config)
        # Auto-discover symbols if ["*"] specified
        if self.config.symbols == ["*"]:
            discovered = await asyncio.to_thread(self.symbol_universe.refresh, force=True)
            self.config.symbols = discovered
            logger.info(f"Auto-discovered {len(discovered)} symbols: {discovered[:5]}...")
        else:
            # Still refresh to load cache
            await asyncio.to_thread(self.symbol_universe.refresh, force=False)

        # ── Step 3: Data Manager with BinanceRestProvider registered ──
        self.data_manager = DataManager(self.config.__dict__)

        if self.config.data_provider == "mock":
            provider = MockDataProvider()
            self.data_manager.register_rest_provider("mock", provider)
            self.data_manager.register_ws_provider("mock", provider)
        elif self.config.data_provider == "binance":
            # Use Binance REST provider for historical data + WS provider for live candles (R01)
            rest_provider = BinanceRestProvider(self.binance_client)
            self.data_manager.register_rest_provider("binance", rest_provider)
            ws_provider = BinanceWebSocketProvider(self.binance_client)
            self.data_manager.register_ws_provider("binance_ws", ws_provider)

        await self.data_manager.start()

        # ── Step 4: Load historical data for strategies (after symbols resolved) ──
        await self._load_historical_data()

        # ── Step 5: Broker ──
        if self.config.broker_instance is not None:
            # Shared broker instance from caller (e.g. main.py Bot2) — single connection
            self.broker = self.config.broker_instance
        elif self.mode in (EngineMode.PAPER, EngineMode.BACKTEST):
            from .broker import MockBroker
            self.broker = MockBroker({"initial_balance": float(self.config.initial_capital)})
        elif self.mode == EngineMode.LIVE:
            self.broker = create_broker("binance", self.config.broker_config or {})
        else:
            raise NotImplementedError(f"Engine mode {self.mode} not supported")

        if not getattr(self.broker, "connected", False):
            await self.broker.connect()

        # ── Step 6: Risk Manager with REAL client, universe, and portfolio ──
        # Paper mode is flagged explicitly so check_risk uses its paper branch
        # even though a real (unauthenticated) client/universe now exist.
        self.risk_manager = FuturesRiskManager(
            client=self.binance_client,
            universe=self.symbol_universe,
            budget_manager=self.portfolio_manager,  # will be set after portfolio init
            config=RiskLimits(
                max_position_pct=float(self.config.max_position_size_pct),
                max_leverage=10,  # Locked at 10x
                default_leverage=10,
                min_leverage=1,
                max_portfolio_risk_pct=0.06,
                max_correlated_risk_pct=0.03,
                max_single_symbol_pct=0.05,
                max_daily_drawdown_pct=0.03,
                max_weekly_drawdown_pct=0.05,
                max_total_drawdown_pct=0.20,
                max_open_positions=10,
                min_time_between_trades_sec=60,
                cooldown_after_loss_sec=300
            )
        )

        # ── Step 7: Position Manager ──
        self.position_manager = PositionManager()
        self.position_manager.on_position_close = self._on_position_closed
        # Stage D (PT12): Wire SL/TP auto-close callbacks
        self.position_manager.on_stop_loss_hit = self._on_stop_loss_hit
        self.position_manager.on_take_profit_hit = self._on_take_profit_hit

        # ── Step 8: Order Manager ──
        self.order_manager = OrderManager(broker=self.broker)
        await self.order_manager.start()

        # ── Step 8b: LIVE startup — reconcile exchange positions into local records ──
        if self.mode == EngineMode.LIVE:
            await self._reconcile_exchange_positions()

        # ── Step 9: Portfolio Manager ──
        self.portfolio_manager = PortfolioManager(
            broker=self.broker,
            position_manager=self.position_manager
        )
        await self.portfolio_manager.initialize()

        # Stage D (PT13): Wire PositionManager -> PortfolioManager for funding tracking
        self.position_manager._portfolio_ref = self.portfolio_manager

        # Now that portfolio_manager exists, wire it into risk manager
        self.risk_manager.budget_manager = self.portfolio_manager
        self.risk_manager.paper_mode = self.mode in (EngineMode.PAPER, EngineMode.BACKTEST)

        # ── Step 10: Execution Engine ──
        exec_params = ExecutionParams(
            max_slippage_bps=self.config.max_slippage_bps
        )
        self.execution_engine = ExecutionEngine(
            config={"execution": exec_params.__dict__, "mode": self.mode.value},
            broker=self.broker,
            market_data=self.data_manager,
            order_manager=self.order_manager,
            position_manager=self.position_manager
        )

        # ── Step 11: Alert Manager ──
        alert_config = AlertConfig(
            channels=[AlertChannel.CONSOLE, AlertChannel.FILE],
            log_file="logs/engine_alerts.log"
        )
        self.alert_manager = AlertManager(alert_config)
        await self.alert_manager.start()

        # ── Step 12: Reporting Engine ──
        self.reporting_engine = ReportingEngine()

        # ── Step 13: Load strategies ──
        await self._load_strategies()

        # ── Step 14: Initialize Scanner and Entry Timer (reuses shared client/universe) ──
        await self._initialize_scanner_and_entry()

        # ── Step 15: Setup signal handlers ──
        self._setup_signals()

        self._initialized = True
        logger.info("Engine initialization complete")

    def _setup_correlation_id(self, setup) -> str:
        """SetupDetectedEvent default correlation id for a setup.

        Generates a unique UUID at detection time (PT09).
        This replaces the deterministic 'setup_{symbol}_{type}' format
        with a truly unique identifier that persists through the trade lifecycle.
        """
        # Use UUID for unique correlation ID at detection
        return f"trade_{uuid.uuid4().hex[:16]}"

    def _filter_duplicate_setups(self, setups: list) -> list:
        """
        PT10: Filter out setups that would create duplicate trades.

        Checks if there's already an active trade (position or pending entry)
        for the same symbol and side. Returns only setups that don't conflict.
        """
        if not setups:
            return setups

        filtered = []
        for setup in setups:
            symbol = setup.symbol
            side = "long" if setup.direction == 1 else "short"

            # Check for existing open position
            has_open_position = False
            for pos_id, position in self.position_manager.positions.items():
                if position.symbol == symbol and position.side.value == side:
                    if position.status in (PositionStatus.OPEN, PositionStatus.OPENING):
                        has_open_position = True
                        break

            # Check for pending entry orders
            has_pending_entry = False
            if self.entry_timer:
                for pending_symbol, orders in self.entry_timer._pending_orders.items():
                    if pending_symbol == symbol:
                        for order in orders:
                            if order.direction == setup.direction:
                                has_pending_entry = True
                                break

            if has_open_position or has_pending_entry:
                logger.info(f"Filtered duplicate setup: {symbol} {side} (open_position={has_open_position}, pending_entry={has_pending_entry})")
            else:
                filtered.append(setup)

        return filtered

    def _publish_event(self, event) -> bool:
        """Fire-and-forget publish onto the Phase 2 event bus (if running)."""
        if not self.event_bus:
            return False
        if hasattr(self.event_bus, "publish_fire_and_forget"):
            return self.event_bus.publish_fire_and_forget(event)
        # Backward-compat fallback: queue via a task on the running loop.
        try:
            asyncio.create_task(self.event_bus.publish(event))
            return True
        except RuntimeError:
            logger.warning("EventBus publish dropped (no running loop): %s", event.event_type.value)
            return False

    async def _on_entry_filled(self, entry_order):
        """Callback when an entry order is filled - execute the trade."""
        try:
            logger.info(f"Entry filled: {entry_order.id} {entry_order.symbol} {entry_order.direction} @ {entry_order.filled_price}")

            # R03: Read correlation_id from the originating setup metadata first,
            # persist it through the whole lifecycle (Setup -> Entry -> Signal -> Risk -> Order).
            # Only regenerate if none was stored at detection time.
            correlation_id = (entry_order.setup.metadata or {}).get("correlation_id")
            if not correlation_id:
                correlation_id = self._setup_correlation_id(entry_order.setup)
                entry_order.setup.metadata["correlation_id"] = correlation_id

            # Publish EntryFilledEvent
            if self.event_bus:
                event = EntryFilledEvent(entry_order=entry_order, source="entry_timer", correlation_id=correlation_id)
                self._publish_event(event)

            # Create signal for execution using correct SignalAction enum
            action = SignalAction.OPEN_LONG if entry_order.direction == 1 else SignalAction.OPEN_SHORT

            signal = Signal(
                symbol=entry_order.symbol,
                action=action,
                size=Decimal(str(entry_order.quantity)),
                price=Decimal(str(entry_order.filled_price)),
                strategy="RegimeGatedScanner",
                strength=SignalStrength.STRONG,
                stop_loss=Decimal(str(entry_order.stop_loss)) if entry_order.stop_loss else None,
                take_profit=Decimal(str(entry_order.take_profit_1)) if entry_order.take_profit_1 else None,
                trailing_stop=None,
                metadata={
                    "entry_order_id": entry_order.id,
                    "setup_type": entry_order.setup.setup_type.value,
                    "regime": entry_order.setup.regime.name_str,
                    "leverage": entry_order.leverage,
                    "correlation_id": correlation_id
                }
            )

            # Publish SignalGeneratedEvent
            if self.event_bus:
                event = SignalGeneratedEvent(signal=signal, source="entry_timer", correlation_id=correlation_id)
                self._publish_event(event)

            # Process through normal execution pipeline (await the async call)
            await self._process_signal(signal)

        except Exception as e:
            logger.error(f"Error processing filled entry order: {e}")
            # Re-raise to ensure failure is visible
            raise

    def _on_entry_rejected(self, entry_order, reason: str):
        """Callback when an entry order is rejected/expired/cancelled."""
        if not self.event_bus:
            return
        status = getattr(entry_order, "status", None)
        if status == EntryStatus.EXPIRED:
            event_type = EventType.ENTRY_EXPIRED
        elif status == EntryStatus.CANCELLED:
            event_type = EventType.ENTRY_CANCELLED
        else:
            event_type = EventType.ENTRY_REJECTED
        # R03: Read correlation_id from setup metadata, regenerate only if absent
        metadata = getattr(entry_order.setup, "metadata", None) or {}
        correlation_id = metadata.get("correlation_id")
        if not correlation_id:
            correlation_id = self._setup_correlation_id(entry_order.setup)
            metadata["correlation_id"] = correlation_id
        event = EntryTerminatedEvent(
            entry_order=entry_order,
            event_type=event_type,
            reason=reason,
            source="entry_timer",
            correlation_id=correlation_id,
        )
        self._publish_event(event)

    async def _load_historical_data(self):
        """Load historical data for all symbols."""
        from .data_manager import DataFrequency
        end_time = datetime.now(timezone.utc)
        start_time = end_time - timedelta(days=30)

        for symbol in self.config.symbols:
            await self.data_manager.get_historical_data(
                symbol,
                DataFrequency(self.config.timeframe),
                start_time,
                end_time,
                limit=self.config.lookback_bars
            )

    async def _load_strategies(self):
        """Load and initialize strategies."""
        # This would be configured via config file or strategy registry
        # For now, strategies are added via add_strategy()
        pass

    async def _initialize_scanner_and_entry(self):
        """Initialize the regime-gated scanner and entry timer (reuses shared client/universe)."""
        try:
            from .scanner import RegimeGatedScanner, ScannerConfig
            from .entry import RegimeAwareEntryTimer, EntryConfig
            from .event_bus import EventBus
            from .trade_state import TradeStateMachine
            from .events import EventType

            # Reuse shared BinanceClient and SymbolUniverse from initialize()
            # (created once in single-init sequence before this method is called)

            # Register symbols with data manager (if not already subscribed)
            if self.data_manager is not None and self.config.symbols:
                try:
                    from .data_manager import DataSubscription, DataFrequency
                    freq_map = {
                        "1m": DataFrequency.MINUTE_1,
                        "5m": DataFrequency.MINUTE_5,
                        "15m": DataFrequency.MINUTE_15,
                        "1h": DataFrequency.HOUR_1,
                        "4h": DataFrequency.HOUR_4,
                        "1d": DataFrequency.DAY_1,
                    }
                    freq = freq_map.get(self.config.timeframe, DataFrequency.HOUR_1)
                    subscription = DataSubscription(
                        symbols=list(self.config.symbols),
                        frequencies=[freq],
                        data_types=["ohlcv"],
                    )
                    result = self.data_manager.subscribe(subscription)
                    if asyncio.iscoroutine(result):
                        await result
                except Exception as e:
                    logger.warning(f"DataManager subscribe skipped: {e}")

            # Create scanner config
            self._scanner_config = ScannerConfig(
                min_volume_usd=50_000_000,
                max_symbols=50,
                er_window=96,
                er_low=0.05,
                er_high=0.12,
                confirm_bars=3,
                ema_fast=20,
                ema_slow=50,
                primary_timeframe=self.config.timeframe,
                lookback_bars=self.config.lookback_bars
            )

            # Create scanner using SHARED client and universe
            self.scanner = RegimeGatedScanner(
                client=self.binance_client,
                universe=self.symbol_universe,
                config=self._scanner_config
            )

            # Create entry config
            self._entry_config = EntryConfig(
                max_leverage=10,  # Locked at 10x per user constraint
                default_leverage=10,
                max_risk_per_trade=0.01,
                order_expiry_hours=4
            )

            # Create entry timer using SHARED client, universe, and risk manager
            self.entry_timer = RegimeAwareEntryTimer(
                scanner=self.scanner,
                universe=self.symbol_universe,
                client=self.binance_client,
                config=self._entry_config,
                risk_manager=self.risk_manager
            )

            # Set up fill callback to execute orders
            self.entry_timer.add_fill_callback(self._on_entry_filled)

            # Initialize Event Bus and Trade State Machine (Phase 2)
            self.event_bus = EventBus()
            self.trade_state_machine = TradeStateMachine()

            # Subscribe trade state machine to all event types
            for event_type in EventType:
                self.event_bus.subscribe(event_type, self.trade_state_machine.on_event)

            # Entry-order terminations (expired/cancelled/rejected) become
            # EntryTerminatedEvents
            self.entry_timer.add_reject_callback(self._on_entry_rejected)

            logger.info("Scanner and Entry Timer initialized (reusing shared client/universe)")

        except Exception as e:
            logger.error(f"Failed to initialize scanner and entry timer: {e}")
            # Fail fast - scanner is critical for regime-gated trading
            if self.config.mode != EngineMode.BACKTEST:
                raise

    def add_strategy(self, strategy: Any, config: Dict):
        """Add a strategy to the engine."""
        self.strategies[strategy.name] = strategy
        self.strategy_configs[strategy.name] = config

        # Set up strategy callbacks
        strategy.on_signal = self._on_strategy_signal
        strategy.on_position_open = self._on_strategy_position_open
        strategy.on_position_close = self._on_strategy_position_close

        # Initialize strategy with market data (best-effort)
        from .data_manager import DataFrequency
        for symbol in strategy.symbols:
            try:
                bar = self.data_manager.get_latest_bar(symbol, DataFrequency(self.config.timeframe))
                if bar:
                    strategy.update_market_data(bar)
            except Exception:
                pass

        logger.info(f"Added strategy: {strategy.name}")

    async def start(self):
        """Start the trading engine."""
        if self.state != EngineState.STOPPED:
            logger.warning(f"Engine already running: {self.state}")
            return

        self.state = EngineState.STARTING
        self._notify_state_change()

        try:
            await self.initialize()

            self.state = EngineState.RUNNING
            self.start_time = datetime.now(timezone.utc)
            self._notify_state_change()

            # Start background tasks
            self._main_task = asyncio.create_task(self._main_loop())
            self._report_task = asyncio.create_task(self._report_loop())
            self._snapshot_task = asyncio.create_task(self._snapshot_loop())
            self._state_save_task = asyncio.create_task(self._state_save_loop())
            self._scan_task = asyncio.create_task(self._scan_loop())

            # Start event bus
            if self.event_bus:
                await self.event_bus.start()

            logger.info(f"Engine started in {self.mode.value} mode")

            # Send startup alert
            self.alert_manager.info(
                title="Engine Started",
                message=f"{self.config.name} started in {self.mode.value} mode",
                metadata={"mode": self.mode.value, "symbols": self.config.symbols}
            )

        except Exception as e:
            # R02: Cleanup on failed initialization
            self._initialized = False
            self.state = EngineState.ERROR
            self._notify_state_change()
            logger.error(f"Failed to start engine: {e}")
            # Stop any partially started components
            try:
                if self.event_bus:
                    await self.event_bus.stop()
            except Exception:
                pass
            try:
                await self.data_manager.stop()
            except Exception:
                pass
            try:
                await self.broker.disconnect()
            except Exception:
                pass
            if self.on_error:
                await self.on_error(e)
            raise

    async def stop(self):
        """Stop the trading engine."""
        if self.state == EngineState.STOPPED:
            return

        logger.info("Stopping engine...")
        self.state = EngineState.STOPPING
        self._notify_state_change()

        # Cancel background tasks
        for task in [self._main_task, self._report_task, self._snapshot_task, self._state_save_task, self._scan_task]:
            if task:
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass

        # Close all positions if configured.
        # LIVE: only if close_all_on_stop=True — otherwise positions are left open
        # on the exchange and we alert loudly so they aren't silently forgotten.
        if self.config.mode != EngineMode.BACKTEST:
            if self.mode == EngineMode.LIVE and not self.config.close_all_on_stop:
                open_pos = [
                    (p.symbol, p.side.value, str(p.size))
                    for p in self.position_manager.positions.values()
                    if p.status == PositionStatus.OPEN
                ]
                logger.warning(
                    f"LIVE stop: close_all_on_stop=False - leaving {len(open_pos)} positions open on exchange: {open_pos}"
                )
                try:
                    self.alert_manager.warning(
                        "LIVE Positions Left Open",
                        f"Engine stopped with {len(open_pos)} positions open on exchange (close_all_on_stop=False): {open_pos}",
                    )
                except Exception as e:
                    logger.error(f"LIVE stop alert failed: {e}")
            else:
                await self._close_all_positions("engine_stop")

        # Cancel all orders
        await self.order_manager.cancel_all_orders()

        # Stop components
        await self.alert_manager.stop()
        await self.order_manager.stop()
        await self.data_manager.stop()
        await self.broker.disconnect()

        # Stop event bus
        if self.event_bus:
            await self.event_bus.stop()

        # Save final state
        await self._save_state()

        self.state = EngineState.STOPPED
        self._notify_state_change()

        logger.info("Engine stopped")

    async def pause(self):
        """Pause trading (keep connections alive)."""
        if self.state == EngineState.RUNNING:
            self.state = EngineState.PAUSED
            self._notify_state_change()
            logger.info("Engine paused")
            self.alert_manager.warning("Engine Paused", "Trading engine paused by user")

    async def resume(self):
        """Resume trading."""
        if self.state == EngineState.PAUSED:
            self.state = EngineState.RUNNING
            self._notify_state_change()
            logger.info("Engine resumed")
            self.alert_manager.info("Engine Resumed", "Trading engine resumed")

    async def _main_loop(self):
        """Main trading loop."""
        while self.state == EngineState.RUNNING:
            try:
                # Check for pause
                while self.state == EngineState.PAUSED:
                    await asyncio.sleep(1)

                if self.state != EngineState.RUNNING:
                    break

                # Process each symbol
                for symbol in self.config.symbols:
                    await self._process_symbol(symbol)

                # Update metrics
                self.metrics["uptime_sec"] = (datetime.now(timezone.utc) - self.start_time).total_seconds()

                # Sleep until next bar
                await self._sleep_until_next_bar()

            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Main loop error: {e}")
                self.metrics["errors"] += 1
                if self.on_error:
                    await self.on_error(e)
                await asyncio.sleep(5)  # Brief pause on error

    async def _process_symbol(self, symbol: str):
        """Process a single symbol."""
        from .data_manager import DataFrequency
        # Get latest market data
        bar = self.data_manager.get_latest_bar(symbol, DataFrequency(self.config.timeframe))
        if not bar:
            return

        self.metrics["last_bar_time"] = bar.timestamp

        # Update portfolio
        await self.portfolio_manager.sync_balances()
        self.portfolio_manager.take_snapshot()

        # Update positions with current price and funding rate (Stage D PT13)
        funding_rate = None
        try:
            premium = self.binance_client.get_premium_index(symbol)
            if premium and "lastFundingRate" in premium:
                funding_rate = Decimal(str(premium["lastFundingRate"]))
        except Exception as e:
            logger.debug(f"Could not fetch funding rate for {symbol}: {e}")

        for pos_id, position in list(self.position_manager.positions.items()):
            if position.symbol == symbol:
                self.position_manager.update_position(pos_id, bar.close, funding_rate)

        # Check risk limits
        if self.risk_manager is not None:
            violations = self.risk_manager.check_all_limits(
                self.portfolio_manager.get_total_equity(),
                self.position_manager.get_all_positions()
            )
            if violations:
                for v in violations:
                    self.alert_manager.warning(
                        title=f"Risk Limit: {v['type']}",
                        message=f"{v.get('symbol', 'Portfolio')}: {v}",
                        metadata=v
                    )

        # Check for filled entry orders from scanner/entry timer
        if self.entry_timer:
            try:
                prices = {
                    "close": float(bar.close),
                    "high": float(bar.high),
                    "low": float(bar.low)
                }
                filled = self.entry_timer.check_fills(symbol, prices["close"], prices["high"], prices["low"])
                for order in filled:
                    logger.info(f"Entry order filled via check_fills: {order.id} {symbol}")
            except Exception as e:
                logger.error(f"Error checking entry fills for {symbol}: {e}")

        # Run strategies for this symbol
        for strategy_name, strategy in self.strategies.items():
            if symbol in strategy.symbols:
                try:
                    # Update strategy market data
                    strategy.update_market_data(bar)

                    # Generate signal
                    signal = await strategy.on_bar(bar)

                    if signal and signal.action != SignalAction.NO_ACTION:
                        await self._process_signal(signal)

                except Exception as e:
                    logger.error(f"Strategy {strategy_name} error on {symbol}: {e}")
                    self.metrics["errors"] += 1

    async def _process_signal(self, signal: Signal):
        """Process a trading signal with centralized risk approval gate."""
        logger.info(f"Processing signal: {signal.action.value} {signal.symbol} ({signal.strategy})")

        # Get current price if not provided
        current_price = float(signal.price) if signal.price else self.data_manager.get_latest_price(signal.symbol)
        if not current_price:
            logger.warning(f"No price available for {signal.symbol}, skipping signal")
            return

        # Correlation id for the whole lifecycle of this trade.
        correlation_id = signal.metadata.get("correlation_id") if signal.metadata else None
        if not correlation_id:
            correlation_id = signal.signal_id

        # Publish SignalGeneratedEvent for strategy signals (scanner entries already published in _on_entry_filled)
        if self.event_bus and signal.strategy != "RegimeGatedScanner":
            event = SignalGeneratedEvent(signal=signal, source="strategy", correlation_id=correlation_id)
            self._publish_event(event)

        # Centralized risk check using FuturesRiskManager.check_risk (PositionRisk with ALLOW/REJECT)
        # This is the single risk approval gate for ALL orders (strategies + scanner entries)
        if self.risk_manager and signal.size:
            risk_result = self.risk_manager.check_risk(
                symbol=signal.symbol,
                side="long" if "long" in signal.action.value.lower() else "short",
                entry_price=current_price,
                stop_loss=float(signal.stop_loss) if signal.stop_loss else None,
                equity=self.portfolio_manager.get_total_equity(),
                positions=self.position_manager.get_all_positions()
            )

            # Publish RiskDecisionEvent
            if self.event_bus:
                event = RiskDecisionEvent(
                    risk=risk_result,
                    approved=(risk_result.action == RiskAction.ALLOW),
                    signal_id=signal.signal_id,
                    source="risk_manager",
                    correlation_id=correlation_id,
                )
                self._publish_event(event)

            if risk_result.action != RiskAction.ALLOW:
                logger.warning(f"Signal rejected by risk gate: {risk_result.reason} (action={risk_result.action.value})")
                self.alert_manager.warning(
                    title="Signal Rejected",
                    message=f"{signal.strategy} {signal.symbol}: {risk_result.reason}"
                )
                return

            # Use risk-approved quantity and leverage
            approved_qty = risk_result.max_quantity
            approved_leverage = risk_result.recommended_leverage
            margin_required = risk_result.margin_required

            if risk_result.warnings:
                for w in risk_result.warnings:
                    logger.info(f"Risk warning for {signal.symbol}: {w}")
        else:
            # Fallback to signal size if no risk manager
            approved_qty = float(signal.size)
            approved_leverage = 10
            margin_required = 0

        # R04: Reserve margin BEFORE submitting order (atomic reservation).
        # Release on any failure/cancel/rejection/expiry to prevent negative/double-count.
        margin_reserved = False
        if self.risk_manager and hasattr(self.risk_manager, 'budget_manager') and margin_required > 0:
            try:
                self.risk_manager.budget_manager.reserve_margin(margin_required)
                margin_reserved = True
                logger.debug(f"Reserved margin {margin_required} for {signal.symbol} before order submission")
            except Exception as e:
                logger.warning(f"Capital reservation failed: {e}")
                margin_reserved = False

        # Execute via execution engine with risk-approved params
        is_buy = "long" in signal.action.value.lower()
        result = await self.execution_engine.execute_order(
            symbol=signal.symbol,
            side="buy" if is_buy else "sell",
            quantity=Decimal(str(approved_qty)),
            order_type="market" if not signal.price else "limit",
            price=signal.price,
            strategy=signal.strategy,
            stop_loss=signal.stop_loss,
            take_profit=signal.take_profit,
            trailing_stop=signal.trailing_stop,
            leverage=approved_leverage
        )

        if not result.success:
            # R04: Rollback margin reservation on execution failure
            if margin_reserved and self.risk_manager and hasattr(self.risk_manager, 'budget_manager'):
                try:
                    self.risk_manager.budget_manager.release_margin(margin_required)
                    logger.debug(f"Released reserved margin {margin_required} after failed order for {signal.symbol}")
                except Exception as e:
                    logger.warning(f"Margin release after failed order: {e}")

            # Publish OrderEvent for rejected/failed order
            if self.event_bus:
                from .order_manager import Order, OrderSide, OrderType, OrderStatus
                order = Order(
                    symbol=signal.symbol,
                    side=OrderSide.BUY if is_buy else OrderSide.SELL,
                    type=OrderType.MARKET if not signal.price else OrderType.LIMIT,
                    quantity=Decimal(str(approved_qty)),
                    price=signal.price,
                    client_order_id=result.order_id,
                    status=OrderStatus.REJECTED,
                    leverage=approved_leverage
                )
                event = OrderEvent(order=order, event_type=EventType.ORDER_REJECTED, source="execution_engine", correlation_id=correlation_id)
                self._publish_event(event)

            self.alert_manager.error(
                title=f"Order Failed: {signal.symbol}",
                message=result.error or "Unknown error",
                symbol=signal.symbol,
                strategy=signal.strategy
            )
            return

        self.metrics["trades"] += 1

        # R04a: Margin was already reserved before submission; store reserved_margin on position
        # for accurate release at close (no re-computation at close time).

        # PT11b: Move position-open logic outside event_bus guard
        # Register the live position first so its close (via
        # _on_position_closed) can be threaded back onto the same
        # trade context with the identical correlation_id.
        from .position_manager import PositionSide
        try:
            position = self.position_manager.open_position(
                symbol=signal.symbol,
                side=PositionSide.LONG if is_buy else PositionSide.SHORT,
                size=result.filled_quantity,
                entry_price=result.avg_fill_price,
                strategy=signal.strategy,
                stop_loss=signal.stop_loss,
                take_profit=signal.take_profit,
                trailing_stop=signal.trailing_stop,
                metadata={"correlation_id": correlation_id},
            )
        except ValueError as e:
            # R05: Duplicate/opposing guard rejected — roll back reserved margin (R04)
            if margin_reserved and self.risk_manager and hasattr(self.risk_manager, 'budget_manager'):
                try:
                    self.risk_manager.budget_manager.release_margin(margin_required)
                    logger.debug(f"Released reserved margin {margin_required} after duplicate/opposing reject for {signal.symbol}")
                except Exception as e2:
                    logger.warning(f"Margin release after duplicate reject: {e2}")
            logger.info(f"Position open rejected for {signal.symbol}: {e}")
            if self.event_bus:
                from .order_manager import Order, OrderSide, OrderType, OrderStatus
                order = Order(
                    symbol=signal.symbol,
                    side=OrderSide.BUY if is_buy else OrderSide.SELL,
                    type=OrderType.MARKET if not signal.price else OrderType.LIMIT,
                    quantity=Decimal(str(approved_qty)),
                    price=signal.price,
                    client_order_id=result.order_id,
                    status=OrderStatus.REJECTED,
                    leverage=approved_leverage
                )
                event = OrderEvent(order=order, event_type=EventType.ORDER_REJECTED, source="execution_engine", correlation_id=correlation_id)
                self._publish_event(event)
            self.alert_manager.warning(
                title=f"Position Open Rejected: {signal.symbol}",
                message=str(e),
                symbol=signal.symbol,
                strategy=signal.strategy
            )
            return

        # PT11c: Seed fees_paid on position open with entry fees from execution result
        if position and result.fees:
            position.fees_paid = result.fees
            logger.debug(f"Seeded fees_paid={result.fees} for position {position.position_id}")

        # Stage D (PT13): Store reserved margin on position for accurate release
        if position and margin_required > 0:
            position.reserved_margin = margin_required

        # Publish events (inside event_bus guard)
        if self.event_bus:
            # Event-only shadow Order: records the executed fill without
            # touching the real OrderManager lifecycle.
            from .order_manager import Order, OrderSide, OrderType, OrderStatus
            order = Order(
                symbol=signal.symbol,
                side=OrderSide.BUY if is_buy else OrderSide.SELL,
                type=OrderType.MARKET if not signal.price else OrderType.LIMIT,
                quantity=Decimal(str(approved_qty)),
                price=signal.price,
                client_order_id=result.order_id,
                status=OrderStatus.FILLED,
                filled_quantity=result.filled_quantity,
                avg_fill_price=result.avg_fill_price,
                leverage=approved_leverage
            )
            event = OrderEvent(order=order, event_type=EventType.ORDER_FILLED, source="execution_engine", correlation_id=correlation_id)
            self._publish_event(event)

            # Also publish PositionOpenedEvent
            position_event = PositionEvent(
                symbol=signal.symbol,
                event_type=EventType.POSITION_OPENED,
                side="long" if is_buy else "short",
                entry_price=result.avg_fill_price,
                quantity=result.filled_quantity,
                leverage=approved_leverage,
                source="position_manager",
                correlation_id=correlation_id,
            )
            self._publish_event(position_event)

        if self.on_trade:
            await self.on_trade(result)

        self.alert_manager.info(
            title=f"Order Filled: {signal.symbol}",
            message=f"{signal.action.value} {result.filled_quantity} @ {result.avg_fill_price}",
            symbol=signal.symbol,
            strategy=signal.strategy,
            metadata={
                "order_id": result.order_id,
                "success": result.success,
                "filled_quantity": str(result.filled_quantity),
                "avg_fill_price": str(result.avg_fill_price),
                "fees": str(result.fees),
            }
        )

    async def _on_strategy_signal(self, signal: Signal):
        """Callback for strategy signals."""
        await self._process_signal(signal)

    async def _on_strategy_position_open(self, position):
        """Callback for strategy position open."""
        pass

    async def _on_strategy_position_close(self, position):
        """Callback for strategy position close."""
        pass

    def _on_position_closed(self, position):
        """Callback when position is closed."""
        # PT11a: Release reserved margin back to free balance
        try:
            # Stage D (PT13): Use reserved_margin stored on position at open time
            # Fallback to notional/10 for backward compatibility
            margin_used = position.reserved_margin
            if margin_used is None:
                notional = position.size * position.entry_price
                margin_used = notional / Decimal("10")  # 10x leverage
            self.portfolio_manager.release_margin(margin_used)
            logger.debug(f"Released margin {margin_used} for closed position {position.position_id}")
        except Exception as e:
            logger.warning(f"Margin release failed for {position.position_id}: {e}")

        # Record trade for reporting
        trade = self.create_trade_from_position(position, position.exit_price, position.exit_reason)
        self.reporting_engine.add_trade(trade)

        # Publish PositionClosedEvent (Phase 2 lifecycle)
        if self.event_bus:
            correlation_id = (position.metadata or {}).get("correlation_id")
            self._publish_event(PositionEvent(
                symbol=position.symbol,
                event_type=EventType.POSITION_CLOSED,
                side=getattr(position.side, "value", str(position.side)),
                entry_price=position.entry_price,
                exit_price=position.exit_price,
                quantity=position.size,
                leverage=10,  # Locked at 10x
                realized_pnl=position.realized_pnl,
                reason=position.exit_reason or "closed",
                source="position_manager",
                correlation_id=correlation_id,
            ))

        # Update portfolio
        self.portfolio_manager.take_snapshot()

        if self.on_position_change:
            self.on_position_change(position)

    # Stage D (PT12): SL/TP auto-close handlers
    def _on_stop_loss_hit(self, position, trigger_price):
        """Handle stop loss hit - close position at trigger price with fees."""
        logger.info(f"Stop loss hit for {position.position_id} @ {trigger_price}")
        self._close_position_at_price(position.position_id, trigger_price, "stop_loss")

    def _on_take_profit_hit(self, position, trigger_price):
        """Handle take profit hit - close position at trigger price with fees."""
        logger.info(f"Take profit hit for {position.position_id} @ {trigger_price}")
        self._close_position_at_price(position.position_id, trigger_price, "take_profit")

    def _close_position_at_price(self, position_id: str, price: Decimal, reason: str):
        """Close a position at a specific price (Stage D PT12 synchronous paper sim).

        Called from the sync PositionManager callbacks, which run inside the
        event loop thread, so we cannot await the async execution engine here
        (that would deadlock). In paper mode we simulate the exit fee directly
        using the same taker rate the execution engine models (0.04%).
        """
        position = self.position_manager.positions.get(position_id)
        if not position:
            logger.warning(f"Position not found for auto-close: {position_id}")
            return

        if self.mode == EngineMode.LIVE:
            # Schedule the async reduce-only market close; SL/TP callbacks are
            # synchronous, so we cannot await the execution engine here. The
            # position stays OPEN locally if the exchange does not fill.
            try:
                asyncio.ensure_future(self._close_position_live(position_id, reason))
            except RuntimeError:
                logger.error(f"LIVE auto-close for {position_id} could not be scheduled (no running loop) - position remains OPEN on exchange")
            return

        # Simulated taker exit fee (paper mode)
        exit_fees = position.size * price * Decimal("0.0004")

        # Close with exit fees (PT13: subtracted in realized_pnl)
        self.position_manager.close_position(position_id, price, reason, exit_fees)

    async def _close_position_live(self, position_id: str, reason: str) -> bool:
        """Close a position with a real reduce-only market order (LIVE mode).

        Places the opposite-side reduce-only order for the full position size,
        waits for the fill, then closes the local PositionManager record at the
        actual fill price with actual fees. On any failure the position stays
        open locally (and on the exchange) so nothing silently desyncs.
        """
        position = self.position_manager.positions.get(position_id)
        if not position:
            logger.warning(f"Position not found for LIVE close: {position_id}")
            return False

        from .position_manager import PositionSide
        is_long = position.side == PositionSide.LONG
        side = "sell" if is_long else "buy"

        logger.info(f"LIVE reduce-only close: {position_id} {position.symbol} {side} qty={position.size} reason={reason}")
        try:
            result = await self.execution_engine.execute_order(
                symbol=position.symbol,
                side=side,
                quantity=Decimal(position.size),
                order_type="market",
                strategy="engine_live_close",
                position_id=position_id,
                reduce_only=True,
            )
        except Exception as e:
            logger.error(f"LIVE close order failed for {position_id}: {e}")
            try:
                self.alert_manager.error(f"LIVE close failed: {position.symbol}", f"{position_id} close error: {e}")
            except Exception:
                pass
            return False

        if not result.success or result.filled_quantity <= 0:
            err = getattr(result, "error", None) or "no fill"
            logger.error(f"LIVE close not filled for {position_id}: {err}")
            try:
                self.alert_manager.error(f"LIVE close not filled: {position.symbol}", f"{position_id} reason={reason} error={err}")
            except Exception:
                pass
            return False

        # Confirmed fill — close the local record at the real fill price/fees.
        self.position_manager.close_position(
            position_id,
            Decimal(result.avg_fill_price),
            reason,
            Decimal(result.fees),
        )
        logger.info(f"LIVE position closed: {position_id} @ {result.avg_fill_price} fees={result.fees}")
        return True

    async def _reconcile_exchange_positions(self):
        """LIVE startup: seed local records from real exchange positions.

        Fetches open positions from the broker and mirrors them into
        PositionManager so SL/TP monitoring, reporting, and closes work from
        the first bar. Symbols already tracked locally are skipped (the local
        record wins) since state restore runs before this on restart.
        Failures are logged and never abort startup.
        """
        if self.mode != EngineMode.LIVE or not self.broker:
            return
        try:
            exchange_positions = await self.broker.get_positions()
        except Exception as e:
            logger.error(f"Startup position reconciliation failed: {e}")
            return

        from .position_manager import PositionSide, PositionStatus
        for ep in exchange_positions:
            try:
                size = Decimal(str(getattr(ep, "size", "0")))
                if size <= 0:
                    continue
                side_str = str(getattr(ep, "side", "")).lower()
                symbol = str(getattr(ep, "symbol", "")).upper()
                already = any(
                    p.symbol == symbol and p.side.value == side_str and p.status in (PositionStatus.OPEN, PositionStatus.OPENING)
                    for p in self.position_manager.positions.values()
                )
                if already:
                    logger.info(f"Reconciliation skip (already tracked): {symbol} {side_str}")
                    continue
                self.position_manager.open_position(
                    symbol=symbol,
                    side=PositionSide.LONG if side_str == "long" else PositionSide.SHORT,
                    size=size,
                    entry_price=Decimal(str(getattr(ep, "entry_price", "0"))),
                    strategy="reconciled",
                    position_id=f"recon_{symbol}_{side_str}",
                    metadata={"reconciled_from_exchange": True},
                )
                logger.info(f"Reconciled exchange position: {symbol} {side_str} size={size} @ {getattr(ep, 'entry_price', '?')}")
            except Exception as e:
                logger.warning(f"Reconciliation failed for {getattr(ep, 'symbol', '?')}: {e}")

    def create_trade_from_position(self, position, exit_price, exit_reason):
        """Create trade record from closed position."""
        from .reporting import create_trade_from_position
        return create_trade_from_position(position, exit_price, exit_reason)

    async def _close_all_positions(self, reason: str):
        """Close all open positions."""
        if self.mode == EngineMode.LIVE:
            # Place real reduce-only market orders for each open position; positions
            # that don't fill stay open locally so nothing silently desyncs.
            closed_any = False
            for pos_id, position in list(self.position_manager.positions.items()):
                try:
                    ok = await self._close_position_live(pos_id, reason)
                    closed_any = closed_any or ok
                except Exception as e:
                    logger.error(f"LIVE close-all failed for {pos_id}: {e}")
            if not closed_any:
                logger.warning("LIVE close-all: no positions were closed on the exchange - check alerts")
            return
        for pos_id, position in list(self.position_manager.positions.items()):
            price = self.data_manager.get_latest_price(position.symbol)
            if price:
                # Fix: close_position is sync, don't await it
                self.position_manager.close_position(pos_id, price, reason)

    async def _report_loop(self):
        """Periodic reporting loop."""
        while self.state in (EngineState.RUNNING, EngineState.PAUSED):
            try:
                await asyncio.sleep(self.config.report_interval_sec)

                if self.state not in (EngineState.RUNNING, EngineState.PAUSED):
                    break

                await self._generate_report()

            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Report loop error: {e}")

    async def _snapshot_loop(self):
        """Periodic snapshot loop."""
        while self.state in (EngineState.RUNNING, EngineState.PAUSED):
            try:
                await asyncio.sleep(self.config.snapshot_interval_sec)

                if self.state not in (EngineState.RUNNING, EngineState.PAUSED):
                    break

                self.portfolio_manager.take_snapshot()

            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Snapshot loop error: {e}")

    async def _state_save_loop(self):
        """Periodic state save loop."""
        while self.state in (EngineState.RUNNING, EngineState.PAUSED):
            try:
                await asyncio.sleep(self.config.save_state_interval_sec)

                if self.state not in (EngineState.RUNNING, EngineState.PAUSED):
                    break

                await self._save_state()

            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"State save loop error: {e}")

    async def _scan_loop(self):
        """Periodic scanner loop - scans for new setups and processes entries (non-blocking)."""
        # Initial delay before first scan
        await asyncio.sleep(30)

        while self.state in (EngineState.RUNNING, EngineState.PAUSED):
            try:
                # Check if scanner is initialized
                if not self.scanner or not self.entry_timer:
                    await asyncio.sleep(60)
                    continue

                # Check if enough time has passed since last scan (config-driven)
                if self.last_scan_time:
                    from datetime import timedelta
                    time_since_scan = datetime.now(timezone.utc) - self.last_scan_time
                    scan_interval = timedelta(seconds=self.config.scan_interval_sec)
                    if time_since_scan < scan_interval:
                        await asyncio.sleep(30)
                        continue

                logger.info("Running regime-gated scan...")
                equity = self.portfolio_manager.get_total_equity()

                # Scan all symbols for setups (non-blocking)
                setups = await asyncio.to_thread(self.scanner.scan_all)

                if setups:
                    logger.info(f"Found {len(setups)} setups from scanner")
                    # Publish SetupDetectedEvent for each setup (correlation shared with downstream events)
                    # PT09: Generate unique correlation_id ONCE at detection time
                    for setup in setups:
                        correlation_id = self._setup_correlation_id(setup)
                        # Store correlation_id on setup for downstream use
                        setup.metadata["correlation_id"] = correlation_id
                        if self.event_bus:
                            event = SetupDetectedEvent(setup=setup, source="scanner", correlation_id=correlation_id)
                            self._publish_event(event)

                    # Process setups into entry orders (non-blocking if CPU-bound)
                    # PT10: Filter out setups that would create duplicate trades
                    setups_to_process = self._filter_duplicate_setups(setups)
                    if len(setups_to_process) < len(setups):
                        logger.info(f"Filtered {len(setups) - len(setups_to_process)} duplicate setups")

                    orders = await asyncio.to_thread(self.entry_timer.process_setups, setups_to_process, float(equity))
                    logger.info(f"Created {len(orders)} entry orders")

                    # Publish EntryOrderCreatedEvent for each order
                    if self.event_bus:
                        for order in orders:
                            # Use the correlation_id stored on the setup
                            correlation_id = order.setup.metadata.get("correlation_id") or self._setup_correlation_id(order.setup)
                            event = EntryOrderCreatedEvent(entry_order=order, source="entry_timer", correlation_id=correlation_id)
                            self._publish_event(event)
                else:
                    logger.info("No setups found in this scan")

                self.last_scan_time = datetime.now(timezone.utc)

            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Scan loop error: {e}")

            # Sleep before next scan
            await asyncio.sleep(60)

    async def _generate_report(self):
        """Generate and log performance report."""
        equity = self.portfolio_manager.get_total_equity()
        daily_pnl = self.portfolio_manager.get_daily_pnl()
        drawdown = self.portfolio_manager.get_drawdown()

        report = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "equity": str(equity),
            "daily_pnl": str(daily_pnl),
            "drawdown_pct": float(drawdown * 100),
            "open_positions": len(self.position_manager.positions),
            "total_trades": self.metrics["trades"],
            "uptime_hours": self.metrics["uptime_sec"] / 3600
        }

        logger.info(f"Status: Equity={equity}, Daily PnL={daily_pnl}, DD={drawdown*100:.2f}%, Positions={len(self.position_manager.positions)}")

        # Check daily loss limit
        if abs(daily_pnl) > self.config.initial_capital * self.config.daily_loss_limit_pct:
            if daily_pnl < 0:
                self.alert_manager.critical(
                    title="Daily Loss Limit Exceeded",
                    message=f"Daily loss {daily_pnl} exceeds limit {self.config.daily_loss_limit_pct*100}%"
                )
                # Could auto-pause here

    async def _save_state(self):
        """Save engine state to file."""
        import json
        import os

        os.makedirs(os.path.dirname(self.config.state_file) or ".", exist_ok=True)

        state = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "mode": self.mode.value,
            "state": self.state.value,
            "metrics": self.metrics,
            "position_manager": self.position_manager.to_dict(),
            "order_manager": self.order_manager.to_dict(),
            "portfolio": self.portfolio_manager.to_dict()
        }

        def _json_default(obj):
            if isinstance(obj, datetime):
                return obj.isoformat()
            if isinstance(obj, Decimal):
                return str(obj)
            raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")

        with open(self.config.state_file, 'w') as f:
            json.dump(state, f, indent=2, default=_json_default)

        self.last_state_save = datetime.now(timezone.utc)

    async def load_state(self, filepath: str):
        """Load engine state from file."""
        import json

        with open(filepath, 'r') as f:
            state = json.load(f)

        # Restore components
        self.position_manager = PositionManager.from_dict(state["position_manager"])
        self.order_manager = OrderManager.from_dict(state["order_manager"], broker=self.broker)
        self.portfolio_manager = PortfolioManager.from_dict(
            state["portfolio"], broker=self.broker, position_manager=self.position_manager
        )

        logger.info(f"State loaded from {filepath}")

    def _sleep_until_next_bar(self):
        """Sleep until next bar time."""
        # Simplified: just sleep for a short interval
        # In production, calculate exact time to next bar
        return asyncio.sleep(1)

    def _setup_signals(self):
        """Setup signal handlers for graceful shutdown."""
        def signal_handler(signum, frame):
            logger.info(f"Received signal {signum}, initiating shutdown...")
            asyncio.create_task(self.stop())

        signal.signal(signal.SIGINT, signal_handler)
        signal.signal(signal.SIGTERM, signal_handler)

    def _notify_state_change(self):
        """Notify state change callback."""
        if self.on_state_change:
            self.on_state_change(self.state)

    def get_status(self) -> Dict:
        """Get engine status."""
        return {
            "name": self.config.name,
            "state": self.state.value,
            "mode": self.mode.value,
            "uptime_sec": self.metrics["uptime_sec"],
            "equity": str(self.portfolio_manager.get_total_equity()) if self.portfolio_manager else "0",
            "daily_pnl": str(self.portfolio_manager.get_daily_pnl()) if self.portfolio_manager else "0",
            "drawdown_pct": float(self.portfolio_manager.get_drawdown() * 100) if self.portfolio_manager else 0,
            "open_positions": len(self.position_manager.positions) if self.position_manager else 0,
            "active_orders": len(self.order_manager.get_active_orders()) if self.order_manager else 0,
            "strategies": {name: s.get_stats() for name, s in self.strategies.items()},
            "metrics": self.metrics
        }


async def create_engine(config: EngineConfig) -> TradingEngine:
    """Factory function to create and initialize engine."""
    engine = TradingEngine(config)
    return engine