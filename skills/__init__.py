"""
Crypto Futures Trading Bot - Skills Package.
Phase 3: Risk & Execution Skills
Phase 4: Infrastructure & Operations Skills
"""

from .risk import (
    FuturesRiskManager,
    RiskManager,
    RiskLimits,
    RiskConfig,
    RiskAction,
    RiskMetrics,
    PositionRisk,
    create_risk_manager_from_config
)

from .exit import (
    ExitManager,
    ExitConfig,
    ExitRule,
    ExitType,
    ExitTrigger,
    StopLossType,
    create_exit_manager_from_config
)

from .budget import (
    BudgetManager,
    BudgetConfig,
    CapitalAllocation,
    AllocationStrategy,
    create_budget_manager_from_config
)

from .alerts import (
    AlertManager,
    AlertConfig,
    Alert,
    AlertLevel,
    AlertChannel,
    create_alert_manager_from_config,
    init_alerts
)

from .position_manager import (
    PositionManager,
    Position,
    PositionSide,
    PositionStatus
)

from .order_manager import (
    OrderManager,
    Order,
    OrderSide,
    OrderType,
    OrderStatus,
    TimeInForce,
    create_market_order,
    create_limit_order,
    create_stop_order,
    create_stop_limit_order,
    create_take_profit_order,
    create_trailing_stop_order
)

from .portfolio import (
    PortfolioManager,
    Balance,
    PortfolioSnapshot,
    AssetClass
)

from .execution import (
    ExecutionEngine,
    ExecutionParams,
    ExecutionResult,
    ExecutionMode,
    SlippageModel
)

from .reporting import (
    ReportingEngine,
    TradeRecord,
    PerformanceMetrics,
    ReportFormat,
    ReportPeriod,
    create_trade_from_position
)

from .backtest import (
    BacktestEngine,
    BacktestConfig,
    BacktestResult,
    BacktestMode,
    run_backtest
)

from .strategy_base import (
    StrategyBase,
    MultiSymbolStrategy,
    StrategyConfig,
    Signal,
    SignalAction,
    SignalStrength,
    MarketData,
    IndicatorMixin,
    create_strategy
)

from .events import (
    Event,
    EventType,
    SetupDetectedEvent,
    RegimeChangedEvent,
    EntryOrderCreatedEvent,
    EntryFilledEvent,
    EntryTerminatedEvent,
    SignalGeneratedEvent,
    RiskDecisionEvent,
    OrderEvent,
    PositionEvent,
    EVENT_CLASSES
)

from .event_bus import (
    EventBus,
    Subscription,
    create_trading_bus
)

from .trade_state import (
    TradeState,
    TradeContext,
    TradeStateMachine,
    InvalidTransitionError,
    TERMINAL_STATES
)

from .data_manager import (
    DataManager,
    DataProvider,
    MockDataProvider,
    DataSubscription,
    OHLCVBar,
    TradeData,
    OrderBookSnapshot,
    DataSource,
    DataFrequency,
    init_data_manager
)

from .engine import (
    TradingEngine,
    EngineConfig,
    EngineState,
    EngineMode,
    create_engine
)

from .broker import (
    BrokerBase,
    MockBroker,
    OrderRequest,
    OrderResponse,
    Position as BrokerPosition,
    AccountInfo,
    TickerInfo,
    OrderBook,
    FundingRate,
    create_broker,
    BinanceBroker
)

from .logging_config import (
    TradingLogger,
    StructuredLogger,
    setup_logging,
    JSONFormatter,
    ColoredFormatter,
    get_structured_logger,
    temporary_log_level
)

from .config_manager import (
    ConfigManager,
    ConfigSource,
    get_config_manager,
    get_config,
    init_config,
    DEFAULT_SCHEMA
)

from .health import (
    HealthMonitor,
    HealthStatus,
    ComponentType,
    HealthCheck,
    SystemMetrics,
    create_health_monitor,
    init_health_monitor,
    check_broker_connection,
    check_data_feed,
    check_risk_limits,
    check_position_sync,
    check_order_latency
)

from .persistence import (
    PersistenceManager,
    StorageBackend,
    SnapshotType,
    SnapshotMetadata,
    StateCheckpoint,
    create_position_serializer,
    create_portfolio_serializer,
    create_order_serializer,
    create_engine_serializer,
    init_persistence
)

from .cli import (
    TradingBotCLI,
    CLI,
    create_cli,
    main
)

from .operations import (
    TaskScheduler,
    ScheduledTask,
    MaintenanceTask,
    DeploymentManager,
    ProcessManager,
    MaintenanceManager,
    OperationsManager,
    MaintenanceTask,
    get_system_info,
    setup_signal_handlers,
    run_with_graceful_shutdown,
    validate_environment
)

__all__ = [
    # Risk
    "FuturesRiskManager",
    "RiskLimits",
    "RiskAction",
    "RiskMetrics",
    "PositionRisk",
    "create_risk_manager_from_config",

    # Exit
    "ExitManager",
    "ExitConfig",
    "ExitRule",
    "ExitType",
    "ExitTrigger",
    "StopLossType",
    "create_exit_manager_from_config",

    # Budget
    "BudgetManager",
    "BudgetConfig",
    "CapitalAllocation",
    "AllocationStrategy",
    "create_budget_manager_from_config",

    # Alerts
    "AlertManager",
    "AlertConfig",
    "Alert",
    "AlertLevel",
    "AlertChannel",
    "create_alert_manager_from_config",

    # Position Manager
    "PositionManager",
    "Position",
    "PositionSide",
    "PositionStatus",

    # Order Manager
    "OrderManager",
    "Order",
    "OrderSide",
    "OrderType",
    "OrderStatus",
    "TimeInForce",
    "create_market_order",
    "create_limit_order",
    "create_stop_order",
    "create_stop_limit_order",
    "create_take_profit_order",
    "create_trailing_stop_order",

    # Portfolio
    "PortfolioManager",
    "Balance",
    "PortfolioSnapshot",
    "AssetClass",

    # Execution
    "ExecutionEngine",
    "ExecutionParams",
    "ExecutionResult",
    "ExecutionMode",
    "SlippageModel",

    # Reporting
    "ReportingEngine",
    "TradeRecord",
    "PerformanceMetrics",
    "ReportFormat",
    "ReportPeriod",
    "create_trade_from_position",

    # Backtest
    "BacktestEngine",
    "BacktestConfig",
    "BacktestResult",
    "BacktestMode",
    "run_backtest",

    # Strategy Base
    "StrategyBase",
    "MultiSymbolStrategy",
    "StrategyConfig",
    "Signal",
    "SignalAction",
    "SignalStrength",
    "MarketData",
    "IndicatorMixin",
    "create_strategy",

    # Events (Phase 2)
    "Event",
    "EventType",
    "SetupDetectedEvent",
    "RegimeChangedEvent",
    "EntryOrderCreatedEvent",
    "EntryFilledEvent",
    "EntryTerminatedEvent",
    "SignalGeneratedEvent",
    "RiskDecisionEvent",
    "OrderEvent",
    "PositionEvent",
    "EVENT_CLASSES",

    # Event Bus (Phase 2)
    "EventBus",
    "Subscription",
    "create_trading_bus",

    # Trade State Machine (Phase 2)
    "TradeState",
    "TradeContext",
    "TradeStateMachine",
    "InvalidTransitionError",
    "TERMINAL_STATES",

    # Data Manager
    "DataManager",
    "DataProvider",
    "MockDataProvider",
    "DataSubscription",
    "OHLCVBar",
    "TradeData",
    "OrderBookSnapshot",
    "DataSource",
    "DataFrequency",

    # Engine
    "TradingEngine",
    "EngineConfig",
    "EngineState",
    "EngineMode",
    "create_engine",

    # Broker
    "BrokerBase",
    "MockBroker",
    "OrderRequest",
    "OrderResponse",
    "BrokerPosition",  # alias for broker.Position (was overwritten by Position import)
    "AccountInfo",
    "TickerInfo",
    "OrderBook",
    "FundingRate",
    "create_broker",
    "BinanceBroker",

    # Logging
    "TradingLogger",
    "StructuredLogger",
    "setup_logging",
    "JSONFormatter",
    "ColoredFormatter",
    "get_structured_logger",
    "temporary_log_level",

    # Config Manager
    "ConfigManager",
    "ConfigSource",
    "get_config_manager",
    "init_config",
    "DEFAULT_SCHEMA",

    # Health
    "HealthMonitor",
    "HealthStatus",
    "ComponentType",
    "HealthCheck",
    "SystemMetrics",
    "create_health_monitor",
    "check_broker_connection",
    "check_data_feed",
    "check_risk_limits",
    "check_position_sync",
    "check_order_latency",

    # Persistence
    "PersistenceManager",
    "StorageBackend",
    "SnapshotType",
    "SnapshotMetadata",
    "StateCheckpoint",
    "create_position_serializer",
    "create_portfolio_serializer",
    "create_order_serializer",
    "create_engine_serializer",

    # CLI
    "TradingBotCLI",
    "create_cli",
    "main",

    # Operations
    "TaskScheduler",
    "ScheduledTask",
    "MaintenanceTask",
    "DeploymentManager",
    "ProcessManager",
    "MaintenanceManager",
    "OperationsManager",
    "get_system_info",
    "setup_signal_handlers",
    "run_with_graceful_shutdown",
    "validate_environment",
]

# Version
__version__ = "1.0.0"