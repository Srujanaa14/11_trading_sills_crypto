"""
Execution Engine for Crypto Futures.
Handles order execution, slippage estimation, and fill management.
"""
import logging
import asyncio
from typing import Dict, List, Optional, Any, Callable
from dataclasses import dataclass, field
from enum import Enum
from datetime import datetime, timezone
from decimal import Decimal
import random

logger = logging.getLogger(__name__)


class ExecutionMode(Enum):
    """Execution mode."""
    LIVE = "live"
    PAPER = "paper"
    BACKTEST = "backtest"


class SlippageModel(Enum):
    """Slippage model."""
    FIXED = "fixed"
    LINEAR = "linear"
    SQRT = "sqrt"
    VOLUME_WEIGHTED = "volume_weighted"
    ALMQUIST = "almquist"  # Almgren-Chriss model


@dataclass
class MarketState:
    """Current market state for execution."""
    symbol: str
    bid: Decimal
    ask: Decimal
    mid: Decimal
    spread: Decimal
    bid_size: Decimal
    ask_size: Decimal
    volume_24h: Decimal
    volatility: Decimal  # Annualized
    timestamp: datetime

    @property
    def spread_bps(self) -> Decimal:
        if self.mid == 0:
            return Decimal("0")
        return (self.spread / self.mid) * Decimal("10000")


@dataclass
class ExecutionParams:
    """Execution parameters."""
    # Slippage
    slippage_model: SlippageModel = SlippageModel.LINEAR
    base_slippage_bps: Decimal = Decimal("2")  # Base slippage in basis points
    max_slippage_bps: Decimal = Decimal("50")  # Max slippage cap

    # Participation
    max_participation_rate: Decimal = Decimal("0.1")  # Max 10% of volume
    min_order_size: Decimal = Decimal("10")  # Minimum order size (USD)

    # Timing
    execution_horizon_sec: int = 60  # Target execution time
    slice_interval_sec: int = 10  # Time between slices

    # Risk
    max_market_impact_bps: Decimal = Decimal("20")
    urgency: Decimal = Decimal("0.5")  # 0 = patient, 1 = urgent

    # Fees
    maker_fee_bps: Decimal = Decimal("2")
    taker_fee_bps: Decimal = Decimal("5")

    # Paper trading
    paper_fill_probability: Decimal = Decimal("0.95")
    paper_latency_ms: int = 100


@dataclass
class ExecutionResult:
    """Result of order execution."""
    success: bool
    order_id: str
    filled_quantity: Decimal
    avg_fill_price: Decimal
    slippage_bps: Decimal
    fees: Decimal
    market_impact_bps: Decimal
    execution_time_sec: float
    slices: List[Dict]
    error: Optional[str] = None

    def to_dict(self) -> Dict:
        return {
            "success": self.success,
            "order_id": self.order_id,
            "filled_quantity": str(self.filled_quantity),
            "avg_fill_price": str(self.avg_fill_price),
            "slippage_bps": str(self.slippage_bps),
            "fees": str(self.fees),
            "market_impact_bps": str(self.market_impact_bps),
            "execution_time_sec": self.execution_time_sec,
            "slices": self.slices,
            "error": self.error,
        }


class ExecutionEngine:
    """
    Smart order execution engine.
    Supports TWAP, VWAP, POV, and adaptive execution algorithms.
    """

    def __init__(
        self,
        config: Optional[Dict] = None,
        broker=None,
        market_data=None,
        order_manager=None,
        position_manager=None
    ):
        self.config = config or {}
        self.broker = broker
        self.market_data = market_data
        self.order_manager = order_manager
        self.position_manager = position_manager

        # Execution parameters
        self.params = ExecutionParams(**self.config.get("execution", {}))

        # Mode
        self.mode = ExecutionMode(self.config.get("mode", "paper"))

        # State
        self.active_executions: Dict[str, Dict] = {}
        self.execution_history: List[ExecutionResult] = []
        self.max_history = self.config.get("max_history", 1000)

        # Callbacks
        self.on_execution_start: Optional[Callable] = None
        self.on_execution_complete: Optional[Callable] = None
        self.on_slice_fill: Optional[Callable] = None

    async def execute_order(
        self,
        symbol: str,
        side: str,
        quantity: Decimal,
        order_type: str = "market",
        price: Optional[Decimal] = None,
        strategy: str = "",
        position_id: Optional[str] = None,
        urgency: Optional[Decimal] = None,
        **kwargs
    ) -> ExecutionResult:
        """
        Execute an order using smart routing.

        Args:
            symbol: Trading symbol
            side: "buy" or "sell"
            quantity: Order quantity
            order_type: "market", "limit", "twap", "vwap", "pov"
            price: Limit price (for limit orders)
            strategy: Strategy name
            position_id: Position ID
            urgency: Execution urgency (0-1)

        Returns:
            ExecutionResult with fill details
        """
        start_time = datetime.now(timezone.utc)
        order_id = f"exec_{symbol}_{side}_{int(start_time.timestamp())}"

        # Get market state
        market_state = await self._get_market_state(symbol)
        if not market_state:
            return ExecutionResult(
                success=False,
                order_id=order_id,
                filled_quantity=Decimal("0"),
                avg_fill_price=Decimal("0"),
                slippage_bps=Decimal("0"),
                fees=Decimal("0"),
                market_impact_bps=Decimal("0"),
                execution_time_sec=0,
                slices=[],
                error="Failed to get market state"
            )

        # Check minimum order size
        notional = quantity * market_state.mid
        if notional < self.params.min_order_size:
            return ExecutionResult(
                success=False,
                order_id=order_id,
                filled_quantity=Decimal("0"),
                avg_fill_price=Decimal("0"),
                slippage_bps=Decimal("0"),
                fees=Decimal("0"),
                market_impact_bps=Decimal("0"),
                execution_time_sec=0,
                slices=[],
                error=f"Order size ${notional} below minimum ${self.params.min_order_size}"
            )

        # Select execution algorithm
        if self.mode == ExecutionMode.LIVE and self.broker and order_type != "limit":
            # LIVE: single market order placement (no TWAP/VWAP/POV slicing delays)
            result = await self._execute_market(order_id, symbol, side, quantity, market_state, urgency, **kwargs)
        elif order_type == "market":
            result = await self._execute_market(order_id, symbol, side, quantity, market_state, urgency, **kwargs)
        elif order_type == "limit":
            result = await self._execute_limit(order_id, symbol, side, quantity, price, market_state, **kwargs)
        elif order_type == "twap":
            result = await self._execute_twap(order_id, symbol, side, quantity, market_state, urgency, **kwargs)
        elif order_type == "vwap":
            result = await self._execute_vwap(order_id, symbol, side, quantity, market_state, urgency, **kwargs)
        elif order_type == "pov":
            result = await self._execute_pov(order_id, symbol, side, quantity, market_state, urgency, **kwargs)
        elif order_type == "adaptive":
            result = await self._execute_adaptive(order_id, symbol, side, quantity, market_state, urgency, **kwargs)
        else:
            result = await self._execute_market(order_id, symbol, side, quantity, market_state, urgency, **kwargs)

        # Add metadata
        result.order_id = order_id
        result.execution_time_sec = (datetime.now(timezone.utc) - start_time).total_seconds()

        # Record history
        self.execution_history.append(result)
        if len(self.execution_history) > self.max_history:
            self.execution_history.pop(0)

        if self.on_execution_complete:
            self.on_execution_complete(result)

        return result

    async def _execute_market(
        self,
        order_id: str,
        symbol: str,
        side: str,
        quantity: Decimal,
        market_state: MarketState,
        urgency: Optional[Decimal],
        **kwargs
    ) -> ExecutionResult:
        """Execute market order."""
        # In LIVE mode place a single market order directly (no slicing / sleep)
        if self.mode == ExecutionMode.LIVE and self.broker:
            fill = await self._execute_live_slice(symbol, side, quantity, market_state.mid, reduce_only=kwargs.get("reduce_only", False))
            return ExecutionResult(
                success=fill["filled"] > 0,
                order_id=order_id,
                filled_quantity=fill["filled"],
                avg_fill_price=fill["price"],
                slippage_bps=fill["slippage_bps"],
                fees=fill["fees"],
                market_impact_bps=Decimal("0"),
                execution_time_sec=0,
                slices=[{
                    "quantity": str(fill["filled"]),
                    "price": str(fill["price"]),
                    "slippage_bps": str(fill["slippage_bps"]),
                    "fees": str(fill["fees"]),
                    "timestamp": fill["timestamp"].isoformat()
                }]
            )

        slices = []
        total_filled = Decimal("0")
        total_cost = Decimal("0")
        total_fees = Decimal("0")

        remaining = quantity

        while remaining > 0:
            # Get fresh market state
            market_state = await self._get_market_state(symbol)
            if not market_state:
                break

            # Calculate slice size
            slice_size = self._calculate_slice_size(remaining, market_state, urgency)

            # Estimate slippage
            slippage = self._estimate_slippage(slice_size, market_state, side)

            # Calculate fill price
            if side == "buy":
                fill_price = market_state.ask * (Decimal("1") + slippage / Decimal("10000"))
            else:
                fill_price = market_state.bid * (Decimal("1") - slippage / Decimal("10000"))

            # Execute slice
            if self.mode == ExecutionMode.LIVE and self.broker:
                fill = await self._execute_live_slice(symbol, side, slice_size, fill_price)
            else:
                fill = await self._execute_paper_slice(symbol, side, slice_size, fill_price, market_state)

            if fill["filled"] > 0:
                total_filled += fill["filled"]
                total_cost += fill["filled"] * fill["price"]
                total_fees += fill["fees"]
                remaining -= fill["filled"]

                slices.append({
                    "quantity": str(fill["filled"]),
                    "price": str(fill["price"]),
                    "slippage_bps": str(fill["slippage_bps"]),
                    "fees": str(fill["fees"]),
                    "timestamp": fill["timestamp"].isoformat()
                })

                if self.on_slice_fill:
                    self.on_slice_fill(order_id, fill)

            # Check if done
            if remaining <= Decimal("0.001"):  # Dust threshold
                break

            # Wait before next slice
            await asyncio.sleep(self.params.slice_interval_sec)

        avg_price = total_cost / total_filled if total_filled > 0 else Decimal("0")
        total_slippage = self._calculate_total_slippage(slices, market_state, side)
        market_impact = self._estimate_market_impact(total_filled, market_state)

        return ExecutionResult(
            success=total_filled > 0,
            order_id=order_id,
            filled_quantity=total_filled,
            avg_fill_price=avg_price,
            slippage_bps=total_slippage,
            fees=total_fees,
            market_impact_bps=market_impact,
            execution_time_sec=0,  # Set by caller
            slices=slices
        )

    async def _execute_limit(
        self,
        order_id: str,
        symbol: str,
        side: str,
        quantity: Decimal,
        limit_price: Decimal,
        market_state: MarketState,
        **kwargs
    ) -> ExecutionResult:
        """Execute limit order."""
        if self.mode == ExecutionMode.LIVE and self.broker:
            # FIX: Convert string side/order_type to OrderSide/OrderType enums
            from skills.order_manager import OrderSide, OrderType
            side_enum = OrderSide(side) if side in ("buy", "sell") else OrderSide.BUY
            order_type_enum = OrderType("limit")

            # Submit limit order to exchange
            order = self.order_manager.create_order(
                symbol=symbol,
                side=side_enum,
                order_type=order_type_enum,
                quantity=quantity,
                price=limit_price,
                **kwargs
            )
            await self.order_manager.submit_order(order)

            # Wait for fill (with timeout)
            timeout = kwargs.get("timeout", 60)
            filled = await self._wait_for_fill(order.client_order_id, timeout)

            if filled:
                return ExecutionResult(
                    success=True,
                    order_id=order_id,
                    filled_quantity=filled.filled_quantity,
                    avg_fill_price=filled.avg_fill_price or limit_price,
                    slippage_bps=Decimal("0"),  # Limit orders have no slippage
                    fees=filled.fees,
                    market_impact_bps=Decimal("0"),
                    execution_time_sec=0,
                    slices=[{
                        "quantity": str(filled.filled_quantity),
                        "price": str(filled.avg_fill_price),
                        "slippage_bps": "0",
                        "fees": str(filled.fees),
                        "timestamp": datetime.now(timezone.utc).isoformat()
                    }]
                )
            else:
                # Cancel if not filled
                await self.order_manager.cancel_order(order.client_order_id)
                return ExecutionResult(
                    success=False,
                    order_id=order_id,
                    filled_quantity=Decimal("0"),
                    avg_fill_price=Decimal("0"),
                    slippage_bps=Decimal("0"),
                    fees=Decimal("0"),
                    market_impact_bps=Decimal("0"),
                    execution_time_sec=0,
                    slices=[],
                    error="Limit order not filled"
                )
        else:
            # Paper trading - simulate limit fill
            if side == "buy" and market_state.ask <= limit_price:
                fill_price = min(market_state.ask, limit_price)
            elif side == "sell" and market_state.bid >= limit_price:
                fill_price = max(market_state.bid, limit_price)
            else:
                return ExecutionResult(
                    success=False,
                    order_id=order_id,
                    filled_quantity=Decimal("0"),
                    avg_fill_price=Decimal("0"),
                    slippage_bps=Decimal("0"),
                    fees=Decimal("0"),
                    market_impact_bps=Decimal("0"),
                    execution_time_sec=0,
                    slices=[],
                    error="Limit price not reached"
                )

            fees = quantity * fill_price * self.params.maker_fee_bps / Decimal("10000")

            return ExecutionResult(
                success=True,
                order_id=order_id,
                filled_quantity=quantity,
                avg_fill_price=fill_price,
                slippage_bps=Decimal("0"),
                fees=fees,
                market_impact_bps=Decimal("0"),
                execution_time_sec=0,
                slices=[{
                    "quantity": str(quantity),
                    "price": str(fill_price),
                    "slippage_bps": "0",
                    "fees": str(fees),
                    "timestamp": datetime.now(timezone.utc).isoformat()
                }]
            )

    async def _execute_twap(
        self,
        order_id: str,
        symbol: str,
        side: str,
        quantity: Decimal,
        market_state: MarketState,
        urgency: Optional[Decimal],
        **kwargs
    ) -> ExecutionResult:
        """Execute TWAP (Time-Weighted Average Price)."""
        horizon = kwargs.get("horizon", self.params.execution_horizon_sec)
        interval = kwargs.get("interval", self.params.slice_interval_sec)
        num_slices = max(1, horizon // interval)
        slice_size = quantity / num_slices

        slices = []
        total_filled = Decimal("0")
        total_cost = Decimal("0")
        total_fees = Decimal("0")

        for i in range(num_slices):
            # Get fresh market state
            market_state = await self._get_market_state(symbol)
            if not market_state:
                break

            # Execute slice as market order
            fill_result = await self._execute_single_slice(
                symbol, side, slice_size, market_state, urgency
            )

            if fill_result["filled"] > 0:
                total_filled += fill_result["filled"]
                total_cost += fill_result["filled"] * fill_result["price"]
                total_fees += fill_result["fees"]

                slices.append({
                    "quantity": str(fill_result["filled"]),
                    "price": str(fill_result["price"]),
                    "slippage_bps": str(fill_result["slippage_bps"]),
                    "fees": str(fill_result["fees"]),
                    "timestamp": fill_result["timestamp"].isoformat()
                })

                if self.on_slice_fill:
                    self.on_slice_fill(order_id, fill_result)

            # Wait for next slice (unless last)
            if i < num_slices - 1:
                await asyncio.sleep(interval)

        avg_price = total_cost / total_filled if total_filled > 0 else Decimal("0")
        total_slippage = self._calculate_total_slippage(slices, market_state, side)
        market_impact = self._estimate_market_impact(total_filled, market_state)

        return ExecutionResult(
            success=total_filled > 0,
            order_id=order_id,
            filled_quantity=total_filled,
            avg_fill_price=avg_price,
            slippage_bps=total_slippage,
            fees=total_fees,
            market_impact_bps=market_impact,
            execution_time_sec=0,
            slices=slices
        )

    async def _execute_vwap(
        self,
        order_id: str,
        symbol: str,
        side: str,
        quantity: Decimal,
        market_state: MarketState,
        urgency: Optional[Decimal],
        **kwargs
    ) -> ExecutionResult:
        """Execute VWAP (Volume-Weighted Average Price)."""
        # Get volume profile for the day
        volume_profile = await self._get_volume_profile(symbol)
        if not volume_profile:
            # Fall back to TWAP
            return await self._execute_twap(order_id, symbol, side, quantity, market_state, urgency, **kwargs)

        horizon = kwargs.get("horizon", self.params.execution_horizon_sec)
        interval = kwargs.get("interval", self.params.slice_interval_sec)
        num_slices = max(1, horizon // interval)

        slices = []
        total_filled = Decimal("0")
        total_cost = Decimal("0")
        total_fees = Decimal("0")

        for i in range(num_slices):
            # Get volume weight for this time slice
            weight = volume_profile[i % len(volume_profile)]
            slice_size = quantity * weight

            # Ensure minimum slice size
            min_slice = self.params.min_order_size / market_state.mid
            if slice_size < min_slice:
                slice_size = min_slice

            market_state = await self._get_market_state(symbol)
            if not market_state:
                break

            fill_result = await self._execute_single_slice(
                symbol, side, slice_size, market_state, urgency
            )

            if fill_result["filled"] > 0:
                total_filled += fill_result["filled"]
                total_cost += fill_result["filled"] * fill_result["price"]
                total_fees += fill_result["fees"]

                slices.append({
                    "quantity": str(fill_result["filled"]),
                    "price": str(fill_result["price"]),
                    "slippage_bps": str(fill_result["slippage_bps"]),
                    "fees": str(fill_result["fees"]),
                    "timestamp": fill_result["timestamp"].isoformat()
                })

                if self.on_slice_fill:
                    self.on_slice_fill(order_id, fill_result)

            if i < num_slices - 1:
                await asyncio.sleep(interval)

        avg_price = total_cost / total_filled if total_filled > 0 else Decimal("0")
        total_slippage = self._calculate_total_slippage(slices, market_state, side)
        market_impact = self._estimate_market_impact(total_filled, market_state)

        return ExecutionResult(
            success=total_filled > 0,
            order_id=order_id,
            filled_quantity=total_filled,
            avg_fill_price=avg_price,
            slippage_bps=total_slippage,
            fees=total_fees,
            market_impact_bps=market_impact,
            execution_time_sec=0,
            slices=slices
        )

    async def _execute_pov(
        self,
        order_id: str,
        symbol: str,
        side: str,
        quantity: Decimal,
        market_state: MarketState,
        urgency: Optional[Decimal],
        **kwargs
    ) -> ExecutionResult:
        """Execute POV (Percentage of Volume)."""
        target_rate = kwargs.get("participation_rate", self.params.max_participation_rate)

        slices = []
        total_filled = Decimal("0")
        total_cost = Decimal("0")
        total_fees = Decimal("0")
        remaining = quantity

        while remaining > 0:
            market_state = await self._get_market_state(symbol)
            if not market_state:
                break

            # Estimate volume per interval
            interval_volume = market_state.volume_24h / Decimal("86400") * Decimal(str(self.params.slice_interval_sec))
            slice_size = min(remaining, interval_volume * target_rate)

            # Minimum slice
            min_slice = self.params.min_order_size / market_state.mid
            if slice_size < min_slice:
                slice_size = min_slice

            fill_result = await self._execute_single_slice(
                symbol, side, slice_size, market_state, urgency
            )

            if fill_result["filled"] > 0:
                total_filled += fill_result["filled"]
                total_cost += fill_result["filled"] * fill_result["price"]
                total_fees += fill_result["fees"]
                remaining -= fill_result["filled"]

                slices.append({
                    "quantity": str(fill_result["filled"]),
                    "price": str(fill_result["price"]),
                    "slippage_bps": str(fill_result["slippage_bps"]),
                    "fees": str(fill_result["fees"]),
                    "timestamp": fill_result["timestamp"].isoformat()
                })

                if self.on_slice_fill:
                    self.on_slice_fill(order_id, fill_result)

            if remaining <= Decimal("0.001"):
                break

            await asyncio.sleep(self.params.slice_interval_sec)

        avg_price = total_cost / total_filled if total_filled > 0 else Decimal("0")
        total_slippage = self._calculate_total_slippage(slices, market_state, side)
        market_impact = self._estimate_market_impact(total_filled, market_state)

        return ExecutionResult(
            success=total_filled > 0,
            order_id=order_id,
            filled_quantity=total_filled,
            avg_fill_price=avg_price,
            slippage_bps=total_slippage,
            fees=total_fees,
            market_impact_bps=market_impact,
            execution_time_sec=0,
            slices=slices
        )

    async def _execute_adaptive(
        self,
        order_id: str,
        symbol: str,
        side: str,
        quantity: Decimal,
        market_state: MarketState,
        urgency: Optional[Decimal],
        **kwargs
    ) -> ExecutionResult:
        """Execute adaptive algorithm (mix of TWAP/POV based on conditions)."""
        # Determine urgency
        if urgency is None:
            urgency = self.params.urgency

        # High urgency -> more aggressive (POV with higher rate)
        # Low urgency -> more passive (TWAP with smaller slices)
        # FIX: target_rate undefined; use max_participation_rate from params instead
        if urgency > Decimal("0.7"):
            return await self._execute_pov(order_id, symbol, side, quantity, market_state, urgency,
                                         participation_rate=min(Decimal("0.2"), self.params.max_participation_rate * Decimal("2")), **kwargs)
        elif urgency > Decimal("0.3"):
            return await self._execute_pov(order_id, symbol, side, quantity, market_state, urgency, **kwargs)
        else:
            return await self._execute_twap(order_id, symbol, side, quantity, market_state, urgency, **kwargs)

    async def _execute_single_slice(
        self,
        symbol: str,
        side: str,
        quantity: Decimal,
        market_state: MarketState,
        urgency: Optional[Decimal]
    ) -> Dict:
        """Execute a single slice."""
        slippage = self._estimate_slippage(quantity, market_state, side)

        if side == "buy":
            fill_price = market_state.ask * (Decimal("1") + slippage / Decimal("10000"))
        else:
            fill_price = market_state.bid * (Decimal("1") - slippage / Decimal("10000"))

        if self.mode == ExecutionMode.LIVE and self.broker:
            return await self._execute_live_slice(symbol, side, quantity, fill_price)
        else:
            return await self._execute_paper_slice(symbol, side, quantity, fill_price, market_state)

    async def _execute_live_slice(
        self,
        symbol: str,
        side: str,
        quantity: Decimal,
        price: Decimal,
        leverage: int = 10,
        reduce_only: bool = False
    ) -> Dict:
        """Execute slice on live exchange."""
        # FIX: Convert string side/order_type to OrderSide/OrderType enums
        from skills.order_manager import OrderSide, OrderType
        side_enum = OrderSide(side) if side in ("buy", "sell") else OrderSide.BUY
        order_type_enum = OrderType("market")  # market is always valid for live slices

        order = self.order_manager.create_order(
            symbol=symbol,
            side=side_enum,
            order_type=order_type_enum,
            quantity=quantity,
            price=price,
            reduce_only=reduce_only,
            leverage=leverage
        )
        await self.order_manager.submit_order(order)

        # If the order was rejected (e.g. min-notional guard), do not wait for a fill.
        if order.status.value == "rejected":
            return {"filled": Decimal("0"), "price": Decimal("0"), "slippage_bps": Decimal("0"), "fees": Decimal("0"), "timestamp": datetime.now(timezone.utc)}

        # Wait for fill
        filled_order = await self._wait_for_fill(order.client_order_id, 30)

        if filled_order and filled_order.filled_quantity > 0:
            return {
                "filled": filled_order.filled_quantity,
                "price": filled_order.avg_fill_price or price,
                "slippage_bps": Decimal("0"),  # Calculated separately
                "fees": filled_order.fees,
                "timestamp": datetime.now(timezone.utc)
            }

        return {"filled": Decimal("0"), "price": Decimal("0"), "slippage_bps": Decimal("0"), "fees": Decimal("0"), "timestamp": datetime.now(timezone.utc)}

    async def _execute_paper_slice(
        self,
        symbol: str,
        side: str,
        quantity: Decimal,
        price: Decimal,
        market_state: MarketState
    ) -> Dict:
        """Simulate slice execution in paper trading."""
        # Simulate fill probability
        fill_prob = self.params.paper_fill_probability

        # Adjust for size relative to liquidity
        liquidity = min(market_state.bid_size, market_state.ask_size)
        if quantity > liquidity * Decimal("0.1"):
            fill_prob *= Decimal("0.5")

        if random.random() > float(fill_prob):
            return {"filled": Decimal("0"), "price": Decimal("0"), "slippage_bps": Decimal("0"), "fees": Decimal("0"), "timestamp": datetime.now(timezone.utc)}

        # Simulate partial fills
        fill_ratio = min(Decimal("1"), liquidity / quantity) if quantity > 0 else Decimal("1")
        fill_ratio = max(fill_ratio, Decimal("0.1"))  # At least 10%
        filled = quantity * fill_ratio

        # Add random slippage noise
        noise = Decimal(str(random.uniform(-0.5, 0.5)))  # +/- 0.5 bps
        actual_slippage = self._estimate_slippage(filled, market_state, side) + noise

        if side == "buy":
            actual_price = market_state.ask * (Decimal("1") + actual_slippage / Decimal("10000"))
        else:
            actual_price = market_state.bid * (Decimal("1") - actual_slippage / Decimal("10000"))

        fees = filled * actual_price * self.params.taker_fee_bps / Decimal("10000")

        # Simulate latency
        await asyncio.sleep(self.params.paper_latency_ms / 1000)

        return {
            "filled": filled,
            "price": actual_price,
            "slippage_bps": actual_slippage,
            "fees": fees,
            "timestamp": datetime.now(timezone.utc)
        }

    async def _wait_for_fill(self, client_order_id: str, timeout: int) -> Optional[Any]:
        """Wait for order fill.

        OrderManager.submit_order moves terminal orders (FILLED / REJECTED /
        CANCELLED) out of `orders` into `completed_orders`, so we must check
        both. For non-terminal orders (e.g. a resting partial / live LIMIT)
        we also poll the broker for the latest status.
        """
        from skills.order_manager import OrderStatus as LocalOrderStatus

        def _find_local():
            om = self.order_manager
            if om is None:
                return None
            order = om.get_order(client_order_id)
            if order is not None:
                return order
            for o in getattr(om, "completed_orders", []):
                if o.client_order_id == client_order_id:
                    return o
            return None

        start = datetime.now(timezone.utc)
        while (datetime.now(timezone.utc) - start).total_seconds() < timeout:
            order = _find_local()

            if order is not None and order.status == LocalOrderStatus.FILLED:
                return order

            if order is not None and order.status in (
                LocalOrderStatus.REJECTED,
                LocalOrderStatus.CANCELLED,
                LocalOrderStatus.EXPIRED,
            ):
                return None

            # Non-terminal: poll the broker and sync status if it changed.
            if order is not None and self.broker is not None:
                try:
                    if hasattr(self.broker, "get_order"):
                        broker_order = await self.broker.get_order(
                            order.exchange_order_id, symbol=getattr(order, "symbol", None)
                        )
                        if broker_order is not None:
                            bstatus = getattr(broker_order, "status", None)
                            if bstatus is not None:
                                try:
                                    new_status = LocalOrderStatus(str(bstatus.value).lower())
                                except Exception:
                                    new_status = None
                                if new_status is not None and new_status != order.status:
                                    order.status = new_status
                                    if new_status == LocalOrderStatus.FILLED:
                                        order.filled_quantity = Decimal(str(getattr(broker_order, "filled_quantity", order.filled_quantity)))
                                        afp = getattr(broker_order, "avg_fill_price", None)
                                        if afp:
                                            order.avg_fill_price = Decimal(str(afp))
                                        order.fees = Decimal(str(getattr(broker_order, "fees", order.fees)))
                                        return order
                                    if new_status in (
                                        LocalOrderStatus.REJECTED,
                                        LocalOrderStatus.CANCELLED,
                                        LocalOrderStatus.EXPIRED,
                                    ):
                                        return None
                except Exception:
                    pass  # keep polling locally; never raise out of the wait loop

            await asyncio.sleep(0.5)
        return None

    def _calculate_slice_size(
        self,
        remaining: Decimal,
        market_state: MarketState,
        urgency: Optional[Decimal]
    ) -> Decimal:
        """Calculate optimal slice size."""
        # Base on participation rate
        interval_volume = market_state.volume_24h / Decimal("86400") * Decimal(str(self.params.slice_interval_sec))
        max_slice = interval_volume * self.params.max_participation_rate

        # Adjust for urgency
        if urgency:
            max_slice *= (Decimal("1") + urgency)

        # Don't exceed remaining
        slice_size = min(remaining, max_slice)

        # Minimum slice
        min_slice = self.params.min_order_size / market_state.mid
        return max(slice_size, min_slice)

    def _estimate_slippage(
        self,
        quantity: Decimal,
        market_state: MarketState,
        side: str
    ) -> Decimal:
        """Estimate slippage in basis points."""
        notional = quantity * market_state.mid
        adv = market_state.volume_24h * market_state.mid  # Approximate ADV

        if self.params.slippage_model == SlippageModel.FIXED:
            return self.params.base_slippage_bps

        elif self.params.slippage_model == SlippageModel.LINEAR:
            # Linear in participation rate
            participation = notional / adv if adv > 0 else Decimal("0")
            return self.params.base_slippage_bps * (Decimal("1") + participation * Decimal("100"))

        elif self.params.slippage_model == SlippageModel.SQRT:
            # Square root model (Almgren-Chriss)
            participation = notional / adv if adv > 0 else Decimal("0")
            return self.params.base_slippage_bps * (Decimal("1") + participation.sqrt() * Decimal("10"))

        elif self.params.slippage_model == SlippageModel.VOLUME_WEIGHTED:
            # Volume-weighted based on order book depth
            depth = market_state.bid_size if side == "sell" else market_state.ask_size
            depth_notional = depth * market_state.mid
            if depth_notional > 0:
                return self.params.base_slippage_bps * (Decimal("1") + notional / depth_notional * Decimal("10"))
            return self.params.base_slippage_bps

        elif self.params.slippage_model == SlippageModel.ALMQUIST:
            # Almgren-Chriss model
            sigma = market_state.volatility / Decimal("100")  # Daily vol
            tau = Decimal(str(self.params.execution_horizon_sec)) / Decimal("86400")  # Horizon in days
            participation = notional / adv if adv > 0 else Decimal("0")

            # Temporary impact
            temp_impact = self.params.base_slippage_bps * participation * Decimal("100")
            # Permanent impact
            perm_impact = sigma * tau.sqrt() * participation.sqrt() * Decimal("10000")

            return temp_impact + perm_impact

        return self.params.base_slippage_bps

    def _estimate_market_impact(self, quantity: Decimal, market_state: MarketState) -> Decimal:
        """Estimate market impact in basis points."""
        notional = quantity * market_state.mid
        adv = market_state.volume_24h * market_state.mid

        if adv == 0:
            return Decimal("0")

        participation = notional / adv
        return min(participation * Decimal("10000"), self.params.max_market_impact_bps)

    def _calculate_total_slippage(self, slices: List[Dict], market_state: MarketState, side: str) -> Decimal:
        """Calculate total slippage from slices."""
        if not slices:
            return Decimal("0")

        total_qty = Decimal("0")
        weighted_slippage = Decimal("0")

        for s in slices:
            qty = Decimal(s["quantity"])
            slip = Decimal(s["slippage_bps"])
            total_qty += qty
            weighted_slippage += qty * slip

        return weighted_slippage / total_qty if total_qty > 0 else Decimal("0")

    async def _get_market_state(self, symbol: str) -> Optional[MarketState]:
        """Get current market state."""
        if self.market_data:
            return await self.market_data.get_market_state(symbol)

        if self.broker:
            try:
                ticker = await self.broker.get_ticker(symbol)
                orderbook = await self.broker.get_orderbook(symbol, limit=10)

                # Broker returns dataclasses; use attribute access, not dict .get()
                bid = ticker.bid if hasattr(ticker, 'bid') else Decimal(str(ticker.get("bid", "0")))
                ask = ticker.ask if hasattr(ticker, 'ask') else Decimal(str(ticker.get("ask", "0")))
                mid = (bid + ask) / 2
                spread = ask - bid

                bid_size = ticker.bid_size if hasattr(ticker, 'bid_size') else Decimal(str(orderbook.bids[0][1])) if orderbook.bids else Decimal("0")
                ask_size = ticker.ask_size if hasattr(ticker, 'ask_size') else Decimal(str(orderbook.asks[0][1])) if orderbook.asks else Decimal("0")

                return MarketState(
                    symbol=symbol,
                    bid=bid,
                    ask=ask,
                    mid=mid,
                    spread=spread,
                    bid_size=bid_size,
                    ask_size=ask_size,
                    volume_24h=ticker.volume_24h if hasattr(ticker, 'volume_24h') else Decimal("0"),
                    volatility=Decimal("0.05"),
                    timestamp=datetime.now(timezone.utc)
                )
            except Exception as e:
                logger.error(f"Failed to get market state: {e}")

        return None

    async def _get_volume_profile(self, symbol: str) -> Optional[List[Decimal]]:
        """Get intraday volume profile (normalized weights)."""
        # In production, fetch from market data
        # For now, return uniform profile
        return [Decimal("1") / 24] * 24  # Hourly buckets

    def get_execution_stats(self) -> Dict:
        """Get execution statistics."""
        if not self.execution_history:
            return {}

        total_filled = sum(r.filled_quantity for r in self.execution_history)
        total_slippage = sum(r.slippage_bps * r.filled_quantity for r in self.execution_history)
        total_fees = sum(r.fees for r in self.execution_history)
        total_impact = sum(r.market_impact_bps * r.filled_quantity for r in self.execution_history)

        avg_slippage = total_slippage / total_filled if total_filled > 0 else Decimal("0")
        avg_impact = total_impact / total_filled if total_filled > 0 else Decimal("0")

        success_rate = len([r for r in self.execution_history if r.success]) / len(self.execution_history)

        return {
            "total_executions": len(self.execution_history),
            "success_rate": float(success_rate),
            "total_filled": str(total_filled),
            "avg_slippage_bps": float(avg_slippage),
            "avg_market_impact_bps": float(avg_impact),
            "total_fees": str(total_fees),
            "by_mode": self.mode.value
        }

    def set_mode(self, mode: ExecutionMode):
        """Set execution mode."""
        self.mode = mode
        logger.info(f"Execution mode set to: {mode.value}")

    def update_params(self, **kwargs):
        """Update execution parameters."""
        for key, value in kwargs.items():
            if hasattr(self.params, key):
                setattr(self.params, key, value)
        logger.info(f"Execution params updated: {kwargs}")