"""
Data layer for Binance USDT-M futures.
Provides unified access to klines, funding rates, open interest, and symbol metadata.
"""
from .binance import BinanceClient
from .symbols import SymbolUniverse
from .cache import DataCache
from .regime import RegimeDetector

__all__ = ["BinanceClient", "SymbolUniverse", "DataCache", "RegimeDetector"]