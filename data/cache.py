"""
Caching layer for market data with TTL support.
Supports both in-memory and file-based (Redis-compatible) caching.
"""
import json
import time
import logging
import pickle
from typing import Any, Optional, Dict, Callable
from pathlib import Path
from threading import Lock
from functools import wraps
import pandas as pd

logger = logging.getLogger(__name__)


class DataCache:
    """
    Multi-level cache with TTL support.
    Level 1: In-memory (fast, process-local)
    Level 2: File-based (persistent, survives restarts)
    """

    def __init__(
        self,
        cache_dir: str = "trader/cache",
        default_ttl: int = 300,
        max_memory_items: int = 1000
    ):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.default_ttl = default_ttl
        self.max_memory_items = max_memory_items

        self._memory: Dict[str, tuple] = {}  # key -> (value, expiry)
        self._lock = Lock()
        self._hits = 0
        self._misses = 0

    def _make_key(self, namespace: str, key: str) -> str:
        """Create namespaced cache key."""
        return f"{namespace}:{key}"

    def _is_expired(self, expiry: float) -> bool:
        """Check if cache entry is expired."""
        return time.time() > expiry

    def _evict_if_needed(self):
        """Evict oldest entries if memory cache is full."""
        if len(self._memory) >= self.max_memory_items:
            # Remove expired entries first
            now = time.time()
            expired = [k for k, (_, exp) in self._memory.items() if exp < now]
            for k in expired:
                del self._memory[k]

            # If still full, remove oldest
            if len(self._memory) >= self.max_memory_items:
                oldest = min(self._memory.items(), key=lambda x: x[1][1])
                del self._memory[oldest[0]]

    def get(self, namespace: str, key: str, default: Any = None) -> Any:
        """Get value from cache."""
        full_key = self._make_key(namespace, key)

        with self._lock:
            # Check memory cache
            if full_key in self._memory:
                value, expiry = self._memory[full_key]
                if not self._is_expired(expiry):
                    self._hits += 1
                    return value
                else:
                    del self._memory[full_key]

            # Check file cache
            file_path = self.cache_dir / f"{full_key.replace(':', '_')}.cache"
            if file_path.exists():
                try:
                    with open(file_path, "rb") as f:
                        data = pickle.load(f)
                    if not self._is_expired(data["expiry"]):
                        value = data["value"]
                        # Promote to memory cache
                        self._memory[full_key] = (value, data["expiry"])
                        self._hits += 1
                        return value
                    else:
                        file_path.unlink()
                except Exception as e:
                    logger.debug(f"Cache read error: {e}")

        self._misses += 1
        return default

    def set(
        self,
        namespace: str,
        key: str,
        value: Any,
        ttl: Optional[int] = None
    ):
        """Set value in cache."""
        ttl = ttl or self.default_ttl
        expiry = time.time() + ttl
        full_key = self._make_key(namespace, key)

        with self._lock:
            self._evict_if_needed()
            self._memory[full_key] = (value, expiry)

            # Write to file cache
            file_path = self.cache_dir / f"{full_key.replace(':', '_')}.cache"
            try:
                with open(file_path, "wb") as f:
                    pickle.dump({"value": value, "expiry": expiry}, f)
            except Exception as e:
                logger.debug(f"Cache write error: {e}")

    def delete(self, namespace: str, key: str):
        """Delete value from cache."""
        full_key = self._make_key(namespace, key)

        with self._lock:
            self._memory.pop(full_key, None)

            file_path = self.cache_dir / f"{full_key.replace(':', '_')}.cache"
            if file_path.exists():
                file_path.unlink()

    def clear_namespace(self, namespace: str):
        """Clear all keys in a namespace."""
        with self._lock:
            keys_to_delete = [k for k in self._memory if k.startswith(f"{namespace}:")]
            for k in keys_to_delete:
                del self._memory[k]

            for file_path in self.cache_dir.glob(f"{namespace}_*.cache"):
                file_path.unlink()

    def clear_all(self):
        """Clear entire cache."""
        with self._lock:
            self._memory.clear()
            for file_path in self.cache_dir.glob("*.cache"):
                file_path.unlink()

    def get_stats(self) -> Dict:
        """Get cache statistics."""
        total = self._hits + self._misses
        hit_rate = self._hits / total if total > 0 else 0
        return {
            "hits": self._hits,
            "misses": self._misses,
            "hit_rate": hit_rate,
            "memory_items": len(self._memory),
            "file_items": len(list(self.cache_dir.glob("*.cache")))
        }

    def cached(self, namespace: str, ttl: Optional[int] = None):
        """
        Decorator for caching function results.

        Usage:
            @cache.cached("klines", ttl=300)
            def fetch_klines(symbol, interval):
                ...
        """
        def decorator(func: Callable) -> Callable:
            @wraps(func)
            def wrapper(*args, **kwargs):
                # Create cache key from function args
                key_parts = [func.__name__]
                key_parts.extend(str(a) for a in args)
                key_parts.extend(f"{k}={v}" for k, v in sorted(kwargs.items()))
                cache_key = "|".join(key_parts)

                # Try cache
                cached = self.get(namespace, cache_key)
                if cached is not None:
                    return cached

                # Call function
                result = func(*args, **kwargs)

                # Cache result
                self.set(namespace, cache_key, result, ttl)

                return result
            return wrapper
        return decorator


class DataFrameCache(DataCache):
    """Specialized cache for pandas DataFrames with compression."""

    def set_df(self, namespace: str, key: str, df: pd.DataFrame, ttl: Optional[int] = None):
        """Store DataFrame efficiently."""
        # Convert to compressed JSON for file storage
        json_str = df.to_json(orient="split", date_format="iso", compression="gzip")
        self.set(namespace, key, json_str, ttl)

    def get_df(self, namespace: str, key: str) -> Optional[pd.DataFrame]:
        """Retrieve DataFrame from cache."""
        json_str = self.get(namespace, key)
        if json_str is None:
            return None
        try:
            return pd.read_json(json_str, orient="split")
        except Exception:
            return None


# Global cache instance
_default_cache: Optional[DataCache] = None


def get_cache(config: Optional[Dict] = None) -> DataCache:
    """Get or create global cache instance."""
    global _default_cache
    if _default_cache is None:
        cache_dir = "trader/cache"
        default_ttl = 300
        if config:
            cache_dir = config.get("data", {}).get("cache_dir", cache_dir)
            default_ttl = config.get("data", {}).get("cache_ttl_seconds", 300)
        _default_cache = DataCache(cache_dir, default_ttl)
    return _default_cache