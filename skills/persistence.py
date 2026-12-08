"""
Persistence Manager for Crypto Futures.
Handles state serialization, snapshots, and recovery.
"""
import logging
import asyncio
import json
import pickle
import os
import shutil
from typing import Dict, List, Optional, Any, Callable
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone, timedelta
from pathlib import Path
from enum import Enum
import gzip

logger = logging.getLogger(__name__)


class StorageBackend(Enum):
    """Storage backend types."""
    FILE = "file"
    REDIS = "redis"
    DATABASE = "database"
    S3 = "s3"


class SnapshotType(Enum):
    """Snapshot types."""
    FULL = "full"
    INCREMENTAL = "incremental"
    CHECKPOINT = "checkpoint"


@dataclass
class SnapshotMetadata:
    """Snapshot metadata."""
    snapshot_id: str
    snapshot_type: SnapshotType
    created_at: datetime
    engine_state: str  # Engine state at snapshot time
    components: List[str]
    size_bytes: int
    checksum: str
    tags: Dict = field(default_factory=dict)

    def to_dict(self) -> Dict:
        return {
            "snapshot_id": self.snapshot_id,
            "snapshot_type": self.snapshot_type.value,
            "created_at": self.created_at.isoformat(),
            "engine_state": self.engine_state,
            "components": self.components,
            "size_bytes": self.size_bytes,
            "checksum": self.checksum,
            "tags": self.tags
        }


class PersistenceManager:
    """
    Manages persistence of trading engine state.
    Supports multiple backends, compression, and incremental snapshots.
    """

    def __init__(self, config: Optional[Dict] = None):
        self.config = config or {}

        # Storage
        self.backend = StorageBackend(self.config.get("backend", "file"))
        self.storage_path = Path(self.config.get("storage_path", "data/snapshots"))
        self.storage_path.mkdir(parents=True, exist_ok=True)

        # Snapshot settings
        self.max_snapshots = self.config.get("max_snapshots", 100)
        self.compress = self.config.get("compress", True)
        self.auto_snapshot_interval = self.config.get("auto_snapshot_interval_sec", 300)

        # State
        self._snapshots: List[SnapshotMetadata] = []
        self._component_serializers: Dict[str, Callable] = {}
        self._component_deserializers: Dict[str, Callable] = {}
        self._last_snapshot_time: Optional[datetime] = None
        self._running = False
        self._auto_snapshot_task: Optional[asyncio.Task] = None

        # Callbacks
        self.on_snapshot_created: Optional[Callable] = None
        self.on_snapshot_restored: Optional[Callable] = None
        self.on_restore_failed: Optional[Callable] = None

    def register_component(
        self,
        name: str,
        serializer: Callable,
        deserializer: Callable
    ):
        """Register component serializer/deserializer."""
        self._component_serializers[name] = serializer
        self._component_deserializers[name] = deserializer
        logger.info(f"Registered persistence component: {name}")

    async def start(self):
        """Start persistence manager."""
        self._running = True

        # Load snapshot index
        await self._load_index()

        # Start auto-snapshot
        if self.auto_snapshot_interval > 0:
            self._auto_snapshot_task = asyncio.create_task(self._auto_snapshot_loop())

        logger.info("Persistence manager started")

    async def stop(self):
        """Stop persistence manager."""
        self._running = False

        if self._auto_snapshot_task:
            self._auto_snapshot_task.cancel()
            try:
                await self._auto_snapshot_task
            except asyncio.CancelledError:
                pass

        # Final snapshot
        await self.create_snapshot(SnapshotType.CHECKPOINT, tags={"reason": "shutdown"})

        logger.info("Persistence manager stopped")


def init_persistence(config: Dict = None) -> PersistenceManager:
    """Initialize a persistence manager from config (backward-compatible factory)."""
    return PersistenceManager(config or {})

    async def create_snapshot(
        self,
        snapshot_type: SnapshotType = SnapshotType.FULL,
        engine_state: str = "unknown",
        components: Optional[List[str]] = None,
        tags: Dict = None
    ) -> Optional[SnapshotMetadata]:
        """Create a snapshot of registered components."""
        snapshot_id = f"snapshot_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{snapshot_type.value}"

        # Determine components to snapshot
        if components is None:
            components = list(self._component_serializers.keys())

        # Serialize components
        snapshot_data = {
            "metadata": {
                "snapshot_id": snapshot_id,
                "snapshot_type": snapshot_type.value,
                "created_at": datetime.now(timezone.utc).isoformat(),
                "engine_state": engine_state,
                "components": components,
                "tags": tags or {}
            },
            "components": {}
        }

        for comp_name in components:
            if comp_name in self._component_serializers:
                try:
                    data = self._component_serializers[comp_name]()
                    snapshot_data["components"][comp_name] = data
                except Exception as e:
                    logger.error(f"Failed to serialize component {comp_name}: {e}")

        # Save snapshot
        filepath = await self._save_snapshot(snapshot_id, snapshot_data)

        if not filepath:
            return None

        # Calculate metadata
        size_bytes = filepath.stat().st_size
        checksum = self._calculate_checksum(filepath)

        metadata = SnapshotMetadata(
            snapshot_id=snapshot_id,
            snapshot_type=snapshot_type,
            created_at=datetime.now(timezone.utc),
            engine_state=engine_state,
            components=components,
            size_bytes=size_bytes,
            checksum=checksum,
            tags=tags or {}
        )

        # Update index
        self._snapshots.append(metadata)
        await self._save_index()

        # Cleanup old snapshots
        await self._cleanup_old_snapshots()

        self._last_snapshot_time = datetime.now(timezone.utc)

        if self.on_snapshot_created:
            await self.on_snapshot_created(metadata)

        logger.info(f"Created snapshot: {snapshot_id} ({size_bytes} bytes)")
        return metadata

    async def restore_snapshot(
        self,
        snapshot_id: str,
        components: Optional[List[str]] = None
    ) -> bool:
        """Restore from a snapshot."""
        # Find snapshot
        snapshot_meta = next((s for s in self._snapshots if s.snapshot_id == snapshot_id), None)
        if not snapshot_meta:
            logger.error(f"Snapshot not found: {snapshot_id}")
            if self.on_restore_failed:
                await self.on_restore_failed(snapshot_id, "Snapshot not found")
            return False

        # Load snapshot data
        snapshot_data = await self._load_snapshot(snapshot_id)
        if not snapshot_data:
            logger.error(f"Failed to load snapshot data: {snapshot_id}")
            if self.on_restore_failed:
                await self.on_restore_failed(snapshot_id, "Failed to load snapshot data")
            return False

        # Verify checksum
        filepath = self.storage_path / f"{snapshot_id}.json"
        if self.compress:
            filepath = self.storage_path / f"{snapshot_id}.json.gz"

        if self._calculate_checksum(filepath) != snapshot_meta.checksum:
            logger.error(f"Checksum mismatch for snapshot: {snapshot_id}")
            if self.on_restore_failed:
                await self.on_restore_failed(snapshot_id, "Checksum mismatch")
            return False

        # Deserialize components
        comp_data = snapshot_data.get("components", {})
        restore_components = components or snapshot_meta.components

        for comp_name in restore_components:
            if comp_name in comp_data and comp_name in self._component_deserializers:
                try:
                    self._component_deserializers[comp_name](comp_data[comp_name])
                except Exception as e:
                    logger.error(f"Failed to deserialize component {comp_name}: {e}")

        if self.on_snapshot_restored:
            await self.on_snapshot_restored(snapshot_meta)

        logger.info(f"Restored snapshot: {snapshot_id}")
        return True

    async def restore_latest(
        self,
        snapshot_type: Optional[SnapshotType] = None,
        components: Optional[List[str]] = None
    ) -> bool:
        """Restore from the latest snapshot."""
        candidates = self._snapshots

        if snapshot_type:
            candidates = [s for s in candidates if s.snapshot_type == snapshot_type]

        if not candidates:
            logger.warning("No snapshots available for restore")
            return False

        latest = max(candidates, key=lambda s: s.created_at)
        return await self.restore_snapshot(latest.snapshot_id, components)

    def list_snapshots(
        self,
        snapshot_type: Optional[SnapshotType] = None,
        limit: int = 50
    ) -> List[SnapshotMetadata]:
        """List available snapshots."""
        snapshots = self._snapshots

        if snapshot_type:
            snapshots = [s for s in snapshots if s.snapshot_type == snapshot_type]

        # Sort by creation time, newest first
        snapshots = sorted(snapshots, key=lambda s: s.created_at, reverse=True)

        return snapshots[:limit]

    def get_snapshot(self, snapshot_id: str) -> Optional[SnapshotMetadata]:
        """Get snapshot metadata."""
        return next((s for s in self._snapshots if s.snapshot_id == snapshot_id), None)

    def delete_snapshot(self, snapshot_id: str) -> bool:
        """Delete a snapshot."""
        snapshot = self.get_snapshot(snapshot_id)
        if not snapshot:
            return False

        # Delete file
        filepath = self.storage_path / f"{snapshot_id}.json"
        if self.compress:
            filepath = self.storage_path / f"{snapshot_id}.json.gz"

        if filepath.exists():
            filepath.unlink()

        # Remove from index
        self._snapshots = [s for s in self._snapshots if s.snapshot_id != snapshot_id]

        # Save index
        asyncio.create_task(self._save_index())

        logger.info(f"Deleted snapshot: {snapshot_id}")
        return True

    async def _save_snapshot(self, snapshot_id: str, data: Dict) -> Optional[Path]:
        """Save snapshot to storage."""
        try:
            if self.backend == StorageBackend.FILE:
                filepath = self.storage_path / f"{snapshot_id}.json"

                if self.compress:
                    filepath = self.storage_path / f"{snapshot_id}.json.gz"
                    with gzip.open(filepath, 'wt', encoding='utf-8') as f:
                        json.dump(data, f, default=str)
                else:
                    with open(filepath, 'w') as f:
                        json.dump(data, f, default=str)

                return filepath

            # Other backends would be implemented here
            logger.warning(f"Backend {self.backend} not fully implemented")
            return None

        except Exception as e:
            logger.error(f"Failed to save snapshot: {e}")
            return None

    async def _load_snapshot(self, snapshot_id: str) -> Optional[Dict]:
        """Load snapshot from storage."""
        try:
            if self.backend == StorageBackend.FILE:
                filepath = self.storage_path / f"{snapshot_id}.json"
                if self.compress:
                    filepath = self.storage_path / f"{snapshot_id}.json.gz"

                if not filepath.exists():
                    return None

                if self.compress:
                    with gzip.open(filepath, 'rt', encoding='utf-8') as f:
                        return json.load(f)
                else:
                    with open(filepath, 'r') as f:
                        return json.load(f)

            return None

        except Exception as e:
            logger.error(f"Failed to load snapshot: {e}")
            return None

    async def _load_index(self):
        """Load snapshot index."""
        index_file = self.storage_path / "snapshot_index.json"

        if index_file.exists():
            try:
                with open(index_file, 'r') as f:
                    data = json.load(f)

                self._snapshots = [
                    SnapshotMetadata(
                        snapshot_id=s["snapshot_id"],
                        snapshot_type=SnapshotType(s["snapshot_type"]),
                        created_at=datetime.fromisoformat(s["created_at"]),
                        engine_state=s["engine_state"],
                        components=s["components"],
                        size_bytes=s["size_bytes"],
                        checksum=s["checksum"],
                        tags=s.get("tags", {})
                    )
                    for s in data.get("snapshots", [])
                ]

                logger.info(f"Loaded {len(self._snapshots)} snapshots from index")
            except Exception as e:
                logger.error(f"Failed to load snapshot index: {e}")

    async def _save_index(self):
        """Save snapshot index."""
        index_file = self.storage_path / "snapshot_index.json"

        try:
            data = {
                "updated_at": datetime.now(timezone.utc).isoformat(),
                "snapshots": [s.to_dict() for s in self._snapshots]
            }

            with open(index_file, 'w') as f:
                json.dump(data, f, default=str, indent=2)
        except Exception as e:
            logger.error(f"Failed to save snapshot index: {e}")

    def _calculate_checksum(self, filepath: Path) -> str:
        """Calculate SHA256 checksum of file."""
        import hashlib

        sha256 = hashlib.sha256()
        with open(filepath, 'rb') as f:
            for chunk in iter(lambda: f.read(8192), b''):
                sha256.update(chunk)
        return sha256.hexdigest()

    async def _cleanup_old_snapshots(self):
        """Remove old snapshots beyond max limit."""
        if len(self._snapshots) <= self.max_snapshots:
            return

        # Sort by creation time
        sorted_snapshots = sorted(self._snapshots, key=lambda s: s.created_at)

        # Keep only the newest max_snapshots
        to_delete = sorted_snapshots[:-self.max_snapshots]

        for snapshot in to_delete:
            self.delete_snapshot(snapshot.snapshot_id)

        logger.info(f"Cleaned up {len(to_delete)} old snapshots")

    async def _auto_snapshot_loop(self):
        """Auto-snapshot loop."""
        while self._running:
            try:
                await asyncio.sleep(self.auto_snapshot_interval)

                if not self._running:
                    break

                # Check if enough time passed since last snapshot
                if self._last_snapshot_time:
                    elapsed = (datetime.now(timezone.utc) - self._last_snapshot_time).total_seconds()
                    if elapsed < self.auto_snapshot_interval:
                        continue

                await self.create_snapshot(SnapshotType.INCREMENTAL, tags={"auto": True})

            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Auto-snapshot error: {e}")

    def export_snapshot(self, snapshot_id: str, export_path: Path) -> bool:
        """Export snapshot to external location."""
        snapshot = self.get_snapshot(snapshot_id)
        if not snapshot:
            return False

        data = asyncio.run(self._load_snapshot(snapshot_id))
        if not data:
            return False

        try:
            export_path.parent.mkdir(parents=True, exist_ok=True)

            with open(export_path, 'w') as f:
                json.dump(data, f, default=str, indent=2)

            return True
        except Exception as e:
            logger.error(f"Failed to export snapshot: {e}")
            return False

    def import_snapshot(self, import_path: Path, snapshot_id: str = None) -> Optional[str]:
        """Import snapshot from external location."""
        try:
            with open(import_path, 'r') as f:
                data = json.load(f)

            if snapshot_id is None:
                snapshot_id = data["metadata"]["snapshot_id"]

            # Save to storage
            filepath = asyncio.run(self._save_snapshot(snapshot_id, data))

            if filepath:
                size_bytes = filepath.stat().st_size
                checksum = self._calculate_checksum(filepath)

                metadata = SnapshotMetadata(
                    snapshot_id=snapshot_id,
                    snapshot_type=SnapshotType(data["metadata"]["snapshot_type"]),
                    created_at=datetime.fromisoformat(data["metadata"]["created_at"]),
                    engine_state=data["metadata"]["engine_state"],
                    components=data["metadata"]["components"],
                    size_bytes=size_bytes,
                    checksum=checksum,
                    tags=data["metadata"].get("tags", {})
                )

                self._snapshots.append(metadata)
                asyncio.run(self._save_index())

                return snapshot_id

        except Exception as e:
            logger.error(f"Failed to import snapshot: {e}")

        return None

    def get_storage_stats(self) -> Dict:
        """Get storage statistics."""
        total_size = sum(s.size_bytes for s in self._snapshots)

        by_type = {}
        for s in self._snapshots:
            t = s.snapshot_type.value
            by_type[t] = by_type.get(t, 0) + 1

        return {
            "total_snapshots": len(self._snapshots),
            "total_size_bytes": total_size,
            "total_size_mb": round(total_size / 1024 / 1024, 2),
            "by_type": by_type,
            "storage_path": str(self.storage_path),
            "backend": self.backend.value,
            "last_snapshot": self._last_snapshot_time.isoformat() if self._last_snapshot_time else None
        }


# Convenience serializers for common components

def create_position_serializer(position_manager) -> Callable:
    """Create serializer for position manager."""
    return lambda: position_manager.to_dict()


def create_position_deserializer(position_manager_class, config) -> Callable:
    """Create deserializer for position manager."""
    def deserialize(data):
        pm = position_manager_class.from_dict(data, config)
        # Would need to replace the actual instance
        return pm
    return deserialize


def create_portfolio_serializer(portfolio_manager) -> Callable:
    """Create serializer for portfolio manager."""
    return lambda: portfolio_manager.to_dict()


def create_order_serializer(order_manager) -> Callable:
    """Create serializer for order manager."""
    return lambda: order_manager.to_dict()


def create_engine_serializer(engine) -> Callable:
    """Create serializer for engine state."""
    return lambda: engine.get_status()


# State checkpoint for quick recovery

class StateCheckpoint:
    """Lightweight checkpoint for fast recovery."""

    def __init__(self, persistence: PersistenceManager):
        self.persistence = persistence
        self.checkpoint_data: Dict = {}

    def update(self, key: str, value: Any):
        """Update checkpoint data."""
        self.checkpoint_data[key] = {
            "value": value,
            "timestamp": datetime.now(timezone.utc).isoformat()
        }

    def get(self, key: str, default: Any = None) -> Any:
        """Get checkpoint value."""
        if key in self.checkpoint_data:
            return self.checkpoint_data[key]["value"]
        return default

    async def save(self):
        """Save checkpoint."""
        await self.persistence.create_snapshot(
            SnapshotType.CHECKPOINT,
            tags={"checkpoint": True},
            components=["checkpoint"]
        )
        # Store checkpoint data separately for fast access
        checkpoint_file = self.persistence.storage_path / "latest_checkpoint.json"
        with open(checkpoint_file, 'w') as f:
            json.dump(self.checkpoint_data, f, default=str)

    async def load(self):
        """Load latest checkpoint."""
        checkpoint_file = self.persistence.storage_path / "latest_checkpoint.json"

        if checkpoint_file.exists():
            with open(checkpoint_file, 'r') as f:
                self.checkpoint_data = json.load(f)
            return True
        return False