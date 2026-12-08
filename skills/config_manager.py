"""
Configuration Manager for Crypto Futures.
Handles loading, validation, and management of configuration files.
"""
import os
import json
import yaml
from typing import Dict, Any, Optional, List, Union
from pathlib import Path
from dataclasses import dataclass, field, asdict
from datetime import datetime
import copy

# Try to import Pydantic for validation
try:
    from pydantic import BaseModel, Field, validator
    PYDANTIC_AVAILABLE = True
except ImportError:
    PYDANTIC_AVAILABLE = False


@dataclass
class ConfigSource:
    """Configuration source info."""
    path: str
    format: str  # json, yaml, env
    loaded_at: datetime
    priority: int  # Higher = overrides lower


class ConfigManager:
    """
    Central configuration manager.
    Loads from multiple sources with priority: defaults < file < env < runtime
    """

    def __init__(self, config_dir: str = "config"):
        self.config_dir = Path(config_dir)
        self.config_dir.mkdir(parents=True, exist_ok=True)

        self._config: Dict[str, Any] = {}
        self._sources: List[ConfigSource] = []
        self._defaults: Dict[str, Any] = {}
        self._schema: Optional[Dict] = None
        self._validators: Dict[str, callable] = {}
        self._watchers: List[callable] = []
        self._frozen = False

    def set_defaults(self, defaults: Dict[str, Any]):
        """Set default configuration values."""
        self._defaults = copy.deepcopy(defaults)
        self._merge_config(self._defaults, priority=0)

    def load_file(self, filepath: Union[str, Path], priority: int = 10) -> bool:
        """Load configuration from file."""
        path = Path(filepath)
        if not path.exists():
            # Try relative to config_dir
            path = self.config_dir / filepath
            if not path.exists():
                return False

        try:
            if path.suffix in ('.yaml', '.yml'):
                with open(path, 'r') as f:
                    config = yaml.safe_load(f) or {}
                fmt = 'yaml'
            elif path.suffix == '.json':
                with open(path, 'r') as f:
                    config = json.load(f)
                fmt = 'json'
            else:
                raise ValueError(f"Unsupported config format: {path.suffix}")

            self._merge_config(config, priority=priority)
            self._sources.append(ConfigSource(
                path=str(path),
                format=fmt,
                loaded_at=datetime.now(),
                priority=priority
            ))

            return True
        except Exception as e:
            print(f"Error loading config from {path}: {e}")
            return False

    def load_env(self, prefix: str = "BOT_", priority: int = 20) -> int:
        """Load configuration from environment variables."""
        count = 0
        env_config = {}

        for key, value in os.environ.items():
            if key.startswith(prefix):
                # Convert env var to nested config
                # e.g., BOT_RISK_MAX_POSITION_PCT -> risk.max_position_pct
                config_key = key[len(prefix):].lower()
                parts = config_key.split('_')

                # Try to parse value
                parsed_value = self._parse_env_value(value)

                # Set nested value
                self._set_nested(env_config, parts, parsed_value)
                count += 1

        if env_config:
            self._merge_config(env_config, priority=priority)
            self._sources.append(ConfigSource(
                path="environment",
                format="env",
                loaded_at=datetime.now(),
                priority=priority
            ))

        return count

    def _parse_env_value(self, value: str) -> Any:
        """Parse environment variable value."""
        # Try JSON first
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            pass

        # Try boolean
        if value.lower() in ('true', 'false'):
            return value.lower() == 'true'

        # Try number
        try:
            if '.' in value:
                return float(value)
            return int(value)
        except ValueError:
            pass

        # Return as string
        return value

    def _set_nested(self, d: Dict, parts: List[str], value: Any):
        """Set nested dictionary value."""
        for part in parts[:-1]:
            d = d.setdefault(part, {})
        d[parts[-1]] = value

    def _merge_config(self, config: Dict, priority: int):
        """Merge configuration with priority."""
        # Simple deep merge - higher priority overrides
        def deep_merge(base: Dict, override: Dict) -> Dict:
            result = copy.deepcopy(base)
            for key, value in override.items():
                if key in result and isinstance(result[key], dict) and isinstance(value, dict):
                    result[key] = deep_merge(result[key], value)
                else:
                    result[key] = copy.deepcopy(value)
            return result

        self._config = deep_merge(self._config, config)

    def get(self, key: str, default: Any = None) -> Any:
        """Get configuration value by dot-notation key."""
        parts = key.split('.')
        value = self._config

        for part in parts:
            if isinstance(value, dict) and part in value:
                value = value[part]
            else:
                return default

        return value

    def set(self, key: str, value: Any, persist: bool = False):
        """Set configuration value."""
        if self._frozen:
            raise RuntimeError("Configuration is frozen")

        parts = key.split('.')
        d = self._config

        for part in parts[:-1]:
            if part not in d:
                d[part] = {}
            d = d[part]

        d[parts[-1]] = value

        # Notify watchers
        for watcher in self._watchers:
            try:
                watcher(key, value)
            except Exception as e:
                print(f"Config watcher error: {e}")

        # Persist if requested
        if persist:
            self.save_to_file("runtime.yaml")

    def update(self, config: Dict, persist: bool = False):
        """Update multiple configuration values."""
        self._merge_config(config, priority=30)  # Runtime priority

        if persist:
            self.save_to_file("runtime.yaml")

    def all(self) -> Dict[str, Any]:
        """Get all configuration."""
        return copy.deepcopy(self._config)

    def get_all(self) -> Dict[str, Any]:
        """Get all configuration (backward-compatible alias for all())."""
        return self.all()

    def get_section(self, section: str) -> Dict[str, Any]:
        """Get configuration section."""
        return copy.deepcopy(self._config.get(section, {}))

    def validate(self, schema: Dict = None) -> List[str]:
        """Validate configuration against schema."""
        errors = []
        schema = schema or self._schema

        if not schema:
            return errors

        if PYDANTIC_AVAILABLE:
            # Use Pydantic for validation
            try:
                model = self._create_pydantic_model(schema)
                model(**self._config)
            except Exception as e:
                errors.append(str(e))
        else:
            # Basic validation
            errors = self._basic_validate(self._config, schema)

        return errors

    def _basic_validate(self, config: Dict, schema: Dict, path: str = "") -> List[str]:
        """Basic schema validation."""
        errors = []

        for key, rules in schema.items():
            full_path = f"{path}.{key}" if path else key

            if rules.get("required", False) and key not in config:
                errors.append(f"Required key missing: {full_path}")
                continue

            if key in config:
                value = config[key]
                expected_type = rules.get("type")

                if expected_type and not isinstance(value, expected_type):
                    errors.append(f"Type mismatch for {full_path}: expected {expected_type}, got {type(value)}")

                # Validate nested
                if "schema" in rules and isinstance(value, dict):
                    errors.extend(self._basic_validate(value, rules["schema"], full_path))

                # Validate enum
                if "enum" in rules and value not in rules["enum"]:
                    errors.append(f"Invalid value for {full_path}: {value} not in {rules['enum']}")

                # Validate range
                if "min" in rules and value < rules["min"]:
                    errors.append(f"Value too small for {full_path}: {value} < {rules['min']}")
                if "max" in rules and value > rules["max"]:
                    errors.append(f"Value too large for {full_path}: {value} > {rules['max']}")

        return errors

    def _create_pydantic_model(self, schema: Dict):
        """Create Pydantic model from schema."""
        fields = {}

        for key, rules in schema.items():
            field_type = rules.get("type", Any)
            default = rules.get("default", ...)
            field_info = Field(default=default)

            if "enum" in rules:
                field_info = Field(default=default, enum=rules["enum"])
            if "min" in rules:
                field_info = Field(default=default, ge=rules["min"])
            if "max" in rules:
                field_info = Field(default=default, le=rules["max"])

            fields[key] = (field_type, field_info)

        return type('ConfigModel', (BaseModel,), {'__annotations__': fields})

    def set_schema(self, schema: Dict):
        """Set validation schema."""
        self._schema = schema

    def add_validator(self, key: str, validator: callable):
        """Add custom validator for a key."""
        self._validators[key] = validator

    def add_watcher(self, watcher: callable):
        """Add configuration change watcher."""
        self._watchers.append(watcher)

    def freeze(self):
        """Freeze configuration (prevent further changes)."""
        self._frozen = True

    def save_to_file(self, filepath: Union[str, Path], format: str = "yaml"):
        """Save current configuration to file."""
        path = Path(filepath)
        if not path.is_absolute():
            path = self.config_dir / filepath

        path.parent.mkdir(parents=True, exist_ok=True)

        try:
            if format == "yaml" or path.suffix in ('.yaml', '.yml'):
                with open(path, 'w') as f:
                    yaml.dump(self._config, f, default_flow_style=False, sort_keys=True)
            elif format == "json" or path.suffix == '.json':
                with open(path, 'w') as f:
                    json.dump(self._config, f, indent=2, default=str)
            else:
                raise ValueError(f"Unsupported format: {format}")

            return True
        except Exception as e:
            print(f"Error saving config to {path}: {e}")
            return False

    def load_strategy_config(self, strategy_name: str) -> Dict:
        """Load strategy-specific configuration."""
        # Try strategy-specific file first
        strategy_file = self.config_dir / "strategies" / f"{strategy_name}.yaml"
        if strategy_file.exists():
            self.load_file(strategy_file, priority=15)

        # Return strategy section
        return self.get_section(f"strategies.{strategy_name}") or {}

    def get_sources(self) -> List[ConfigSource]:
        """Get loaded configuration sources."""
        return self._sources.copy()

    def diff(self, other: "ConfigManager") -> Dict:
        """Compare with another config manager."""
        def dict_diff(d1: Dict, d2: Dict, path: str = "") -> Dict:
            diff = {}
            all_keys = set(d1.keys()) | set(d2.keys())

            for key in all_keys:
                full_path = f"{path}.{key}" if path else key
                v1 = d1.get(key)
                v2 = d2.get(key)

                if v1 != v2:
                    if isinstance(v1, dict) and isinstance(v2, dict):
                        nested = dict_diff(v1, v2, full_path)
                        if nested:
                            diff[key] = nested
                    else:
                        diff[key] = {"old": v1, "new": v2}

            return diff

        return dict_diff(self._config, other._config)


# Global config manager instance
_config_manager: Optional[ConfigManager] = None


def get_config_manager(config_dir: str = "config") -> ConfigManager:
    """Get global config manager instance."""
    global _config_manager
    if _config_manager is None:
        _config_manager = ConfigManager(config_dir)
    return _config_manager


# Backward-compatibility alias
get_config = get_config_manager


def init_config(config_dir: str = "config", defaults: Dict = None,
                config_files: List[str] = None, env_prefix: str = "BOT_") -> ConfigManager:
    """Initialize global configuration."""
    global _config_manager
    _config_manager = ConfigManager(config_dir)

    if defaults:
        _config_manager.set_defaults(defaults)

    # Load config files in order
    if config_files:
        for f in config_files:
            _config_manager.load_file(f)
    else:
        # Load default files
        for name in ["default.yaml", "config.yaml", "local.yaml"]:
            _config_manager.load_file(name)

    # Load environment variables
    _config_manager.load_env(env_prefix)

    return _config_manager


# Configuration schemas for validation

DEFAULT_SCHEMA = {
    "mode": {"type": str, "enum": ["live", "paper", "backtest"], "required": True},
    "name": {"type": str, "required": True},
    "symbols": {"type": list, "required": True},
    "timeframe": {"type": str, "required": True},
    "initial_capital": {"type": (int, float), "min": 0, "required": True},
    "base_currency": {"type": str, "required": True},
    "risk": {
        "type": dict,
        "schema": {
            "max_position_size_pct": {"type": (int, float), "min": 0, "max": 1, "required": True},
            "max_total_exposure_pct": {"type": (int, float), "min": 0, "max": 2, "required": True},
            "max_leverage": {"type": (int, float), "min": 1, "max": 100, "required": True},
            "daily_loss_limit_pct": {"type": (int, float), "min": 0, "max": 1, "required": True},
            "max_drawdown_pct": {"type": (int, float), "min": 0, "max": 1, "required": True}
        }
    },
    "execution": {
        "type": dict,
        "schema": {
            "default_execution_algo": {"type": str, "enum": ["market", "twap", "vwap", "pov", "adaptive"]},
            "max_slippage_bps": {"type": (int, float), "min": 0}
        }
    },
    "data": {
        "type": dict,
        "schema": {
            "provider": {"type": str},
            "lookback_bars": {"type": int, "min": 1}
        }
    },
    "reporting": {
        "type": dict,
        "schema": {
            "report_interval_sec": {"type": int, "min": 10},
            "snapshot_interval_sec": {"type": int, "min": 10}
        }
    },
    "strategies": {"type": dict}
}