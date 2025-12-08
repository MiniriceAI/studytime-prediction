"""
Simple YAML configuration loader for StudyTime Prediction system.
"""
import os
import yaml
from pathlib import Path
from typing import Any, Dict


def _find_config_file() -> Path:
    """Find config.yml in current directory or parent directories."""
    current = Path.cwd()
    
    # Check current directory and parent directories
    for path in [current] + list(current.parents):
        config_file = path / 'config.yml'
        if config_file.exists():
            return config_file
    
    # If not found, try relative to this file
    script_dir = Path(__file__).parent
    project_root = script_dir.parent
    return project_root / 'config.yml'


_config_cache: Dict[str, Any] = None


def load_config() -> Dict[str, Any]:
    """Load configuration from YAML file with caching."""
    global _config_cache
    
    if _config_cache is not None:
        return _config_cache
    
    config_path = _find_config_file()
    
    if not config_path.exists():
        print(f"Warning: Config file not found at {config_path}. Using defaults.")
        _config_cache = {}
        return _config_cache
    
    try:
        with open(config_path, 'r', encoding='utf-8') as f:
            _config_cache = yaml.safe_load(f) or {}
            return _config_cache
    except Exception as e:
        print(f"Warning: Error loading config file {config_path}: {e}. Using defaults.")
        _config_cache = {}
        return _config_cache


def get_config(section: str = None) -> Any:
    """
    Get configuration value(s).
    
    Args:
        section: Section name (e.g., 'data', 'model', 'llm', 'api'). 
                 If None, returns entire config dict.
    
    Returns:
        Configuration section dict or entire config dict
    """
    config = load_config()
    
    if section is None:
        return config
    
    return config.get(section, {})


def get_value(section: str, key: str, default: Any = None) -> Any:
    """
    Get a specific configuration value.
    
    Args:
        section: Section name (e.g., 'data', 'model')
        key: Key name within the section
        default: Default value if not found
    
    Returns:
        Configuration value or default
    """
    section_config = get_config(section)
    return section_config.get(key, default)

