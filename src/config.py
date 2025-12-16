"""
Configuration loader for FLARE project.
Loads settings from config.yaml and provides easy access to all parameters.
"""

import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml


class Config:
    """Configuration manager for FLARE project."""
    
    _instance: Optional['Config'] = None
    _config: Dict[str, Any] = {}
    
    def __new__(cls, config_path: Optional[str] = None) -> 'Config':
        """Singleton pattern to ensure only one config instance exists."""
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._load_config(config_path)
        return cls._instance
    
    def _load_config(self, config_path: Optional[str] = None) -> None:
        """Load configuration from YAML file."""
        if config_path is None:
            # Default to config.yaml in project root
            config_path = Path(__file__).parent.parent.parent / "config.yaml"
        
        config_path = Path(config_path)
        
        if not config_path.exists():
            raise FileNotFoundError(f"Configuration file not found: {config_path}")
        
        with open(config_path, 'r', encoding='utf-8') as f:
            self._config = yaml.safe_load(f)
    
    @classmethod
    def reload(cls, config_path: Optional[str] = None) -> 'Config':
        """Reload configuration from file."""
        cls._instance = None
        return cls(config_path)
    
    @property
    def data(self) -> Dict[str, Any]:
        """Data configuration section."""
        return self._config.get('data', {})
    
    @property
    def preprocessing(self) -> Dict[str, Any]:
        """Preprocessing configuration section."""
        return self._config.get('preprocessing', {})
    
    @property
    def embedding(self) -> Dict[str, Any]:
        """Embedding configuration section."""
        return self._config.get('embedding', {})
    
    @property
    def structural_features(self) -> List[str]:
        """List of structural features to extract."""
        return self._config.get('structural_features', [])
    
    @property
    def lightgbm(self) -> Dict[str, Any]:
        """LightGBM configuration section."""
        return self._config.get('lightgbm', {})
    
    @property
    def baseline(self) -> Dict[str, Any]:
        """Baseline model configuration section."""
        return self._config.get('baseline', {})
    
    @property
    def api(self) -> Dict[str, Any]:
        """API configuration section."""
        return self._config.get('api', {})
    
    def get(self, key: str, default: Any = None) -> Any:
        """Get a configuration value by key (supports dot notation)."""
        keys = key.split('.')
        value = self._config
        
        for k in keys:
            if isinstance(value, dict):
                value = value.get(k)
            else:
                return default
            
            if value is None:
                return default
        
        return value
    
    def __repr__(self) -> str:
        return f"Config({self._config})"


# Convenience function for quick access
def get_config(config_path: Optional[str] = None) -> Config:
    """Get the configuration instance."""
    return Config(config_path)


# Project paths
PROJECT_ROOT = Path(__file__).parent.parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
MODELS_DIR = ARTIFACTS_DIR / "models"
EMBEDDINGS_DIR = ARTIFACTS_DIR / "embeddings"
FIGURES_DIR = ARTIFACTS_DIR / "figures"
