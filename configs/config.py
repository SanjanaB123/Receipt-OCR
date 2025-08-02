"""
Configuration management utilities.
"""

import yaml
from pathlib import Path
from typing import Dict, Any, Optional
from dataclasses import dataclass
from omegaconf import OmegaConf


class Config:
    """Configuration class for loading and managing config files."""
    
    def __init__(self, config_path: str):
        self.config_path = Path(config_path)
        self.config = self._load_config()
    
    def _load_config(self) -> Dict[str, Any]:
        """Load configuration from YAML file."""
        if not self.config_path.exists():
            raise FileNotFoundError(f"Config file not found: {self.config_path}")
        
        with open(self.config_path, 'r') as f:
            config = yaml.safe_load(f)
        
        return config
    
    def get(self, key: str, default=None):
        """Get configuration value by key."""
        keys = key.split('.')
        value = self.config
        
        for k in keys:
            if isinstance(value, dict) and k in value:
                value = value[k]
            else:
                return default
        
        return value
    
    def update(self, updates: Dict[str, Any]):
        """Update configuration with new values."""
        self._update_nested_dict(self.config, updates)
    
    def _update_nested_dict(self, original: Dict, updates: Dict):
        """Recursively update nested dictionary."""
        for key, value in updates.items():
            if key in original and isinstance(original[key], dict) and isinstance(value, dict):
                self._update_nested_dict(original[key], value)
            else:
                original[key] = value
    
    def save(self, save_path: Optional[str] = None):
        """Save configuration to file."""
        if save_path is None:
            save_path = str(self.config_path)
        
        with open(save_path, 'w') as f:
            yaml.dump(self.config, f, default_flow_style=False, indent=2)
    
    def __getattr__(self, name):
        """Allow attribute-style access to config values."""
        if name in self.config:
            value = self.config[name]
            if isinstance(value, dict):
                return ConfigSection(value)
            return value
        raise AttributeError(f"'{type(self).__name__}' object has no attribute '{name}'")


class ConfigSection:
    """Helper class for nested config sections."""
    
    def __init__(self, data: Dict):
        self._data = data
    
    def __getattr__(self, name):
        if name in self._data:
            value = self._data[name]
            if isinstance(value, dict):
                return ConfigSection(value)
            return value
        raise AttributeError(f"'{type(self).__name__}' object has no attribute '{name}'")
    
    def get(self, key: str, default=None):
        """Get value with default."""
        return self._data.get(key, default)


def load_config(config_path: str) -> Config:
    """Load configuration from file."""
    return Config(config_path)


def merge_configs(*config_paths: str) -> Dict[str, Any]:
    """Merge multiple configuration files."""
    merged_config = {}
    
    for config_path in config_paths:
        config = Config(config_path)
        _deep_merge(merged_config, config.config)
    
    return merged_config


def _deep_merge(target: Dict, source: Dict):
    """Deep merge two dictionaries."""
    for key, value in source.items():
        if key in target and isinstance(target[key], dict) and isinstance(value, dict):
            _deep_merge(target[key], value)
        else:
            target[key] = value


# Default configuration templates
DEFAULT_DETECTION_CONFIG = {
    'model': {
        'name': 'dbnet',
        'backbone': 'resnet50',
        'pretrained': True,
        'num_classes': 1
    },
    'training': {
        'batch_size': 8,
        'num_epochs': 100,
        'learning_rate': 0.001,
        'weight_decay': 0.0001
    },
    'data': {
        'image_size': [640, 640]
    }
}

DEFAULT_RECOGNITION_CONFIG = {
    'model': {
        'name': 'crnn',
        'img_height': 32,
        'img_width': 128,
        'num_classes': 37,
        'hidden_size': 256,
        'num_layers': 2
    },
    'training': {
        'batch_size': 64,
        'num_epochs': 200,
        'learning_rate': 0.0005,
        'weight_decay': 0.0001
    },
    'data': {
        'image_size': [128, 32],
        'max_text_length': 25
    }
}


def create_default_config(config_type: str, save_path: str):
    """Create a default configuration file."""
    if config_type == 'detection':
        config = DEFAULT_DETECTION_CONFIG
    elif config_type == 'recognition':
        config = DEFAULT_RECOGNITION_CONFIG
    else:
        raise ValueError(f"Unknown config type: {config_type}")
    
    with open(save_path, 'w') as f:
        yaml.dump(config, f, default_flow_style=False, indent=2)


if __name__ == "__main__":
    # Test configuration loading
    print("Testing configuration management...")
    
    # Create sample configs if they don't exist
    config_dir = Path("configs")
    config_dir.mkdir(exist_ok=True)
    
    detection_config_path = config_dir / "detection_config.yaml"
    if not detection_config_path.exists():
        create_default_config("detection", str(detection_config_path))
        print(f"Created default detection config: {detection_config_path}")
    
    recognition_config_path = config_dir / "recognition_config.yaml"
    if not recognition_config_path.exists():
        create_default_config("recognition", str(recognition_config_path))
        print(f"Created default recognition config: {recognition_config_path}")
    
    print("Configuration management utilities loaded successfully")
