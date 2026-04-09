"""
Configuration Management

YAML-based configuration system for PhiMate experiments.
"""

import os
import json
from pathlib import Path
from typing import Any, Dict, Optional, Union
from dataclasses import dataclass, asdict


@dataclass
class ModelConfig:
    """Model architecture configuration."""
    input_dim: int = 1024
    hidden_dim: int = 128
    heads: int = 4
    self_attention_depth: int = 2
    cross_attention_depth: int = 1
    dropout: float = 0.2


@dataclass
class TrainingConfig:
    """Training hyperparameters."""
    epochs: int = 100
    batch_size: int = 128
    learning_rate: float = 1e-4
    weight_decay: float = 0.01
    warmup_epochs: int = 5


@dataclass 
class DataConfig:
    """Data loading configuration."""
    data_dirs: Dict[str, str] = None
    enhancement_type: str = "processed_filtered_records"
    max_proteins: int = 512
    train_datasets: list = None
    test_dataset: str = ""
    
    def __post_init__(self):
        if self.data_dirs is None:
            self.data_dirs = {}
        if self.train_datasets is None:
            self.train_datasets = []


@dataclass
class Config:
    """Full experiment configuration."""
    model: ModelConfig = None
    training: TrainingConfig = None
    data: DataConfig = None
    experiment_name: str = "phimate_experiment"
    seed: int = 42
    device: str = "cuda"
    save_dir: str = "./results"
    
    def __post_init__(self):
        if self.model is None:
            self.model = ModelConfig()
        if self.training is None:
            self.training = TrainingConfig()
        if self.data is None:
            self.data = DataConfig()
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert config to dictionary."""
        return {
            'model': asdict(self.model),
            'training': asdict(self.training),
            'data': asdict(self.data),
            'experiment_name': self.experiment_name,
            'seed': self.seed,
            'device': self.device,
            'save_dir': self.save_dir
        }
    
    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> 'Config':
        """Create config from dictionary."""
        config = cls()
        if 'model' in config_dict:
            config.model = ModelConfig(**config_dict['model'])
        if 'training' in config_dict:
            config.training = TrainingConfig(**config_dict['training'])
        if 'data' in config_dict:
            config.data = DataConfig(**config_dict['data'])
        if 'experiment_name' in config_dict:
            config.experiment_name = config_dict['experiment_name']
        if 'seed' in config_dict:
            config.seed = config_dict['seed']
        if 'device' in config_dict:
            config.device = config_dict['device']
        if 'save_dir' in config_dict:
            config.save_dir = config_dict['save_dir']
        return config
    
    def save(self, path: Union[str, Path]):
        """Save config to YAML file."""
        import yaml
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, 'w') as f:
            yaml.dump(self.to_dict(), f, default_flow_style=False)
    
    @classmethod
    def load(cls, path: Union[str, Path]) -> 'Config':
        """Load config from YAML file."""
        import yaml
        with open(path, 'r') as f:
            config_dict = yaml.safe_load(f)
        return cls.from_dict(config_dict)
    
    def save_json(self, path: Union[str, Path]):
        """Save config to JSON file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, 'w') as f:
            json.dump(self.to_dict(), f, indent=2)


def load_config(path: Union[str, Path]) -> Config:
    """Load configuration from file."""
    path = Path(path)
    if path.suffix in ['.yaml', '.yml']:
        return Config.load(path)
    elif path.suffix == '.json':
        with open(path, 'r') as f:
            return Config.from_dict(json.load(f))
    else:
        raise ValueError(f"Unsupported config format: {path.suffix}")


def create_default_config() -> Config:
    """Create a default configuration."""
    return Config(
        model=ModelConfig(),
        training=TrainingConfig(),
        data=DataConfig(),
        experiment_name="phimate_default",
        seed=42,
        device="cuda" if os.environ.get("CUDA_VISIBLE_DEVICES") else "cpu",
        save_dir="./results"
    )
