"""
PhiMate: Phage-Host Interaction Prediction using Protein Language Models

A deep learning framework for predicting phage-host interactions using
dual-stream Transformers with bidirectional cross-attention.
"""

__version__ = "1.0.0"
__author__ = "Sheng Shi, Baole Wen, Weidong Tian"

from .models.phimate import CrossFusionModelFast, create_model
from .data.dataset import ConsolidatedFastPhageHostDataset
from .trainers.trainer import Trainer
from .utils.config import Config, load_config

__all__ = [
    'CrossFusionModelFast',
    'create_model',
    'ConsolidatedFastPhageHostDataset',
    'Trainer',
    'Config',
    'load_config'
]
