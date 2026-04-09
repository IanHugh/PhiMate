"""
PhiMate Trainer Module

Trainer class for model training and evaluation with support for
multiple evaluation epochs and best model tracking.
"""

import os
import json
from typing import Dict, List, Optional, Tuple, Any

import numpy as np
import torch
import torch.nn as nn
from torch.cuda.amp import autocast, GradScaler
from torch.utils.data import DataLoader
from tqdm import tqdm

from ..utils.metrics import compute_metrics


class Trainer:
    """
    Trainer for PhiMate model training and evaluation.
    
    Features:
    - Mixed precision training with GradScaler
    - Configurable evaluation epochs
    - Best model tracking
    - Comprehensive metrics computation
    """
    
    def __init__(
        self,
        model: nn.Module,
        device: torch.device,
        test_epochs: Optional[List[int]] = None,
        save_dir: str = "./checkpoints"
    ):
        """
        Args:
            model: PhiMate model to train
            device: Computing device (cuda/cpu)
            test_epochs: List of epoch numbers to evaluate
            save_dir: Directory to save checkpoints
        """
        self.model = model.to(device)
        self.device = device
        self.test_epochs = test_epochs or list(range(1, 101))
        self.save_dir = save_dir
        self.best_auc = 0
        self.best_metrics = {}
        
        os.makedirs(save_dir, exist_ok=True)
    
    def train(
        self,
        train_loader: DataLoader,
        test_loader: DataLoader,
        epochs: int = 100,
        lr: float = 1e-4,
        weight_decay: float = 0.01,
        save_best: bool = True,
        log_interval: int = 10
    ) -> Dict[str, Any]:
        """
        Train the model.
        """
        optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=lr,
            weight_decay=weight_decay
        )
        criterion = nn.CrossEntropyLoss()
        scaler = GradScaler()
        
        history = {
            'train_loss': [],
            'test_metrics': []
        }
        
        for epoch in range(epochs):
            self.model.train()
            train_loss = 0
            
            pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}", leave=False)
            for batch_idx, batch in enumerate(pbar):
                (
                    phage, host, phage_mask, host_mask,
                    phage_enhancement, host_enhancement, labels
                ) = batch
                
                phage = phage.to(self.device, non_blocking=True)
                host = host.to(self.device, non_blocking=True)
                phage_mask = phage_mask.to(self.device, non_blocking=True)
                host_mask = host_mask.to(self.device, non_blocking=True)
                phage_enhancement = phage_enhancement.to(self.device, non_blocking=True)
                host_enhancement = host_enhancement.to(self.device, non_blocking=True)
                labels = labels.to(self.device, non_blocking=True)
                
                optimizer.zero_grad()
                
                with autocast():
                    outputs, _, _ = self.model(
                        phage, host, phage_mask, host_mask,
                        phage_enhancement, host_enhancement
                    )
                    loss = criterion(outputs, labels)
                
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                
                train_loss += loss.item()
                pbar.set_postfix({'loss': loss.item()})

            avg_loss = train_loss / len(train_loader)
            history['train_loss'].append(avg_loss)

            if (epoch + 1) in self.test_epochs:
                val_metrics = self.evaluate(test_loader)
                print(
                    f"Epoch {epoch + 1}: "
                    f"Loss={avg_loss:.4f}, "
                    f"AUC={val_metrics['auc']:.4f}, "
                    f"AUPR={val_metrics['aupr']:.4f}"
                )
                
                history['test_metrics'].append({
                    'epoch': epoch + 1,
                    **val_metrics
                })
                
                if save_best and val_metrics['auc'] > self.best_auc:
                    self.best_auc = val_metrics['auc']
                    self.best_metrics = val_metrics
                    self.save_checkpoint(
                        os.path.join(self.save_dir, 'best_model.pt'),
                        epoch,
                        optimizer,
                        val_metrics
                    )

        return history
    
    def evaluate(self, loader: DataLoader) -> Dict[str, float]:
        """Evaluate the model on a dataset."""
        self.model.eval()
        all_probs = []
        all_labels = []
        
        with torch.no_grad():
            for batch in loader:
                (
                    phage, host, phage_mask, host_mask,
                    phage_enhancement, host_enhancement, labels
                ) = batch
                
                phage = phage.to(self.device)
                host = host.to(self.device)
                phage_mask = phage_mask.to(self.device)
                host_mask = host_mask.to(self.device)
                phage_enhancement = phage_enhancement.to(self.device)
                host_enhancement = host_enhancement.to(self.device)
                
                outputs, _, _ = self.model(
                    phage, host, phage_mask, host_mask,
                    phage_enhancement, host_enhancement
                )
                probs = torch.softmax(outputs, dim=1)
                
                all_probs.extend(probs.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())

        probs = np.array(all_probs)
        labels = np.array(all_labels)
        
        return compute_metrics(labels, probs[:, 1])
    
    def predict(self, loader: DataLoader) -> Tuple[np.ndarray, np.ndarray]:
        """Generate predictions for a dataset."""
        self.model.eval()
        all_probs = []
        
        with torch.no_grad():
            for batch in loader:
                (
                    phage, host, phage_mask, host_mask,
                    phage_enhancement, host_enhancement, _
                ) = batch
                
                phage = phage.to(self.device)
                host = host.to(self.device)
                phage_mask = phage_mask.to(self.device)
                host_mask = host_mask.to(self.device)
                phage_enhancement = phage_enhancement.to(self.device)
                host_enhancement = host_enhancement.to(self.device)
                
                outputs, _, _ = self.model(
                    phage, host, phage_mask, host_mask,
                    phage_enhancement, host_enhancement
                )
                probs = torch.softmax(outputs, dim=1)
                
                all_probs.extend(probs.cpu().numpy())
        
        probs = np.array(all_probs)
        return np.argmax(probs, axis=1), probs[:, 1]
    
    def save_checkpoint(self, path: str, epoch: int, optimizer, metrics: Dict):
        """Save model checkpoint."""
        torch.save({
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'metrics': metrics,
            'model_config': self.model.get_config() if hasattr(self.model, 'get_config') else {}
        }, path)
    
    def load_checkpoint(self, path: str, optimizer=None):
        """Load model checkpoint."""
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        if optimizer and 'optimizer_state_dict' in checkpoint:
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        return checkpoint
    
    def get_best_metrics(self) -> Dict[str, float]:
        """Return best achieved metrics."""
        return self.best_metrics.copy()
