#!/usr/bin/env python
"""
Evaluation Script for PhiMate

Evaluate a trained model on a test dataset.

Example usage:
    python scripts/evaluate.py --checkpoint checkpoints/best_model.pt --test_data test.csv
"""

import os
import sys
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from src.models.phimate import create_model
from src.data.dataset import ConsolidatedFastPhageHostDataset
from src.data.loader import create_dataloaders
from src.trainers.trainer import Trainer
from src.utils.metrics import compute_metrics, print_metrics


def parse_args():
    parser = argparse.ArgumentParser(
        description='Evaluate PhiMate model on test dataset'
    )
    parser.add_argument(
        '--checkpoint', type=str, required=True,
        help='Path to model checkpoint'
    )
    parser.add_argument(
        '--test_csv', type=str, required=True,
        help='Path to test data CSV'
    )
    parser.add_argument(
        '--data_dict', type=str, required=True,
        help='Path to consolidated data dictionary (pickle file)'
    )
    parser.add_argument(
        '--output_dir', type=str, default='./evaluation',
        help='Output directory for evaluation results'
    )
    parser.add_argument(
        '--batch_size', type=int, default=128,
        help='Batch size for evaluation'
    )
    parser.add_argument(
        '--device', type=str, default='cuda',
        help='Device to use (cuda/cpu)'
    )
    return parser.parse_args()


def plot_roc_curve(labels: np.ndarray, probs: np.ndarray, save_path: str):
    """Plot and save ROC curve."""
    from sklearn.metrics import roc_curve, auc
    
    fpr, tpr, _ = roc_curve(labels, probs)
    roc_auc = auc(fpr, tpr)
    
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, lw=2, label=f'PhiMate (AUC = {roc_auc:.4f})')
    plt.plot([0, 1], [0, 1], 'k--', lw=1, label='Random')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate', fontsize=12)
    plt.ylabel('True Positive Rate', fontsize=12)
    plt.title('ROC Curve - Phage-Host Interaction Prediction', fontsize=14)
    plt.legend(loc='lower right', fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"ROC curve saved to {save_path}")


def plot_pr_curve(labels: np.ndarray, probs: np.ndarray, save_path: str):
    """Plot and save Precision-Recall curve."""
    from sklearn.metrics import precision_recall_curve, auc
    
    precision, recall, _ = precision_recall_curve(labels, probs)
    pr_auc = auc(recall, precision)
    
    plt.figure(figsize=(8, 6))
    plt.plot(recall, precision, lw=2, label=f'PhiMate (AUPR = {pr_auc:.4f})')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('Recall', fontsize=12)
    plt.ylabel('Precision', fontsize=12)
    plt.title('Precision-Recall Curve - Phage-Host Interaction Prediction', fontsize=14)
    plt.legend(loc='upper right', fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"PR curve saved to {save_path}")


def plot_confusion_matrix(
    labels: np.ndarray,
    predictions: np.ndarray,
    save_path: str
):
    """Plot and save confusion matrix."""
    from sklearn.metrics import confusion_matrix
    
    cm = confusion_matrix(labels, predictions)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Non-Interaction', 'Interaction'],
                yticklabels=['Non-Interaction', 'Interaction'])
    plt.xlabel('Predicted', fontsize=12)
    plt.ylabel('Actual', fontsize=12)
    plt.title('Confusion Matrix', fontsize=14)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Confusion matrix saved to {save_path}")


def main():
    args = parse_args()
    
    # Setup device
    if args.device == 'cuda' and torch.cuda.is_available():
        device = torch.device('cuda')
        print(f"Using GPU: {torch.cuda.get_device_name(0)}")
    else:
        device = torch.device('cpu')
        print("Using CPU")
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load checkpoint
    print(f"\nLoading checkpoint from {args.checkpoint}...")
    checkpoint = torch.load(args.checkpoint, map_location=device)
    
    model_config = checkpoint.get('model_config', {
        'input_dim': 1024,
        'hidden_dim': 128,
        'heads': 4,
        'self_attention_depth': 2,
        'cross_attention_depth': 1,
        'dropout': 0.2
    })
    
    model = create_model(model_config)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    
    print(f"Loaded model from epoch {checkpoint.get('epoch', 'unknown')}")
    if 'metrics' in checkpoint:
        print(f"Checkpoint AUC: {checkpoint['metrics'].get('auc', 'N/A'):.4f}")
    
    # Load test data
    print(f"\nLoading test data from {args.test_csv}...")
    test_df = pd.read_csv(args.test_csv)
    print(f"Test data shape: {test_df.shape}")
    
    # Load data dictionary
    print(f"Loading data dictionary from {args.data_dict}...")
    import pickle
    with open(args.data_dict, 'rb') as f:
        data_dict = pickle.load(f)
    
    # Create dataset
    test_dataset = ConsolidatedFastPhageHostDataset(test_df, data_dict)
    print(f"Test dataset size: {len(test_dataset)} samples")
    
    # Create dataloader
    test_loader = create_dataloaders(
        test_dataset,
        test_dataset,
        batch_size=args.batch_size
    )[1]  # Get test loader
    
    # Evaluate
    print("\nEvaluating model...")
    trainer = Trainer(model=model, device=device)
    predictions, probabilities = trainer.predict(test_loader)
    labels = np.array([test_dataset[i][6].item() for i in range(len(test_dataset))])
    
    # Compute metrics
    metrics = compute_metrics(labels, probabilities)
    
    # Print results
    print(f"\n{'='*60}")
    print("Evaluation Results:")
    print(f"{'='*60}")
    print_metrics(metrics)
    print(f"{'='*60}")
    
    # Save metrics
    metrics_to_save = {k: v for k, v in metrics.items() if k != 'cm'}
    import json
    with open(output_dir / 'metrics.json', 'w') as f:
        json.dump(metrics_to_save, f, indent=2)
    print(f"\nMetrics saved to {output_dir / 'metrics.json'}")
    
    # Plot curves
    plot_roc_curve(labels, probabilities, str(output_dir / 'roc_curve.png'))
    plot_pr_curve(labels, probabilities, str(output_dir / 'pr_curve.png'))
    plot_confusion_matrix(labels, predictions, str(output_dir / 'confusion_matrix.png'))
    
    # Save predictions
    results_df = test_df.copy()
    results_df['predicted_label'] = predictions
    results_df['probability'] = probabilities
    results_df['true_label'] = labels
    results_df['correct'] = (predictions == labels).astype(int)
    results_df.to_csv(output_dir / 'predictions.csv', index=False)
    print(f"Predictions saved to {output_dir / 'predictions.csv'}")


if __name__ == '__main__':
    main()
