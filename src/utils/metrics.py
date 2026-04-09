"""
Metrics Computation Utilities

Functions for computing classification metrics including
AUC, AUPR, accuracy, F1, and confusion matrix.
"""

from typing import Dict, Optional

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    precision_recall_curve,
    auc,
    precision_score,
    recall_score
)


def compute_metrics(
    labels: np.ndarray,
    probabilities: np.ndarray,
    threshold: float = 0.5
) -> Dict[str, float]:
    """
    Compute comprehensive classification metrics.
    
    Args:
        labels: Ground truth labels (0 or 1)
        probabilities: Predicted probabilities for positive class
        threshold: Classification threshold
    
    Returns:
        Dictionary of computed metrics
    """
    predictions = (probabilities >= threshold).astype(int)
    
    # Compute metrics
    acc = accuracy_score(labels, predictions)
    f1 = f1_score(labels, predictions, zero_division=0)
    auc_score = roc_auc_score(labels, probabilities)
    
    # AUPR using precision-recall curve
    precision, recall, _ = precision_recall_curve(labels, probabilities)
    aupr = auc(recall, precision)
    
    # Precision and recall
    prec = precision_score(labels, predictions, zero_division=0)
    rec = recall_score(labels, predictions, zero_division=0)
    
    # Confusion matrix
    cm = confusion_matrix(labels, predictions)
    
    return {
        'acc': acc,
        'f1': f1,
        'auc': auc_score,
        'aupr': aupr,
        'precision': prec,
        'recall': rec,
        'cm': cm.tolist()
    }


def compute_all_metrics(
    labels: np.ndarray,
    predictions: np.ndarray,
    probabilities: np.ndarray
) -> Dict[str, float]:
    """
    Compute all metrics from separate prediction arrays.
    
    Args:
        labels: Ground truth labels
        predictions: Predicted class labels
        probabilities: Predicted probabilities
    
    Returns:
        Dictionary of all metrics
    """
    metrics = compute_metrics(labels, probabilities)
    metrics['specificity'] = _compute_specificity(labels, predictions)
    metrics['sensitivity'] = _compute_sensitivity(labels, predictions)
    return metrics


def _compute_specificity(labels: np.ndarray, predictions: np.ndarray) -> float:
    """Compute specificity (true negative rate)."""
    tn = np.sum((labels == 0) & (predictions == 0))
    fp = np.sum((labels == 0) & (predictions == 1))
    if tn + fp == 0:
        return 0.0
    return tn / (tn + fp)


def _compute_sensitivity(labels: np.ndarray, predictions: np.ndarray) -> float:
    """Compute sensitivity (true positive rate / recall)."""
    tp = np.sum((labels == 1) & (predictions == 1))
    fn = np.sum((labels == 1) & (predictions == 0))
    if tp + fn == 0:
        return 0.0
    return tp / (tp + fn)


def format_metrics(metrics: Dict[str, float], precision: int = 4) -> str:
    """
    Format metrics dictionary as a readable string.
    
    Args:
        metrics: Dictionary of metrics
        precision: Decimal places to display
    
    Returns:
        Formatted string
    """
    main_metrics = ['acc', 'f1', 'auc', 'aupr', 'precision', 'recall']
    formatted = []
    
    for key in main_metrics:
        if key in metrics:
            formatted.append(f"{key.upper()}={metrics[key]:.{precision}f}")
    
    return ", ".join(formatted)


def print_metrics(metrics: Dict[str, float], prefix: str = ""):
    """Print metrics in a formatted way."""
    print(f"{prefix}Metrics:")
    print(f"  Accuracy:  {metrics['acc']:.4f}")
    print(f"  F1 Score:  {metrics['f1']:.4f}")
    print(f"  AUC:       {metrics['auc']:.4f}")
    print(f"  AUPR:      {metrics['aupr']:.4f}")
    print(f"  Precision: {metrics['precision']:.4f}")
    print(f"  Recall:   {metrics['recall']:.4f}")
    if 'cm' in metrics:
        print(f"  Confusion Matrix:")
        cm = np.array(metrics['cm'])
        print(f"    TN={cm[0,0]:5d}, FP={cm[0,1]:5d}")
        print(f"    FN={cm[1,0]:5d}, TP={cm[1,1]:5d}")
