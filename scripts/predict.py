#!/usr/bin/env python
"""
Prediction Script for PhiMate

Load a trained model and make predictions on new phage-host pairs.

Example usage:
    python scripts/predict.py --checkpoint checkpoints/best_model.pt --input data.csv
"""

import os
import sys
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
import numpy as np
import pandas as pd

from src.models.phimate import create_model
from src.trainers.trainer import Trainer
from src.utils.metrics import print_metrics


def parse_args():
    parser = argparse.ArgumentParser(
        description='Predict phage-host interactions using trained PhiMate model'
    )
    parser.add_argument(
        '--checkpoint', type=str, required=True,
        help='Path to model checkpoint'
    )
    parser.add_argument(
        '--input', type=str, required=True,
        help='Input CSV file with phage_id, host_id columns'
    )
    parser.add_argument(
        '--output', type=str, default='predictions.csv',
        help='Output CSV file for predictions'
    )
    parser.add_argument(
        '--data_dict', type=str, required=True,
        help='Path to consolidated data dictionary (pickle file)'
    )
    parser.add_argument(
        '--device', type=str, default='cuda',
        help='Device to use (cuda/cpu)'
    )
    parser.add_argument(
        '--threshold', type=float, default=0.5,
        help='Classification threshold'
    )
    return parser.parse_args()


def load_checkpoint(checkpoint_path: str, device: torch.device):
    """Load model from checkpoint."""
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    # Get model config from checkpoint
    model_config = checkpoint.get('model_config', {})
    
    # Create model
    model = create_model(model_config)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    
    print(f"Loaded model from epoch {checkpoint.get('epoch', 'unknown')}")
    if 'metrics' in checkpoint:
        print(f"Checkpoint metrics: AUC={checkpoint['metrics'].get('auc', 'N/A'):.4f}")
    
    return model


def predict_interactions(
    model,
    dataset,
    device: torch.device,
    threshold: float = 0.5
):
    """
    Predict interactions for all samples in a dataset.
    
    Returns:
        predictions, probabilities, labels
    """
    model.eval()
    predictions = []
    probabilities = []
    labels = []
    
    with torch.no_grad():
        for i in range(len(dataset)):
            sample = dataset[i]
            (
                phage_emb, host_emb, phage_mask, host_mask,
                phage_enhancement, host_enhancement, label
            ) = sample
            
            # Add batch dimension
            phage_emb = phage_emb.unsqueeze(0).to(device)
            host_emb = host_emb.unsqueeze(0).to(device)
            phage_mask = phage_mask.unsqueeze(0).to(device)
            host_mask = host_mask.unsqueeze(0).to(device)
            phage_enhancement = phage_enhancement.unsqueeze(0).to(device)
            host_enhancement = host_enhancement.unsqueeze(0).to(device)
            
            # Forward pass
            logits, _, _ = model(
                phage_emb, host_emb, phage_mask, host_mask,
                phage_enhancement, host_enhancement
            )
            
            prob = torch.softmax(logits, dim=1)[0, 1].cpu().numpy()
            pred = 1 if prob >= threshold else 0
            
            predictions.append(pred)
            probabilities.append(prob)
            labels.append(label.item())
    
    return np.array(predictions), np.array(probabilities), np.array(labels)


def main():
    args = parse_args()
    
    # Setup device
    if args.device == 'cuda' and torch.cuda.is_available():
        device = torch.device('cuda')
        print(f"Using GPU: {torch.cuda.get_device_name(0)}")
    else:
        device = torch.device('cpu')
        print("Using CPU")
    
    # Load model
    print(f"\nLoading model from {args.checkpoint}...")
    model = load_checkpoint(args.checkpoint, device)
    
    # Load input data
    print(f"Loading input data from {args.input}...")
    input_df = pd.read_csv(args.input)
    print(f"Input data shape: {input_df.shape}")
    
    # Load data dictionary
    print(f"Loading data dictionary from {args.data_dict}...")
    import pickle
    with open(args.data_dict, 'rb') as f:
        data_dict = pickle.load(f)
    
    # Create dataset
    from src.data.dataset import ConsolidatedFastPhageHostDataset
    dataset = ConsolidatedFastPhageHostDataset(input_df, data_dict)
    print(f"Dataset size: {len(dataset)} samples")
    
    # Make predictions
    print("\nMaking predictions...")
    predictions, probabilities, labels = predict_interactions(
        model, dataset, device, args.threshold
    )
    
    # Add results to dataframe
    results_df = input_df.copy()
    results_df['predicted_label'] = predictions
    results_df['probability'] = probabilities
    if 'label' in input_df.columns:
        results_df['true_label'] = labels
        results_df['correct'] = (predictions == labels).astype(int)
    
    # Save results
    results_df.to_csv(args.output, index=False)
    print(f"\nPredictions saved to {args.output}")
    
    # Print summary
    print(f"\n{'='*60}")
    print("Prediction Summary:")
    print(f"{'='*60}")
    print(f"Total samples: {len(predictions)}")
    print(f"Positive predictions: {predictions.sum()}")
    print(f"Negative predictions: {len(predictions) - predictions.sum()}")
    print(f"Mean probability: {probabilities.mean():.4f}")
    
    if 'label' in input_df.columns:
        correct = (predictions == labels).sum()
        accuracy = correct / len(labels)
        print(f"\nAccuracy: {accuracy:.4f}")
        print(f"Correct: {correct}/{len(labels)}")
    
    # Print first few examples
    print(f"\nFirst 10 predictions:")
    print(results_df.head(10).to_string())


if __name__ == '__main__':
    main()
