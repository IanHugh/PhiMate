#!/usr/bin/env python
"""
Main Training Script for PhiMate

Example usage:
    python scripts/train.py --config configs/phimate_v1.yaml
    python scripts/train.py --exp_name my_experiment --epochs 50 --batch_size 64
"""

import os
import sys
import argparse
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import torch

from src.models.phimate import create_model
from src.data.dataset import ConsolidatedFastPhageHostDataset
from src.data.loader import load_and_merge_datasets, create_dataloaders
from src.trainers.trainer import Trainer
from src.utils.config import load_config, create_default_config
from src.utils.metrics import print_metrics


def parse_args():
    parser = argparse.ArgumentParser(
        description='Train PhiMate model for phage-host interaction prediction'
    )
    
    # Configuration
    parser.add_argument(
        '--config', type=str, default=None,
        help='Path to YAML config file'
    )
    parser.add_argument(
        '--exp_name', type=str, default='phimate_experiment',
        help='Experiment name for saving results'
    )
    
    # Training hyperparameters
    parser.add_argument(
        '--epochs', type=int, default=100,
        help='Number of training epochs'
    )
    parser.add_argument(
        '--batch_size', type=int, default=128,
        help='Batch size for training'
    )
    parser.add_argument(
        '--lr', type=float, default=1e-4,
        help='Learning rate'
    )
    parser.add_argument(
        '--weight_decay', type=float, default=0.01,
        help='Weight decay'
    )
    
    # Model configuration
    parser.add_argument(
        '--hidden_dim', type=int, default=128,
        help='Hidden dimension for model'
    )
    parser.add_argument(
        '--heads', type=int, default=4,
        help='Number of attention heads'
    )
    
    # Data configuration
    parser.add_argument(
        '--data_dir', type=str, default='./data',
        help='Base data directory'
    )
    parser.add_argument(
        '--train_datasets', type=str, nargs='+',
        default=['KG-3647', 'KG-1230', 'AF-5399'],
        help='Training datasets to use'
    )
    parser.add_argument(
        '--test_dataset', type=str, default='VH-1215',
        help='Test dataset name'
    )
    parser.add_argument(
        '--enhancement_type', type=str, default='processed_filtered_records',
        help='Enhancement type for data loading'
    )
    
    # Other
    parser.add_argument(
        '--save_dir', type=str, default='./checkpoints',
        help='Directory to save checkpoints'
    )
    parser.add_argument(
        '--test_epochs', type=int, nargs='+',
        default=[10, 20, 30, 50, 100],
        help='Epochs at which to evaluate'
    )
    parser.add_argument(
        '--device', type=str, default='cuda',
        help='Device to use (cuda/cpu)'
    )
    parser.add_argument(
        '--seed', type=int, default=None,
        help='Random seed (removed for reproducibility)'
    )
    
    return parser.parse_args()


def main():
    args = parse_args()
    
    # Setup device
    if args.device == 'cuda' and torch.cuda.is_available():
        device = torch.device('cuda')
        print(f"Using GPU: {torch.cuda.get_device_name(0)}")
    else:
        device = torch.device('cpu')
        print("Using CPU")
    
    # Load or create config
    if args.config:
        config = load_config(args.config)
        print(f"Loaded config from {args.config}")
    else:
        config = create_default_config()
        config.experiment_name = args.exp_name
        config.training.epochs = args.epochs
        config.training.batch_size = args.batch_size
        config.training.learning_rate = args.lr
        config.training.weight_decay = args.weight_decay
        config.model.hidden_dim = args.hidden_dim
        config.model.heads = args.heads
        config.save_dir = args.save_dir
        print("Using default configuration")
    
    print(f"\n{'='*60}")
    print(f"Experiment: {args.exp_name}")
    print(f"{'='*60}")
    print(f"Model: hidden_dim={config.model.hidden_dim}, heads={config.model.heads}")
    print(f"Training: epochs={config.training.epochs}, batch_size={config.training.batch_size}")
    print(f"Data: train={args.train_datasets}, test={args.test_dataset}")
    print(f"{'='*60}\n")
    
    # Create output directories
    save_dir = Path(args.save_dir) / args.exp_name
    save_dir.mkdir(parents=True, exist_ok=True)
    
    # Note: The following data loading assumes the data structure is:
    # data_dir/
    #   Full_Benchmark/
    #     benchmark_KG-3647/
    #     benchmark_KG-1230/
    #     benchmark_AF-5399/
    #     benchmark_VH-1215/
    # Each dataset directory contains:
    #   - data/dataset_name.csv
    #   - consolidated_*_{enhancement_type}.pkl
    
    print("Loading datasets...")
    
    # Prepare data configurations
    data_base = Path(args.data_dir) / "Full_Benchmark"
    
    train_configs = []
    for dataset_name in args.train_datasets:
        dataset_path = data_base / f"benchmark_{dataset_name}"
        csv_file = f"{dataset_name}.csv"
        train_configs.append((str(dataset_path), csv_file))
    
    test_config = (
        str(data_base / f"benchmark_{args.test_dataset}"),
        f"{args.test_dataset}.csv"
    )
    
    # Load and merge datasets
    try:
        train_df, train_data, test_df, test_data = load_and_merge_datasets(
            train_configs,
            test_config,
            args.enhancement_type
        )
    except Exception as e:
        print(f"Error loading data: {e}")
        print("Please ensure data is available at the specified paths.")
        print("Data structure should be:")
        print("  data_dir/Full_Benchmark/benchmark_DATASET/data/DATASET.csv")
        print("  data_dir/Full_Benchmark/benchmark_DATASET/consolidated_*_{enhancement_type}.pkl")
        sys.exit(1)
    
    # Create datasets
    train_dataset = ConsolidatedFastPhageHostDataset(train_df, train_data)
    test_dataset = ConsolidatedFastPhageHostDataset(test_df, test_data)
    
    print(f"\nTrain dataset: {len(train_dataset)} samples")
    print(f"Test dataset: {len(test_dataset)} samples")
    
    # Create dataloaders
    train_loader, test_loader = create_dataloaders(
        train_dataset,
        test_dataset,
        batch_size=args.batch_size
    )
    
    # Create model
    model = create_model({
        'input_dim': config.model.input_dim,
        'hidden_dim': config.model.hidden_dim,
        'heads': config.model.heads,
        'self_attention_depth': config.model.self_attention_depth,
        'cross_attention_depth': config.model.cross_attention_depth,
        'dropout': config.model.dropout
    })
    
    print(f"\nModel created with {sum(p.numel() for p in model.parameters()):,} parameters")
    
    # Create trainer
    trainer = Trainer(
        model=model,
        device=device,
        test_epochs=args.test_epochs,
        save_dir=str(save_dir)
    )
    
    # Train
    print("\nStarting training...\n")
    history = trainer.train(
        train_loader=train_loader,
        test_loader=test_loader,
        epochs=args.epochs,
        lr=args.lr,
        weight_decay=args.weight_decay
    )
    
    # Print best results
    best_metrics = trainer.get_best_metrics()
    if best_metrics:
        print(f"\n{'='*60}")
        print("Best Results:")
        print_metrics(best_metrics, prefix="  ")
        print(f"{'='*60}")
    
    # Save final config
    config.save(save_dir / "config.yaml")
    print(f"\nResults saved to {save_dir}")
    
    return best_metrics


if __name__ == '__main__':
    main()
