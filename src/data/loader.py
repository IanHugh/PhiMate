"""
Data Loading Utilities

Functions for loading and merging datasets from various sources.
Supports consolidated pickle files from different benchmarks.
"""

import pickle
from pathlib import Path
from typing import List, Tuple, Dict, Union, Optional

import pandas as pd
from torch.utils.data import DataLoader


def get_consolidated_path(
    data_dir: Union[str, Path],
    enhancement_type: str
) -> Path:
    """
    Find the pickle file matching the enhancement type.
    
    Args:
        data_dir: Directory containing consolidated data
        enhancement_type: String pattern to match
    
    Returns:
        Path to the matching pickle file
    """
    data_dir = Path(data_dir)
    filename = f"consolidated_*{enhancement_type}*.pkl"
    files = list(data_dir.glob(filename))
    
    if not files:
        fallback = list(data_dir.glob("consolidated_*.pkl"))
        if fallback:
            return fallback[0]
        raise FileNotFoundError(f"No file found matching {filename} in {data_dir}")
        
    return files[0]


def load_and_merge_datasets(
    train_configs: List[Tuple[str, str]],
    test_config: Tuple[str, str],
    enhancement_type: str
) -> Tuple[pd.DataFrame, Dict, pd.DataFrame, Dict]:
    """
    Load multiple training datasets and merge them.
    Load one test dataset.
    
    Args:
        train_configs: List of (base_dir, csv_filename) tuples for training
        test_config: Tuple of (base_dir, csv_filename) for testing
        enhancement_type: Enhancement pattern string for file matching
    
    Returns:
        merged_train_df, merged_train_data_dict, test_df, test_data_dict
    """
    # Prepare Training Data (Merged)
    print(f"\nPreparing Training Data (Merging {len(train_configs)} datasets)...")
    train_dfs = []
    merged_phage_data = {}
    merged_host_data = {}
    
    for base_dir, csv_file in train_configs:
        base_path = Path(base_dir)
        
        # Load CSV
        csv_path = base_path / "data" / csv_file
        if not csv_path.exists():
            raise FileNotFoundError(f"CSV not found: {csv_path}")
        df = pd.read_csv(csv_path)
        train_dfs.append(df)
        
        # Load Pickle
        pkl_path = get_consolidated_path(base_path, enhancement_type)
        print(f"  Loading: {pkl_path}")
        with open(pkl_path, 'rb') as f:
            data = pickle.load(f)
            merged_phage_data.update(data['phage_data'])
            merged_host_data.update(data['host_data'])
            
    # Concatenate DataFrames
    merged_train_df = pd.concat(train_dfs, ignore_index=True)
    merged_train_data_dict = {
        'phage_data': merged_phage_data,
        'host_data': merged_host_data,
        'enhancement_pattern': enhancement_type
    }
    print(f"Merged Train Set: {len(merged_train_df)} interactions")
    print(f"Merged Dictionary: {len(merged_phage_data)} phages, {len(merged_host_data)} hosts")

    # Prepare Test Data
    print("\nPreparing Test Data...")
    test_base_dir, test_csv_file = test_config
    test_base_path = Path(test_base_dir)
    
    test_df = pd.read_csv(test_base_path / "data" / test_csv_file)
    test_pkl_path = get_consolidated_path(test_base_path, enhancement_type)
    print(f"  Loading: {test_pkl_path}")
    
    with open(test_pkl_path, 'rb') as f:
        test_data_dict = pickle.load(f)
        
    print(f"Test Set: {len(test_df)} interactions")
    
    return merged_train_df, merged_train_data_dict, test_df, test_data_dict


def create_dataloaders(
    train_dataset,
    test_dataset,
    batch_size: int = 128,
    num_workers: int = 4,
    pin_memory: bool = True
) -> Tuple[DataLoader, DataLoader]:
    """
    Create DataLoaders for training and testing.
    
    Args:
        train_dataset: Training dataset
        test_dataset: Test dataset
        batch_size: Batch size for training
        num_workers: Number of worker processes
        pin_memory: Whether to pin memory for faster GPU transfer
    
    Returns:
        train_loader, test_loader
    """
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=True
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory
    )
    
    return train_loader, test_loader


def collate_fn(batch):
    """
    Custom collate function for batching variable-length sequences.
    
    Args:
        batch: List of tuples from dataset __getitem__
    
    Returns:
        Batched tensors
    """
    (
        phage_emb, host_emb, phage_mask, host_mask,
        phage_enhancement, host_enhancement, labels
    ) = zip(*batch)
    
    return (
        torch.stack(phage_emb),
        torch.stack(host_emb),
        torch.stack(phage_mask),
        torch.stack(host_mask),
        torch.stack(phage_enhancement),
        torch.stack(host_enhancement),
        torch.stack(labels)
    )


def create_dataloaders_with_collate(
    train_dataset,
    test_dataset,
    batch_size: int = 128,
    num_workers: int = 4,
    pin_memory: bool = True
) -> Tuple[DataLoader, DataLoader]:
    """
    Create DataLoaders with custom collate function.
    """
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=True,
        collate_fn=collate_fn
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        collate_fn=collate_fn
    )
    
    return train_loader, test_loader
