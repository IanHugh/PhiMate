"""
PhiMate Dataset Module

Dataset classes for phage-host interaction prediction.
Supports loading from consolidated pickle files or direct data dictionaries.
"""

import pickle
from pathlib import Path
from typing import Union, Dict, Any, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


class ConsolidatedFastPhageHostDataset(Dataset):
    """
    Dataset for phage-host interaction prediction.
    
    Loads pre-computed ProtBERT embeddings from consolidated pickle files
    or directly from data dictionaries (for merged datasets).
    
    Each sample contains:
    - Phage protein embeddings (B, Lp, 1024)
    - Host protein embeddings (B, Lh, 1024)
    - Padding masks
    - Domain enhancement scores (optional)
    """
    
    def __init__(
        self,
        dataframe: pd.DataFrame,
        consolidated_data_source: Union[str, Path, Dict]
    ):
        """
        Args:
            dataframe: DataFrame with columns ['phage_id', 'host_id', 'label']
            consolidated_data_source: Path to pickle file OR dictionary containing
                                    'host_data' and 'phage_data'
        """
        # Load consolidated data
        if isinstance(consolidated_data_source, (str, Path)):
            with open(consolidated_data_source, 'rb') as f:
                self.consolidated_data = pickle.load(f)
        else:
            self.consolidated_data = consolidated_data_source
            
        self.host_data = self.consolidated_data['host_data']
        self.phage_data = self.consolidated_data['phage_data']
        
        print(f"Dataset loaded: {len(self.host_data)} hosts, {len(self.phage_data)} phages")
        
        # Filter valid pairs
        self.pairs = []
        missing_phages = set()
        missing_hosts = set()
        
        # Reset index for safe iteration
        dataframe = dataframe.reset_index(drop=True)
        
        for _, row in dataframe.iterrows():
            phage_id = row["phage_id"]
            host_id = row["host_id"]
            
            if phage_id in self.phage_data and host_id in self.host_data:
                self.pairs.append((phage_id, host_id, row["label"]))
            else:
                if phage_id not in self.phage_data:
                    missing_phages.add(phage_id)
                if host_id not in self.host_data:
                    missing_hosts.add(host_id)
        
        if missing_phages:
            print(f"Warning: {len(missing_phages)} phage IDs not found in data")
        if missing_hosts:
            print(f"Warning: {len(missing_hosts)} host IDs not found in data")
        
        print(f"Loaded {len(self.pairs)} valid pairs out of {len(dataframe)} total")

        # Preprocess data to tensor format
        self._preprocess_data()

    def _preprocess_data(self):
        """Convert numpy arrays to tensors to avoid repeated conversion."""
        first_phage = next(iter(self.phage_data.values()))
        if isinstance(first_phage.get('embeddings'), torch.Tensor):
            return

        for data_dict in [self.phage_data, self.host_data]:
            for key in list(data_dict.keys()):
                data = data_dict[key]
                # Convert embeddings
                if 'embeddings' in data and isinstance(data['embeddings'], np.ndarray):
                    data['embeddings'] = torch.tensor(
                        data['embeddings'], dtype=torch.float32
                    )
                # Convert mask
                if 'mask' in data and isinstance(data['mask'], np.ndarray):
                    data['mask'] = torch.tensor(
                        data['mask'], dtype=torch.bool
                    )
                # Convert enhancement
                if 'enhancement' in data and isinstance(data['enhancement'], np.ndarray):
                    data['enhancement'] = torch.tensor(
                        data['enhancement'], dtype=torch.float32
                    )

    def __getitem__(self, idx: int) -> Tuple:
        phage_id, host_id, label = self.pairs[idx]
        
        phage_info = self.phage_data[phage_id]
        host_info = self.host_data[host_id]
        
        return (
            phage_info['embeddings'],
            host_info['embeddings'],
            phage_info['mask'],
            host_info['mask'],
            phage_info.get('enhancement', torch.zeros(1)),
            host_info.get('enhancement', torch.zeros(1)),
            torch.tensor(label, dtype=torch.long)
        )

    def __len__(self) -> int:
        return len(self.pairs)
    
    def get_pair_info(self, idx: int) -> Dict[str, Any]:
        """Get information about a specific sample."""
        phage_id, host_id, label = self.pairs[idx]
        return {
            'phage_id': phage_id,
            'host_id': host_id,
            'label': label,
            'phage_proteins': self.phage_data[phage_id]['embeddings'].shape[0],
            'host_proteins': self.host_data[host_id]['embeddings'].shape[0]
        }


def stratified_split(
    dataset: ConsolidatedFastPhageHostDataset,
    test_ratio: float = 0.3,
    random_state: int = None
) -> Tuple[ConsolidatedFastPhageHostDataset, ConsolidatedFastPhageHostDataset]:
    """
    Stratified split of dataset maintaining label distribution.
    
    Args:
        dataset: Full dataset to split
        test_ratio: Fraction of data for test set
        random_state: Random seed for reproducibility
    
    Returns:
        train_dataset, test_dataset
    """
    if random_state is not None:
        np.random.seed(random_state)
    
    labels = np.array([p[2] for p in dataset.pairs])
    positive_idx = np.where(labels == 1)[0]
    negative_idx = np.where(labels == 0)[0]
    
    # Shuffle indices
    np.random.shuffle(positive_idx)
    np.random.shuffle(negative_idx)
    
    # Split indices
    pos_split = int(len(positive_idx) * (1 - test_ratio))
    neg_split = int(len(negative_idx) * (1 - test_ratio))
    
    train_idx = np.concatenate([positive_idx[:pos_split], negative_idx[:neg_split]])
    test_idx = np.concatenate([positive_idx[pos_split:], negative_idx[neg_split:]])
    
    # Create new datasets with subset of pairs
    train_pairs = [dataset.pairs[i] for i in train_idx]
    test_pairs = [dataset.pairs[i] for i in test_idx]
    
    train_df = pd.DataFrame(train_pairs, columns=['phage_id', 'host_id', 'label'])
    test_df = pd.DataFrame(test_pairs, columns=['phage_id', 'host_id', 'label'])
    
    train_dataset = ConsolidatedFastPhageHostDataset(
        train_df, dataset.consolidated_data
    )
    test_dataset = ConsolidatedFastPhageHostDataset(
        test_df, dataset.consolidated_data
    )
    
    return train_dataset, test_dataset
