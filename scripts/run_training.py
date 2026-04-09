#!/usr/bin/env python
"""
Training script for PhiMate on VHDB dataset.
"""

import os
import sys
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.cuda.amp import autocast, GradScaler
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, confusion_matrix
from sklearn.metrics import precision_recall_curve, auc
from tqdm import tqdm

# Device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Using device: {device}')


class EnhancedCrossAttention(nn.Module):
    def __init__(self, dim=128, heads=4):
        super().__init__()
        self.heads = heads
        self.scale = (dim // heads) ** -0.5
        self.to_q = nn.Linear(dim, dim)
        self.to_kv = nn.Linear(dim, dim * 2)
        self.proj = nn.Linear(dim, dim)
        self.norm = nn.LayerNorm(dim)

    def forward(self, x, context, x_mask=None, context_mask=None):
        B, Lx, D = x.shape
        _, Lc, _ = context.shape
        q = self.to_q(x).view(B, Lx, self.heads, -1).transpose(1, 2)
        kv = self.to_kv(context).view(B, Lc, self.heads, 2, -1).permute(3, 0, 2, 1, 4)
        k, v = kv[0], kv[1]
        attn = (q @ k.transpose(-2, -1)) * self.scale
        if context_mask is not None:
            context_mask = context_mask.unsqueeze(1).unsqueeze(2)
            attn = attn.masked_fill(context_mask, float('-inf'))
        attn = attn.softmax(dim=-1)
        out = attn @ v
        out = out.transpose(1, 2).reshape(B, Lx, D)
        return self.norm(x + self.proj(out)), attn


class CrossFusionModel(nn.Module):
    def __init__(self, input_dim=1024, hidden_dim=128, heads=4, 
                 self_attn_depth=2, cross_attn_depth=1, dropout=0.2):
        super().__init__()
        self.reduce_dim = nn.Linear(input_dim, hidden_dim)
        self.phage_encoder = nn.ModuleList([
            nn.TransformerEncoderLayer(hidden_dim, heads, hidden_dim*2, batch_first=True)
            for _ in range(self_attn_depth)
        ])
        self.host_encoder = nn.ModuleList([
            nn.TransformerEncoderLayer(hidden_dim, heads, hidden_dim*2, batch_first=True)
            for _ in range(self_attn_depth)
        ])
        self.cross_attn_p2h = nn.ModuleList([
            EnhancedCrossAttention(hidden_dim, heads) for _ in range(cross_attn_depth)
        ])
        self.cross_attn_h2p = nn.ModuleList([
            EnhancedCrossAttention(hidden_dim, heads) for _ in range(cross_attn_depth)
        ])
        self.pool_proj = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU()
        )
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 2)
        )

    def forward(self, phage, host, phage_mask=None, host_mask=None,
                phage_enh=None, host_enh=None):
        phage = self.reduce_dim(phage)
        host = self.reduce_dim(host)
        if phage_enh is not None:
            phage = phage * (1 + 0.5 * phage_enh.unsqueeze(-1))
        if host_enh is not None:
            host = host * (1 + 0.5 * host_enh.unsqueeze(-1))
        for layer in self.phage_encoder:
            phage = layer(phage, src_key_padding_mask=phage_mask)
        for layer in self.host_encoder:
            host = layer(host, src_key_padding_mask=host_mask)
        phage_cross, host_cross = phage, host
        for c_p2h, c_h2p in zip(self.cross_attn_p2h, self.cross_attn_h2p):
            phage_cross, _ = c_p2h(phage_cross, host_cross, phage_mask, host_mask)
            host_cross, _ = c_h2p(host_cross, phage_cross, host_mask, phage_mask)
        phage_feat = self.pool_proj(torch.cat([phage.mean(1), phage_cross.mean(1)], dim=1))
        host_feat = self.pool_proj(torch.cat([host.mean(1), host_cross.mean(1)], dim=1))
        logits = self.classifier(torch.cat([phage_feat, host_feat], dim=1))
        return logits


class PHIDataset(Dataset):
    def __init__(self, pairs, phage_data, host_data):
        self.pairs = pairs
        self.phage_data = phage_data
        self.host_data = host_data
        
    def __len__(self):
        return len(self.pairs)
    
    def __getitem__(self, idx):
        phage_id, host_id, label = self.pairs[idx]
        p_info = self.phage_data[phage_id]
        h_info = self.host_data[host_id]
        return (
            p_info['embeddings'],
            h_info['embeddings'],
            p_info['mask'],
            h_info['mask'],
            p_info.get('enhancement', torch.zeros(1)),
            h_info.get('enhancement', torch.zeros(1)),
            torch.tensor(label, dtype=torch.long)
        )


def collate_fn(batch):
    phage, host, p_mask, h_mask, p_enh, h_enh, labels = zip(*batch)
    return (
        torch.stack(phage),
        torch.stack(host),
        torch.stack(p_mask),
        torch.stack(h_mask),
        torch.stack(p_enh),
        torch.stack(h_enh),
        torch.stack(labels)
    )


def main():
    # Paths
    data_dir = '/root/data3/PHAGE_HOST/Full_Benchmark/benchmark_VHDB2425_dataset'
    output_dir = '/root/data3/PhiMate_new/checkpoints'
    
    print("Loading data...")
    
    # Load embeddings
    with open(f'{data_dir}/consolidated_VHDB_processed_filtered_records.pkl', 'rb') as f:
        embeddings = pickle.load(f)
    
    # Load labels
    df = pd.read_csv(f'{data_dir}/data/2024_2025_VHDB_with_negatives.csv')
    print(f"Total pairs: {len(df)}")
    
    # Filter valid pairs
    phage_data = embeddings['phage_data']
    host_data = embeddings['host_data']
    
    valid_pairs = []
    for _, row in df.iterrows():
        if row['phage_id'] in phage_data and row['host_id'] in host_data:
            valid_pairs.append((row['phage_id'], row['host_id'], row['label']))
    
    print(f"Valid pairs: {len(valid_pairs)}")
    
    # Convert embeddings to tensors
    for pid in phage_data:
        if isinstance(phage_data[pid]['embeddings'], np.ndarray):
            phage_data[pid]['embeddings'] = torch.tensor(phage_data[pid]['embeddings'], dtype=torch.float32)
        if isinstance(phage_data[pid]['mask'], np.ndarray):
            phage_data[pid]['mask'] = torch.tensor(phage_data[pid]['mask'], dtype=torch.bool)
        if 'enhancement' in phage_data[pid] and isinstance(phage_data[pid]['enhancement'], np.ndarray):
            phage_data[pid]['enhancement'] = torch.tensor(phage_data[pid]['enhancement'], dtype=torch.float32)
    
    for hid in host_data:
        if isinstance(host_data[hid]['embeddings'], np.ndarray):
            host_data[hid]['embeddings'] = torch.tensor(host_data[hid]['embeddings'], dtype=torch.float32)
        if isinstance(host_data[hid]['mask'], np.ndarray):
            host_data[hid]['mask'] = torch.tensor(host_data[hid]['mask'], dtype=torch.bool)
        if 'enhancement' in host_data[hid] and isinstance(host_data[hid]['enhancement'], np.ndarray):
            host_data[hid]['enhancement'] = torch.tensor(host_data[hid]['enhancement'], dtype=torch.float32)
    
    # Split data (80/20)
    np.random.seed(42)
    indices = np.random.permutation(len(valid_pairs))
    train_size = int(0.8 * len(valid_pairs))
    train_indices = indices[:train_size]
    test_indices = indices[train_size:]
    
    train_pairs = [valid_pairs[i] for i in train_indices]
    test_pairs = [valid_pairs[i] for i in test_indices]
    
    print(f"Train: {len(train_pairs)}, Test: {len(test_pairs)}")
    
    train_dataset = PHIDataset(train_pairs, phage_data, host_data)
    test_dataset = PHIDataset(test_pairs, phage_data, host_data)
    
    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True, collate_fn=collate_fn)
    test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False, collate_fn=collate_fn)
    
    # Create model
    print("\nCreating model...")
    model = CrossFusionModel(input_dim=1024, hidden_dim=128, heads=4)
    model = model.to(device)
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Training
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.01)
    criterion = nn.CrossEntropyLoss()
    scaler = GradScaler()
    
    epochs = 50
    best_auc = 0
    
    print(f"\nTraining for {epochs} epochs...")
    
    for epoch in range(epochs):
        model.train()
        train_loss = 0
        
        pbar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{epochs}')
        for batch in pbar:
            phage, host, p_mask, h_mask, p_enh, h_enh, labels = batch
            
            phage = phage.to(device)
            host = host.to(device)
            p_mask = p_mask.to(device)
            h_mask = h_mask.to(device)
            p_enh = p_enh.to(device)
            h_enh = h_enh.to(device)
            labels = labels.to(device)
            
            optimizer.zero_grad()
            
            with autocast():
                logits = model(phage, host, p_mask, h_mask, p_enh, h_enh)
                loss = criterion(logits, labels)
            
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            
            train_loss += loss.item()
            pbar.set_postfix({'loss': f'{loss.item():.4f}'})
        
        avg_loss = train_loss / len(train_loader)
        
        # Evaluate
        model.eval()
        all_probs = []
        all_labels = []
        
        with torch.no_grad():
            for batch in test_loader:
                phage, host, p_mask, h_mask, p_enh, h_enh, labels = batch
                
                phage = phage.to(device)
                host = host.to(device)
                p_mask = p_mask.to(device)
                h_mask = h_mask.to(device)
                
                logits = model(phage, host, p_mask, h_mask)
                probs = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
                all_probs.extend(probs)
                all_labels.extend(labels.numpy())
        
        auc_score = roc_auc_score(all_labels, all_probs)
        precision, recall, _ = precision_recall_curve(all_labels, all_probs)
        aupr = auc(recall, precision)
        preds = (np.array(all_probs) > 0.5).astype(int)
        acc = accuracy_score(all_labels, preds)
        f1 = f1_score(all_labels, preds)
        
        print(f'Epoch {epoch+1}: Loss={avg_loss:.4f}, AUC={auc_score:.4f}, AUPR={aupr:.4f}, Acc={acc:.4f}, F1={f1:.4f}')
        
        if auc_score > best_auc:
            best_auc = auc_score
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'metrics': {'auc': auc_score, 'aupr': aupr, 'acc': acc, 'f1': f1},
                'model_config': {'input_dim': 1024, 'hidden_dim': 128, 'heads': 4}
            }, f'{output_dir}/best_model.pt')
            print(f'  -> Best model saved (AUC: {best_auc:.4f})')
    
    print(f"\nTraining complete! Best AUC: {best_auc:.4f}")
    
    # Save final model too
    torch.save({
        'epoch': epochs - 1,
        'model_state_dict': model.state_dict(),
        'metrics': {'auc': auc_score, 'aupr': aupr, 'acc': acc, 'f1': f1},
        'model_config': {'input_dim': 1024, 'hidden_dim': 128, 'heads': 4}
    }, f'{output_dir}/final_model.pt')
    print(f"Final model saved to {output_dir}/final_model.pt")


if __name__ == '__main__':
    main()
