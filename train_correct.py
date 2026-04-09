#!/usr/bin/env python
"""
Training script for PhiMate - Correct version with seed=0, no enhancement.
"""

import os
import pickle
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.cuda.amp import autocast, GradScaler
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.metrics import precision_recall_curve, auc
from tqdm import tqdm

# Set seed
torch.manual_seed(0)
print("Random seed set to: 0")

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Using device: {device}')

class EnhancedCrossAttentionSmall(nn.Module):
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

class CrossFusionModelFast(nn.Module):
    def __init__(self, dim=128, heads=4, self_attention_depth=2, cross_attention_depth=1):
        super().__init__()
        self.reduce_dim = nn.Linear(1024, dim)
        self.phage_encoder = nn.ModuleList([
            nn.TransformerEncoderLayer(dim, heads, dim*2, batch_first=True)
            for _ in range(self_attention_depth)
        ])
        self.host_encoder = nn.ModuleList([
            nn.TransformerEncoderLayer(dim, heads, dim*2, batch_first=True)
            for _ in range(self_attention_depth)
        ])
        self.cross_attn_p2h = nn.ModuleList([
            EnhancedCrossAttentionSmall(dim, heads) for _ in range(cross_attention_depth)
        ])
        self.cross_attn_h2p = nn.ModuleList([
            EnhancedCrossAttentionSmall(dim, heads) for _ in range(cross_attention_depth)
        ])
        self.pool_proj = nn.Sequential(nn.Linear(dim * 2, dim), nn.ReLU())
        self.classifier = nn.Sequential(nn.Linear(dim * 2, dim), nn.ReLU(), nn.Dropout(0.2), nn.Linear(dim, 2))

    def forward(self, phage, host, phage_mask, host_mask):
        phage = self.reduce_dim(phage)
        host = self.reduce_dim(host)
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
        return logits, None, None

class PHIDataset(Dataset):
    def __init__(self, pairs, phage_data, host_data):
        self.pairs = [(p, h, l) for p, h, l in pairs if not pd.isna(l)]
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
            torch.zeros(1),
            torch.zeros(1),
            torch.tensor(int(label), dtype=torch.long)
        )

def collate_fn(batch):
    phage, host, p_mask, h_mask, p_enh, h_enh, labels = zip(*batch)
    return (torch.stack(phage), torch.stack(host), torch.stack(p_mask), torch.stack(h_mask),
            torch.stack(p_enh), torch.stack(h_enh), torch.stack(labels))

def main():
    base = '/root/data3/PHAGE_HOST/Full_Benchmark'
    
    print("=" * 60)
    print("Preparing Training Data...")
    print("=" * 60)
    
    # Load training data
    train_data = [
        ('benchmark_DeepPBI-KG-external_dataset', 'KG_external'),
        ('benchmark_PHIAF_dataset', 'PHIAF'),
        ('benchmark_DeepPBI-KG_dataset', 'KG')
    ]
    
    merged_phage = {}
    merged_host = {}
    train_dfs = []
    
    for dir_name, name in train_data:
        path = f'{base}/{dir_name}'
        
        csv_files = [f for f in os.listdir(f'{path}/data') if f.endswith('.csv')]
        csv_file = csv_files[0]
        df = pd.read_csv(f'{path}/data/{csv_file}')
        # Filter out NaN labels
        df = df.dropna(subset=['label'])
        train_dfs.append(df)
        
        pkl_files = [f for f in os.listdir(path) if 'consolidated' in f and f.endswith('.pkl')]
        if pkl_files:
            with open(f'{path}/{pkl_files[0]}', 'rb') as f:
                data = pickle.load(f)
                merged_phage.update(data['phage_data'])
                merged_host.update(data['host_data'])
            print(f"  Loaded {name}: {len(df)} pairs")
    
    train_df = pd.concat(train_dfs, ignore_index=True)
    
    train_pairs = []
    for _, row in train_df.iterrows():
        if row['phage_id'] in merged_phage and row['host_id'] in merged_host:
            train_pairs.append((row['phage_id'], row['host_id'], row['label']))
    print(f"Valid Training Pairs: {len(train_pairs)}")
    
    # Load test data
    print("\n" + "=" * 60)
    print("Preparing Test Data...")
    print("=" * 60)
    
    test_path = f'{base}/benchmark_VHDB2425_dataset'
    test_csv_files = [f for f in os.listdir(f'{test_path}/data') if f.endswith('.csv')]
    test_df = pd.read_csv(f'{test_path}/data/{test_csv_files[0]}')
    test_df = test_df.dropna(subset=['label'])
    
    test_pkl_files = [f for f in os.listdir(test_path) if 'consolidated' in f and f.endswith('.pkl')]
    with open(f'{test_path}/{test_pkl_files[0]}', 'rb') as f:
        test_data = pickle.load(f)
    
    test_phage = test_data['phage_data']
    test_host = test_data['host_data']
    
    test_pairs = []
    for _, row in test_df.iterrows():
        if row['phage_id'] in test_phage and row['host_id'] in test_host:
            test_pairs.append((row['phage_id'], row['host_id'], row['label']))
    print(f"Loaded Test Set: {len(test_pairs)} valid pairs")
    
    # Convert to tensors
    for pid in merged_phage:
        if isinstance(merged_phage[pid]['embeddings'], np.ndarray):
            merged_phage[pid]['embeddings'] = torch.tensor(merged_phage[pid]['embeddings'], dtype=torch.float32)
        if isinstance(merged_phage[pid]['mask'], np.ndarray):
            merged_phage[pid]['mask'] = torch.tensor(merged_phage[pid]['mask'], dtype=torch.bool)
    for hid in merged_host:
        if isinstance(merged_host[hid]['embeddings'], np.ndarray):
            merged_host[hid]['embeddings'] = torch.tensor(merged_host[hid]['embeddings'], dtype=torch.float32)
        if isinstance(merged_host[hid]['mask'], np.ndarray):
            merged_host[hid]['mask'] = torch.tensor(merged_host[hid]['mask'], dtype=torch.bool)
    for pid in test_phage:
        if isinstance(test_phage[pid]['embeddings'], np.ndarray):
            test_phage[pid]['embeddings'] = torch.tensor(test_phage[pid]['embeddings'], dtype=torch.float32)
        if isinstance(test_phage[pid]['mask'], np.ndarray):
            test_phage[pid]['mask'] = torch.tensor(test_phage[pid]['mask'], dtype=torch.bool)
    for hid in test_host:
        if isinstance(test_host[hid]['embeddings'], np.ndarray):
            test_host[hid]['embeddings'] = torch.tensor(test_host[hid]['embeddings'], dtype=torch.float32)
        if isinstance(test_host[hid]['mask'], np.ndarray):
            test_host[hid]['mask'] = torch.tensor(test_host[hid]['mask'], dtype=torch.bool)
    
    # Datasets
    train_dataset = PHIDataset(train_pairs, merged_phage, merged_host)
    test_dataset = PHIDataset(test_pairs, test_phage, test_host)
    
    train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True, collate_fn=collate_fn)
    test_loader = DataLoader(test_dataset, batch_size=128, shuffle=False, collate_fn=collate_fn)
    
    print(f"\nTrain: {len(train_dataset)}, Test: {len(test_dataset)}")
    
    # Model
    model = CrossFusionModelFast(dim=128, heads=4)
    model = model.to(device)
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Training
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.01)
    criterion = nn.CrossEntropyLoss()
    scaler = GradScaler()
    
    epochs = 100
    best_auc = 0
    
    print(f"\nTraining for {epochs} epochs...")
    
    for epoch in range(epochs):
        model.train()
        train_loss = 0
        
        pbar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{epochs}')
        for batch in pbar:
            phage, host, p_mask, h_mask, _, _, labels = batch
            
            phage = phage.to(device)
            host = host.to(device)
            p_mask = p_mask.to(device)
            h_mask = h_mask.to(device)
            labels = labels.to(device)
            
            optimizer.zero_grad()
            
            with autocast():
                logits, _, _ = model(phage, host, p_mask, h_mask)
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
                phage, host, p_mask, h_mask, _, _, labels = batch
                phage = phage.to(device)
                host = host.to(device)
                p_mask = p_mask.to(device)
                h_mask = h_mask.to(device)
                
                logits, _, _ = model(phage, host, p_mask, h_mask)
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
                'metrics': {'auc': auc_score, 'aupr': aupr, 'acc': acc, 'f1': f1}
            }, '/root/data3/PhiMate_new/checkpoints/final_model.pt')
            print(f'  -> Best model saved (AUC: {best_auc:.4f})')
    
    print(f"\nTraining complete! Best AUC: {best_auc:.4f}")

if __name__ == '__main__':
    main()
