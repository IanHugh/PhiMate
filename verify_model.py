#!/usr/bin/env python
"""Verify the model AUC on VHDB test set."""

import pickle
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import pandas as pd
from sklearn.metrics import roc_auc_score, precision_recall_curve, auc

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

print("Loading model...")
model = CrossFusionModel(input_dim=1024, hidden_dim=128, heads=4)
checkpoint = torch.load('/root/data3/PhiMate_new/checkpoints/final_model.pt', map_location='cpu')
print(f"Checkpoint keys: {checkpoint.keys()}")
if 'model_state_dict' in checkpoint:
    model.load_state_dict(checkpoint['model_state_dict'])
    print(f"Epoch: {checkpoint.get('epoch', 'unknown')}")
    print(f"Metrics: {checkpoint.get('metrics', {})}")
else:
    model.load_state_dict(checkpoint)
model = model.to(device)
model.eval()
print("Model loaded")

# Load embeddings
print("\nLoading embeddings...")
with open('/root/data3/PHAGE_HOST/Full_Benchmark/benchmark_VHDB2425_dataset/consolidated_VHDB_processed_filtered_records.pkl', 'rb') as f:
    embeddings = pickle.load(f)
print("Embeddings loaded")

# Load test data
print("\nLoading test data...")
df = pd.read_csv('/root/data3/PHAGE_HOST/Full_Benchmark/benchmark_VHDB2425_dataset/data/2024_2025_VHDB_with_negatives.csv')
print(f"Total pairs: {len(df)}")

# Filter valid pairs
phage_data = embeddings['phage_data']
host_data = embeddings['host_data']

valid_pairs = []
for _, row in df.iterrows():
    if row['phage_id'] in phage_data and row['host_id'] in host_data:
        valid_pairs.append((row['phage_id'], row['host_id'], row['label']))

print(f"Valid pairs: {len(valid_pairs)}")

# Convert to tensors
for pid in phage_data:
    if isinstance(phage_data[pid]['embeddings'], np.ndarray):
        phage_data[pid]['embeddings'] = torch.tensor(phage_data[pid]['embeddings'], dtype=torch.float32)
    if isinstance(phage_data[pid]['mask'], np.ndarray):
        phage_data[pid]['mask'] = torch.tensor(phage_data[pid]['mask'], dtype=torch.bool)

for hid in host_data:
    if isinstance(host_data[hid]['embeddings'], np.ndarray):
        host_data[hid]['embeddings'] = torch.tensor(host_data[hid]['embeddings'], dtype=torch.float32)
    if isinstance(host_data[hid]['mask'], np.ndarray):
        host_data[hid]['mask'] = torch.tensor(host_data[hid]['mask'], dtype=torch.bool)

# Evaluate
print("\nEvaluating on test set...")
all_probs = []
all_labels = []

for i, (phage_id, host_id, label) in enumerate(valid_pairs):
    p_info = phage_data[phage_id]
    h_info = host_data[host_id]
    
    phage_emb = p_info['embeddings'].unsqueeze(0).to(device)
    host_emb = h_info['embeddings'].unsqueeze(0).to(device)
    
    with torch.no_grad():
        logits = model(phage_emb, host_emb)
        prob = torch.softmax(logits, dim=1)[0, 1].item()
    
    all_probs.append(prob)
    all_labels.append(label)
    
    if (i + 1) % 1000 == 0:
        print(f"  Processed {i+1}/{len(valid_pairs)} samples")

# Calculate metrics
all_probs = np.array(all_probs)
all_labels = np.array(all_labels)

auc_score = roc_auc_score(all_labels, all_probs)
precision, recall, _ = precision_recall_curve(all_labels, all_probs)
aupr = auc(recall, precision)
preds = (all_probs > 0.5).astype(int)
acc = (preds == all_labels).mean()
f1 = 2 * (preds == all_labels).sum() / (len(all_labels) + (preds == all_labels).sum() - (preds == all_labels).sum())

print(f"\n{'='*50}")
print(f"TEST RESULTS")
print(f"{'='*50}")
print(f"AUC:  {auc_score:.4f}")
print(f"AUPR: {aupr:.4f}")
print(f"Acc:  {acc:.4f}")
print(f"{'='*50}")
