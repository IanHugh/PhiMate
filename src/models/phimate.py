"""
PhiMate: Cross-Fusion Model for Phage-Host Interaction Prediction

This module implements the dual-stream Transformer architecture with
bidirectional cross-attention for modeling phage-host protein interactions.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional, Dict, Any


class EnhancedCrossAttention(nn.Module):
    """
    Enhanced cross-attention module with multi-head attention.
    Enables cross-species information flow between phage and host proteins.
    """
    
    def __init__(self, dim: int = 128, heads: int = 4):
        super().__init__()
        self.heads = heads
        self.scale = (dim // heads) ** -0.5

        # Query, key-value projections
        self.to_q = nn.Linear(dim, dim)
        self.to_kv = nn.Linear(dim, dim * 2)
        self.proj = nn.Linear(dim, dim)
        self.norm = nn.LayerNorm(dim)

    def forward(
        self, 
        x: torch.Tensor, 
        context: torch.Tensor,
        x_mask: Optional[torch.Tensor] = None,
        context_mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: Query tensor (B, Lx, D)
            context: Key-Value tensor (B, Lc, D)
            x_mask: Mask for query (B, Lx)
            context_mask: Mask for context (B, Lc)
        
        Returns:
            output: Attention-updated tensor (B, Lx, D)
            attention: Attention weights (B, heads, Lx, Lc)
        """
        B, Lx, D = x.shape
        _, Lc, _ = context.shape

        # Compute queries, keys, values
        q = self.to_q(x).view(B, Lx, self.heads, -1).transpose(1, 2)
        kv = self.to_kv(context).view(B, Lc, self.heads, 2, -1).permute(3, 0, 2, 1, 4)
        k, v = kv[0], kv[1]

        # Compute attention scores
        attn = (q @ k.transpose(-2, -1)) * self.scale
        
        # Apply mask if provided
        if context_mask is not None:
            context_mask = context_mask.unsqueeze(1).unsqueeze(2)
            attn = attn.masked_fill(context_mask, float('-inf'))
        
        attn = attn.softmax(dim=-1)

        # Apply attention to values
        out = attn @ v
        out = out.transpose(1, 2).reshape(B, Lx, D)

        return self.norm(x + self.proj(out)), attn


class CrossFusionModelFast(nn.Module):
    """
    Dual-stream cross-fusion model for phage-host interaction prediction.
    
    Architecture:
    1. Dimensionality reduction from ProtBERT embedding dimension
    2. Self-attention encoding within each genome
    3. Bidirectional cross-attention between phage and host
    4. Feature pooling and classification
    """
    
    def __init__(
        self,
        input_dim: int = 1024,
        hidden_dim: int = 128,
        heads: int = 4,
        self_attention_depth: int = 2,
        cross_attention_depth: int = 1,
        dropout: float = 0.2
    ):
        super().__init__()
        self.hidden_dim = hidden_dim

        # Dimensionality reduction from ProtBERT dimension
        self.reduce_dim = nn.Linear(input_dim, hidden_dim)

        # Lightweight self-attention encoders for each genome
        self.phage_encoder = nn.ModuleList([
            nn.TransformerEncoderLayer(
                hidden_dim, heads, hidden_dim * 2, 
                batch_first=True, dropout=dropout
            )
            for _ in range(self_attention_depth)
        ])
        self.host_encoder = nn.ModuleList([
            nn.TransformerEncoderLayer(
                hidden_dim, heads, hidden_dim * 2,
                batch_first=True, dropout=dropout
            )
            for _ in range(self_attention_depth)
        ])

        # Cross-attention modules for bidirectional interaction
        self.cross_attn_p2h = nn.ModuleList([
            EnhancedCrossAttention(hidden_dim, heads) 
            for _ in range(cross_attention_depth)
        ])
        self.cross_attn_h2p = nn.ModuleList([
            EnhancedCrossAttention(hidden_dim, heads)
            for _ in range(cross_attention_depth)
        ])

        # Pooled feature projection
        self.pool_proj = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU()
        )

        # Classifier
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 2)
        )

    def forward(
        self,
        phage: torch.Tensor,
        host: torch.Tensor,
        phage_mask: Optional[torch.Tensor] = None,
        host_mask: Optional[torch.Tensor] = None,
        phage_enhancement: Optional[torch.Tensor] = None,
        host_enhancement: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            phage: Phage protein embeddings (B, Lp, 1024)
            host: Host protein embeddings (B, Lh, 1024)
            phage_mask: Padding mask for phage (B, Lp)
            host_mask: Padding mask for host (B, Lh)
            phage_enhancement: Domain enhancement factor for phage
            host_enhancement: Domain enhancement factor for host
        
        Returns:
            logits: Classification logits (B, 2)
            attn_p2h: Phage-to-host attention weights
            attn_h2p: Host-to-phage attention weights
        """
        # Step 1: Dimensionality reduction
        phage = self.reduce_dim(phage)
        host = self.reduce_dim(host)

        # Step 1.5: Apply domain enhancement scores if provided
        if phage_enhancement is not None:
            phage = phage * (1 + 0.5 * phage_enhancement.unsqueeze(-1))
        if host_enhancement is not None:
            host = host * (1 + 0.5 * host_enhancement.unsqueeze(-1))

        # Step 2: Self-attention encoding within each genome
        for layer in self.phage_encoder:
            phage = layer(phage, src_key_padding_mask=phage_mask)

        for layer in self.host_encoder:
            host = layer(host, src_key_padding_mask=host_mask)

        # Step 3: Bidirectional cross-attention
        phage_cross = phage
        host_cross = host
        attn_p2h_list = []
        attn_h2p_list = []
        
        for cross_attn_p2h, cross_attn_h2p in zip(
            self.cross_attn_p2h, self.cross_attn_h2p
        ):
            phage_cross, attn_p2h = cross_attn_p2h(
                phage_cross, host_cross, phage_mask, host_mask
            )
            host_cross, attn_h2p = cross_attn_h2p(
                host_cross, phage_cross, host_mask, phage_mask
            )
            attn_p2h_list.append(attn_p2h)
            attn_h2p_list.append(attn_h2p)

        # Use attention from the last layer
        attn_p2h = attn_p2h_list[-1]
        attn_h2p = attn_h2p_list[-1]

        # Step 4: Pooling and feature fusion
        phage_feat = self.pool_proj(
            torch.cat([phage.mean(1), phage_cross.mean(1)], dim=1)
        )
        host_feat = self.pool_proj(
            torch.cat([host.mean(1), host_cross.mean(1)], dim=1)
        )

        # Step 5: Classification
        logits = self.classifier(torch.cat([phage_feat, host_feat], dim=1))
        
        return logits, attn_p2h, attn_h2p

    def get_config(self) -> Dict[str, Any]:
        """Return model configuration."""
        return {
            'input_dim': 1024,
            'hidden_dim': self.hidden_dim,
            'heads': self.cross_attn_p2h[0].heads,
            'self_attention_depth': len(self.phage_encoder),
            'cross_attention_depth': len(self.cross_attn_p2h)
        }


def create_model(config: Dict[str, Any]) -> CrossFusionModelFast:
    """Factory function to create a PhiMate model from config."""
    return CrossFusionModelFast(
        input_dim=config.get('input_dim', 1024),
        hidden_dim=config.get('hidden_dim', 128),
        heads=config.get('heads', 4),
        self_attention_depth=config.get('self_attention_depth', 2),
        cross_attention_depth=config.get('cross_attention_depth', 1),
        dropout=config.get('dropout', 0.2)
    )
