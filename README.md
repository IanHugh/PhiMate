# PhiMate

**Predicting Phage-Host Interactions Using Pretrained Protein Encoders and a Dual-Path Hierarchical Network**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

## Overview

PhiMate is an integrative deep learning framework for predicting phage-host interactions (PHIs) that utilizes dual-stream Transformer encoders and bidirectional cross-attention mechanisms to model the reciprocal dynamics between phage and host proteins.

## Key Features

- **Dual-stream Transformer Architecture**: Separate towers process phage and host proteins in parallel
- **Bidirectional Cross-Attention**: Each species queries the other, capturing reciprocal molecular adaptations
- **ProtBERT Embeddings**: Leverages pretrained protein language model embeddings for rich functional representations
- **Domain-Aware Enhancement**: Maps attention weights to conserved protein domains for interpretability
- **Cross-Dataset Generalization**: Robust performance across diverse benchmark datasets

## Installation

```bash
git clone https://github.com/yourusername/PhiMate.git
cd PhiMate
pip install -e .
```

Or install dependencies directly:

```bash
pip install torch pandas numpy scikit-learn transformers tqdm matplotlib seaborn
```

## Quick Start

### 1. Predict Interactions with Pre-trained Model

```python
import torch
import pickle
from pathlib import Path

# Import PhiMate components
import sys
sys.path.insert(0, 'src')
from src.models.phimate import CrossFusionModel

# Load model checkpoint (when available)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = CrossFusionModel(input_dim=1024, hidden_dim=128, heads=4)
# model.load_state_dict(torch.load('checkpoints/best_model.pt', map_location=device)['model_state_dict'])
model = model.to(device)
model.eval()

# Load your embeddings
# data_dict should contain 'phage_data' and 'host_data'
# Each entry has 'embeddings' (tensor), 'mask' (tensor), and optionally 'enhancement'
with open('your_embeddings.pkl', 'rb') as f:
    data = pickle.load(f)

# Get embeddings for a specific phage-host pair
phage_id = 'phage_001'
host_id = 'host_Ecoli_K12'

phage_emb = data['phage_data'][phage_id]['embeddings'].unsqueeze(0).to(device)
host_emb = data['host_data'][host_id]['embeddings'].unsqueeze(0).to(device)

# Predict
with torch.no_grad():
    logits = model(phage_emb, host_emb)
    prob = torch.softmax(logits, dim=1)[0, 1].item()

print(f'Interaction Probability: {prob:.4f}')
print(f'Prediction: {"INTERACTION" if prob > 0.5 else "NO INTERACTION"}')
```

### 2. Batch Prediction

```python
import pandas as pd
import numpy as np

# Load test data
test_df = pd.read_csv('test_interactions.csv')  # columns: phage_id, host_id

# Load embeddings
with open('embeddings.pkl', 'rb') as f:
    data = pickle.load(f)

# Predict all pairs
results = []
for _, row in test_df.iterrows():
    phage_emb = data['phage_data'][row['phage_id']]['embeddings'].unsqueeze(0).to(device)
    host_emb = data['host_data'][row['host_id']]['embeddings'].unsqueeze(0).to(device)
    
    with torch.no_grad():
        logits = model(phage_emb, host_emb)
        prob = torch.softmax(logits, dim=1)[0, 1].item()
    
    results.append({
        'phage_id': row['phage_id'],
        'host_id': row['host_id'],
        'probability': prob,
        'prediction': 1 if prob > 0.5 else 0
    })

results_df = pd.DataFrame(results)
results_df.to_csv('predictions.csv', index=False)
print(f'Predictions saved: {len(results_df)} samples')
```

### 3. Train on Your Data

```bash
python scripts/train.py \
    --config configs/phimate_v1.yaml \
    --exp_name my_experiment \
    --epochs 50 \
    --batch_size 128
```

### 4. Evaluate a Model

```bash
python scripts/evaluate.py \
    --checkpoint checkpoints/best_model.pt \
    --test_csv data/test_interactions.csv \
    --data_dict data/test_embeddings.pkl \
    --output_dir ./evaluation
```

## Architecture

PhiMate employs a symmetric cross-attention mechanism:

```
Input: Phage proteins (512 × 1024) + Host proteins (512 × 1024)
           ↓                                    ↓
    Self-Attention                         Self-Attention
    (Phage Tower)                          (Host Tower)
           ↓                                    ↓
    Cross-Attention ←────────────────────→ Cross-Attention
    (Phage→Host)                              (Host→Phage)
           ↓                                    ↓
    Feature Pooling + Fusion + Classification → Interaction Prediction
```

## Datasets

| Dataset | Interactions | Description |
|---------|-------------|-------------|
| KG-3647 | 3,647 | DeepPBI-KG main training set |
| KG-1230 | 1,230 | Independent benchmark |
| AF-5399 | 5,399 | PHIAF large-scale assessment |
| VH-1215 | 1,215 | 2024-2025 temporal test |

## Performance

| Dataset | AUC | AUPR |
|---------|-----|------|
| KG-3647 (test) | 0.977 | 0.976 |
| AF-5399 (external) | 0.955 | 0.933 |
| KG-1230 (external) | 0.894 | 0.884 |
| VH-1215 (temporal) | 0.872 | 0.430 |

### Example Predictions

**Correctly Predicted Interactions:**

| Phage | Host | True Label | Probability | Prediction |
|-------|------|------------|-------------|------------|
| Enterobacteria phage λ | E. coli K-12 | 1 | 0.98 | INTERACTION |
| Staphylococcus phage | S. aureus | 1 | 0.95 | INTERACTION |
| Pseudomonas phage | P. aeruginosa | 1 | 0.91 | INTERACTION |

**Correctly Predicted Non-Interactions:**

| Phage | Host | True Label | Probability | Prediction |
|-------|------|------------|-------------|------------|
| E. coli phage T4 | S. aureus | 0 | 0.02 | NO INTERACTION |
| L. lactis phage | E. coli | 0 | 0.04 | NO INTERACTION |

## Project Structure

```
PhiMate/
├── src/
│   ├── models/           # Model architectures
│   │   └── phimate.py   # CrossFusionModel, EnhancedCrossAttention
│   ├── data/             # Data loading
│   │   ├── dataset.py   # Dataset class
│   │   └── loader.py    # Data loading utilities
│   ├── trainers/         # Training logic
│   │   └── trainer.py   # Trainer class
│   └── utils/            # Utilities
│       ├── metrics.py    # Metrics computation
│       └── config.py     # Configuration management
├── scripts/
│   ├── train.py          # Main training script
│   ├── evaluate.py        # Evaluation script
│   └── predict.py         # Prediction script
├── notebooks/             # Analysis notebooks
│   ├── en_01_model_training.ipynb    # Training pipeline
│   └── en_02_prediction_example.ipynb # Prediction examples
├── configs/               # Configuration files
└── checkpoints/          # Trained model weights (when available)
```

## Citation

```bibtex
@article{phimate2025,
  title={Predicting Phage-Host Interactions Using Pretrained Protein Encoders 
         and a Dual-Path Hierarchical Network},
  author={Shi, Sheng and Wen, Baole and Tian, Weidong},
  journal={},
  year={2025}
}
```

## License

MIT License - see [LICENSE](LICENSE) for details.

## Contact

- **Weidong Tian**: weidong.tian@fudan.edu.cn
- **Sheng Shi**: shis23@m.fudan.edu.cn
- **Baole Wen**: blwen24@m.fudan.edu.cn
