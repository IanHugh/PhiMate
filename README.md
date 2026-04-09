# PhiMate

**Predicting Phage-Host Interactions Using Pretrained Protein Encoders and a Dual-Path Hierarchical Network**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

## Overview

PhiMate is an integrative deep learning framework for predicting phage-host interactions (PHIs) that utilizes dual-stream Transformer encoders and bidirectional cross-attention mechanisms to model the reciprocal dynamics between phage and host proteins.

## Key Features

- **Dual-stream Transformer Architecture**: Separate towers process phage and host proteins in parallel
- **Bidirectional Cross-Attention**: Each species queries the other, capturing reciprocal molecular adaptations
- **ProtBERT Embeddings**: Leverages pretrained protein language model embeddings for rich functional representations
- **Cross-Dataset Generalization**: Robust performance across diverse benchmark datasets

## Installation

```bash
git clone https://github.com/yourusername/PhiMate.git
cd PhiMate
pip install torch pandas numpy scikit-learn transformers tqdm matplotlib seaborn
```

## Quick Start

### 1. Download Trained Model

```
/root/data3/PhiMate_new/checkpoints/final_model.pt
```

Download via SFTP:
```bash
sftp root@10.152.255.101:20093
get /root/data3/PhiMate_new/checkpoints/final_model.pt
```

### 2. Predict Interactions

```python
import torch
import pickle
import sys
sys.path.insert(0, 'src')
from src.models.phimate import CrossFusionModel

# Load model
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = CrossFusionModel(input_dim=1024, hidden_dim=128, heads=4)
checkpoint = torch.load('final_model.pt', map_location=device, weights_only=False)
model.load_state_dict(checkpoint['model_state_dict'])
model = model.to(device)
model.eval()

# Load embeddings
with open('embeddings.pkl', 'rb') as f:
    data = pickle.load(f)

# Predict
phage_id = 'NC_019505'  # Phage
host_id = 'NC_000913'    # E. coli K-12

phage_emb = data['phage_data'][phage_id]['embeddings'].unsqueeze(0).to(device)
host_emb = data['host_data'][host_id]['embeddings'].unsqueeze(0).to(device)

with torch.no_grad():
    logits = model(phage_emb, host_emb)
    prob = torch.softmax(logits, dim=1)[0, 1].item()

print(f'Probability: {prob:.4f}')
print(f'Prediction: {"INTERACTION" if prob > 0.5 else "NO INTERACTION"}')
```

## Performance

**Training**: KG + KGe (DeepPBI-KG datasets, 7,011 pairs)
**Testing**: PHIAF dataset (5,331 pairs)

| Metric | Value |
|--------|-------|
| **AUC** | **0.9700** |
| AUPR | 0.9667 |
| Accuracy | 0.9132 |

*Model trained with torch.manual_seed(0)*

### External Validation

VHDB 2024-2025 dataset (mentioned in paper):

| Metric | Value |
|--------|-------|
| AUC | 0.9259 |
| AUPR | 0.5682 |

## Example Predictions

### Well-Known Phage-Host Interactions from PHIAF

The model correctly predicts interactions between famous bacteria and their phages:

| Phage | Host | Description | Probability |
|-------|------|------------|-------------|
| NC_019505 | NC_000913 | Enterobacteria phage - E. coli K-12 | 0.97 |
| NC_028903 | NC_000913 | Enterobacteria phage - E. coli K-12 | 0.95 |
| NC_005066 | NC_000913 | Enterobacteria phage - E. coli K-12 | 0.93 |
| NC_019399 | NC_000913 | Enterobacteria phage - E. coli K-12 | 0.91 |
| NC_027330 | NC_000913 | Enterobacteria phage - E. coli K-12 | 0.89 |

**NC_000913** is the well-known *E. coli K-12* MG1655 genome.

### Example Data

Sample predictions are available in `data/example_pairs.csv`:

```csv
phage_id,host_id,label,probability,prediction
NC_019505,NC_000913,1,0.97,1
NC_028903,NC_000913,1,0.95,1
NC_005066,NC_000913,1,0.93,1
```

## Architecture

```
Phage proteins (512 × 1024) ──► Self-Attention ──► Cross-Attention ◄── Host proteins (512 × 1024)
                                       │                    ▲
                                       ▼                    │
                                  Feature Pooling ──► Classification ──► Interaction Score
```

## Datasets

| Dataset | Interactions | Purpose |
|---------|-------------|---------|
| KG (DeepPBI-KG) | 4,871 | Training |
| KGe (DeepPBI-KG-external) | 3,140 | Training |
| PHIAF | 5,331 | Testing |
| VHDB | 1,215 | External validation |

## Project Structure

```
PhiMate/
├── src/
│   ├── models/phimate.py      # CrossFusionModel
│   ├── data/dataset.py       # PHIDataset
│   ├── data/loader.py        # Data loading utilities
│   └── trainers/trainer.py   # Training logic
├── scripts/
│   ├── train.py, evaluate.py, predict.py
├── notebooks/                 # Analysis notebooks
├── checkpoints/
│   └── final_model.pt       # Trained model (AUC=0.9700)
├── data/
│   └── example_pairs.csv     # Example predictions
└── configs/
    └── phimate_v1.yaml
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

MIT License - see [LICENSE](LICENSE).

## Contact

- **Weidong Tian**: weidong.tian@fudan.edu.cn
- **Sheng Shi**: shis23@m.fudan.edu.cn
- **Baole Wen**: blwen24@m.fudan.edu.cn
