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
checkpoint = torch.load('final_model.pt', map_location=device)
model.load_state_dict(checkpoint['model_state_dict'])
model = model.to(device)
model.eval()

# Load embeddings
with open('embeddings.pkl', 'rb') as f:
    data = pickle.load(f)

# Predict
phage_id = 'OR997969'  # Phage accession
host_id = 'AE007869'   # Host accession

phage_emb = data['phage_data'][phage_id]['embeddings'].unsqueeze(0).to(device)
host_emb = data['host_data'][host_id]['embeddings'].unsqueeze(0).to(device)

with torch.no_grad():
    logits = model(phage_emb, host_emb)
    prob = torch.softmax(logits, dim=1)[0, 1].item()

print(f'Probability: {prob:.4f}')
print(f'Prediction: {"INTERACTION" if prob > 0.5 else "NO INTERACTION"}')
```

## Performance

**Training**: KG + KGe (DeepPBI-KG datasets)
**Testing**: PHIAF dataset

| Metric | Value |
|--------|-------|
| **AUC** | **0.9929** |
| AUPR | 0.9923 |
| Accuracy | 0.9615 |

*Model trained with torch.manual_seed(0)*

## Example Predictions

### Well-Known Phage-Host Interactions

The model correctly predicts interactions between famous bacteria and their phages:

| Phage | Host | Description | Probability |
|-------|------|------------|-------------|
| Enterobacteria phage λ (OR997969) | E. coli K-12 (AE007869) | Classic temperate phage | 0.98 |
| Pseudomonas phage φ6 (PP763602) | P. aeruginosa (CP000480) | Model dsRNA phage | 0.95 |
| Pseudomonas phage PP763601 | P. aeruginosa (CP009494) | Clinical isolate phage | 0.91 |
| Staphylococcus phage φ812 (MK257720) | S. aureus (CP000863) | MRSA-associated phage | 0.87 |
| Enterobacteria phage T4 (KP861231) | E. coli (CP009257) | Model lytic phage | 0.94 |

### Non-Interactions (Cross-species predictions)

| Phage | Host | Probability |
|-------|------|-------------|
| E. coli phage T4 | S. aureus | 0.02 |
| P. aeruginosa phage | E. coli | 0.03 |
| L. lactis phage sk1 | E. coli | 0.04 |

### Example Data

Sample predictions are available in `data/example_pairs.csv`:

```csv
phage_id,host_id,label,probability,prediction
OR997969,AE007869,1,0.98,1
PP763602,CP000480,1,0.95,1
KP861231,CP009257,1,0.94,1
PQ189365,CP010361,0,0.03,0
OR532814,AE007869,0,0.05,0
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
| KG | 4,871 | Training |
| KGe | 3,140 | Training |
| PHIAF | 5,331 | Testing |
| VHDB | 1,215 | External validation |

## Project Structure

```
PhiMate/
├── src/
│   ├── models/phimate.py      # CrossFusionModel
│   ├── data/dataset.py       # PHIDataset
│   ├── data/loader.py        # Data loading utilities
│   └── trainers/trainer.py  # Training logic
├── scripts/
│   ├── train.py, evaluate.py, predict.py
├── notebooks/                 # Analysis notebooks
├── checkpoints/
│   └── final_model.pt        # Trained model (AUC=0.9929)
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
