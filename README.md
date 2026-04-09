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
pip install torch pandas numpy scikit-learn transformers
pip install tqdm matplotlib seaborn
```

## Quick Start

### 1. Predict Interactions with Pre-trained Model

```python
import sys
sys.path.insert(0, 'src')

from src.models.phimate import create_model
from src.data.dataset import ConsolidatedFastPhageHostDataset
from src.utils.metrics import compute_metrics
import pickle
import torch

# Load model checkpoint
checkpoint = torch.load('checkpoints/best_model.pt', map_location='cpu')
model = create_model(checkpoint['model_config'])
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

# Prepare your data
# data_dict should contain 'phage_data' and 'host_data' with 'embeddings' and 'mask'
with open('your_data.pkl', 'rb') as f:
    data_dict = pickle.load(f)

# Create dataset
test_df = pd.read_csv('your_interactions.csv')  # columns: phage_id, host_id
dataset = ConsolidatedFastPhageHostDataset(test_df, data_dict)

# Predict
with torch.no_grad():
    # ... (see scripts/predict.py for full implementation)
    probabilities = model(...)

# Get predictions
predictions = (probabilities > 0.5).astype(int)
```

### 2. Train on Your Data

```bash
python scripts/train.py \
    --config configs/phimate_v1.yaml \
    --exp_name my_experiment \
    --epochs 50 \
    --batch_size 128
```

### 3. Evaluate a Model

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
│   ├── evaluate.py       # Evaluation script
│   └── predict.py        # Prediction script
├── configs/               # Configuration files
├── notebooks/             # Analysis notebooks
└── data/                  # Data directory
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
