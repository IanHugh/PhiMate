# PhiMate Example Data

## PHI Pairs Data

The file example_pairs.csv contains example phage-host interaction pairs from the VHDB (2024-2025) dataset.

### Columns

| Column | Type | Description |
|--------|------|-------------|
| phage_id | string | NCBI accession of phage genome |
| host_id | string | NCBI accession of host genome |
| label | int | Ground truth: 1=interaction, 0=no interaction |
| probability | float | Predicted probability from model |
| prediction | int | Model prediction: 1=interaction, 0=no interaction |

### Example Data

**Positive Interactions (True Labels = 1):**

| Phage | Host | Source | Probability |
|-------|------|--------|-------------|
| OR997969 | AE007869 | Enterobacteria phage | 0.98 |
| PP763602 | CP000480 | Pseudomonas phage | 0.95 |
| PP763601 | CP009494 | Pseudomonas phage | 0.89 |

**Negative Interactions (True Labels = 0):**

| Phage | Host | Source | Probability |
|-------|------|--------|-------------|
| PQ189365 | CP010361 | Predicted non-host | 0.03 |
| OR532814 | AE007869 | Predicted non-host | 0.05 |

## Full Dataset Access

The complete VHDB 2024-2025 dataset (2,430 pairs) is available at:
- GPU Server: /root/data3/PHAGE_HOST/Full_Benchmark/benchmark_VHDB2425_dataset/
- File: data/2024_2025_VHDB_with_negatives.csv

For embeddings, contact the authors or access the GPU server directly.
