# AxiomAI Retrieval Strategy Comparison (Synthetic Evaluation Fixture)

- **Dataset**: `sample_eval_dataset.json` (5 queries, 5 chunks)
- **Top-K**: `3`

| Strategy | Precision@K | Recall@K | MRR | nDCG@K | Context Precision | Avg Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `dense_only` | 0.3333 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 97.62 |
| `bm25_only` | 0.6333 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.84 |
| `bm25_dense_rrf` | 0.3333 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 91.84 |
| `bm25_dense_rrf_cross_encoder` | 0.3333 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 6040.86 |
