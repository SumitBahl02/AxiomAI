# Evaluation Dataset Annotation Guide

Each row in an evaluation dataset follows `EvalSample` (`backend/evaluation/schemas.py`):

- `sample_id`: Unique identifier (e.g., `SYN-01` for synthetic fixtures, `CORPUS-01` for manually annotated PDFs).
- `query`: Natural-language question or exact-keyword query.
- `relevant_chunk_ids`: Ground-truth `chunk_id` values present in the indexed corpus. Queries with an empty list are skipped in deterministic retrieval metrics rather than counted as passing.
- `reference_answer`: Verified ground-truth answer.
- `reference_contexts`: Optional source passages supporting the answer (used by RAGAS/LLM-as-a-Judge).
- `category`: Topic or query type (`exact_identifier`, `conceptual_physics`, `multi_hop`, etc.).
- `difficulty`: `easy`, `medium`, or `hard`.

> Note: `sample_eval_dataset.json` is a synthetic fixture for deterministic CI and offline strategy comparisons. Real JEE corpus evaluations should be annotated against actual ingested PDF `chunk_id`s without fabricating ground-truth scores.
