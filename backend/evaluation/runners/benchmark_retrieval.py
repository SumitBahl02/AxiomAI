import json
import tempfile
from pathlib import Path
from typing import Any

from langchain_core.documents import Document

from backend.app.retrieval.bm25_retriever import BM25Retriever
from backend.app.retrieval.hybrid_retriever import HybridRetriever
from backend.app.retrieval.reranker import CrossEncoderReranker
from backend.app.retrieval.vector_store import VectorStore
from backend.evaluation.metrics.retrieval_metrics import (
    evaluate_query_retrieval,
    summarize_strategy_metrics,
)
from backend.evaluation.schemas import EvalSample, StrategyBenchmarkResult

DEFAULT_DATASET = Path(__file__).resolve().parents[1] / "datasets" / "sample_eval_dataset.json"
DEFAULT_REPORT_DIR = Path(__file__).resolve().parents[1] / "reports"


def load_eval_samples(dataset_path: Path = DEFAULT_DATASET) -> list[EvalSample]:
    raw = json.loads(dataset_path.read_text(encoding="utf-8"))
    return [EvalSample(**row) for row in raw]


def run_benchmark(
    dataset_path: Path = DEFAULT_DATASET,
    report_dir: Path = DEFAULT_REPORT_DIR,
    k: int = 3,
    use_cross_encoder: bool = True,
    embeddings: Any | None = None,
) -> dict[str, Any]:
    """
    Benchmark 4 retrieval configurations over the exact same corpus & queries:
      1. dense_only
      2. bm25_only
      3. bm25_dense_rrf
      4. bm25_dense_rrf_cross_encoder
    """
    samples = load_eval_samples(dataset_path)
    corpus_docs: list[Document] = []
    seen_ids: set[str] = set()

    for sample in samples:
        for idx, ctx in enumerate(sample.reference_contexts):
            cid = (
                sample.relevant_chunk_ids[idx]
                if idx < len(sample.relevant_chunk_ids)
                else f"{sample.sample_id}_ctx_{idx}"
            )
            if cid in seen_ids:
                continue
            seen_ids.add(cid)
            corpus_docs.append(
                Document(
                    page_content=ctx,
                    metadata={
                        "chunk_id": cid,
                        "source": f"synthetic://{sample.sample_id}",
                        "page": 1,
                        "category": sample.category,
                    },
                )
            )

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
        tmp = Path(tmpdir)
        vector_store = VectorStore(
            persist_directory=str(tmp / "chroma"),
            collection_name="eval_benchmark",
            embeddings=embeddings,
        )
        bm25 = BM25Retriever(index_path=tmp / "bm25.pkl")
        vector_store.add_documents(corpus_docs)
        bm25.add_documents(corpus_docs, persist=True)

        reranker = CrossEncoderReranker(enabled=use_cross_encoder)
        hybrid = HybridRetriever(
            vector_store=vector_store,
            bm25_retriever=bm25,
            reranker=reranker,
        )

        configs = [
            ("dense_only", False, True, False),
            ("bm25_only", True, False, False),
            ("bm25_dense_rrf", True, True, False),
            ("bm25_dense_rrf_cross_encoder", True, True, True),
        ]

        summaries: list[StrategyBenchmarkResult] = []
        for strategy_name, use_bm25, use_dense, run_rerank in configs:
            per_query = []
            skipped = 0
            rerank_active = 0
            for sample in samples:
                trace = hybrid.retrieve_with_trace(
                    query=sample.query,
                    top_k=k,
                    use_bm25=use_bm25,
                    use_dense=use_dense,
                    use_reranker=run_rerank,
                )
                if trace.reranker_active:
                    rerank_active += 1
                retrieved_ids = [chunk.chunk_id for chunk in trace.final_chunks]
                metrics = evaluate_query_retrieval(
                    sample=sample,
                    retrieved_ids=retrieved_ids,
                    k=k,
                    latency_ms=trace.timings.total_ms,
                )
                if metrics is None:
                    skipped += 1
                else:
                    per_query.append(metrics)

            summaries.append(
                summarize_strategy_metrics(
                    strategy=strategy_name,
                    k=k,
                    per_query=per_query,
                    skipped_unlabeled=skipped,
                    reranker_active_count=rerank_active,
                )
            )

    report_dir.mkdir(parents=True, exist_ok=True)
    report_payload = {
        "dataset": str(dataset_path.name),
        "corpus_chunks": len(corpus_docs),
        "k": k,
        "results": [s.model_dump() for s in summaries],
    }
    json_path = report_dir / "retrieval_benchmark.json"
    json_path.write_text(json.dumps(report_payload, indent=2), encoding="utf-8")

    md_lines = [
        "# AxiomAI Retrieval Strategy Comparison (Synthetic Evaluation Fixture)",
        "",
        f"- **Dataset**: `{dataset_path.name}` ({len(samples)} queries, {len(corpus_docs)} chunks)",
        f"- **Top-K**: `{k}`",
        "",
        "| Strategy | Precision@K | Recall@K | MRR | nDCG@K | Context Precision | Avg Latency (ms) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for s in summaries:
        md_lines.append(
            f"| `{s.strategy}` | {s.avg_precision_at_k:.4f} | {s.avg_recall_at_k:.4f} | "
            f"{s.avg_mrr:.4f} | {s.avg_ndcg_at_k:.4f} | {s.avg_context_precision:.4f} | {s.avg_latency_ms:.2f} |"
        )
    md_path = report_dir / "retrieval_benchmark.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return report_payload


if __name__ == "__main__":
    output = run_benchmark()
    print(json.dumps(output, indent=2))
