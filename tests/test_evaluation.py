from backend.evaluation.metrics.retrieval_metrics import (
    evaluate_query_retrieval,
    mean_reciprocal_rank,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)
from backend.evaluation.runners.benchmark_retrieval import run_benchmark
from backend.evaluation.schemas import EvalSample


class _BenchmarkEmbeddings:
    KEYWORDS = ("9042", "angular", "momentum", "torque", "exothermic", "equilibrium", "bayes", "err-chroma-600")

    def _embed(self, text: str) -> list[float]:
        lower = text.lower()
        vec = [1.0 if kw in lower else 0.0 for kw in self.KEYWORDS]
        if sum(vec) == 0.0:
            vec[0] = 0.01
        return vec

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


def test_deterministic_retrieval_metrics():
    retrieved = ["c3", "c1", "c2", "c1"]  # includes duplicate c1
    relevant = {"c1", "c2"}

    assert precision_at_k(retrieved, relevant, k=3) == 2 / 3
    assert recall_at_k(retrieved, relevant, k=3) == 1.0
    assert mean_reciprocal_rank(retrieved, relevant) == 0.5
    assert 0.0 < ndcg_at_k(retrieved, relevant, k=3) < 1.0


def test_unlabeled_sample_is_skipped_not_passed():
    sample = EvalSample(
        sample_id="UNLABELED-1",
        query="What is entropy?",
        relevant_chunk_ids=[],
        reference_answer="Measure of disorder.",
    )
    assert evaluate_query_retrieval(sample, ["c1", "c2"], k=2) is None


def test_benchmark_runner_compares_four_strategies(tmp_path):
    report = run_benchmark(
        report_dir=tmp_path / "reports",
        k=3,
        use_cross_encoder=False,
        embeddings=_BenchmarkEmbeddings(),
    )
    strategies = [row["strategy"] for row in report["results"]]
    assert strategies == [
        "dense_only",
        "bm25_only",
        "bm25_dense_rrf",
        "bm25_dense_rrf_cross_encoder",
    ]
    assert (tmp_path / "reports" / "retrieval_benchmark.json").is_file()
    assert (tmp_path / "reports" / "retrieval_benchmark.md").is_file()
    rrf_row = report["results"][2]
    assert rrf_row["avg_recall_at_k"] >= 0.8
