"""Tests for dynamic Query Decomposition, RAG-Fusion, Progressive Filter Relaxation, and Retrieval Evaluator."""

from typing import Any, Dict, List, Optional
from unittest.mock import MagicMock

from src.retrieval.config import RetrievalConfig
from src.retrieval.controller import QueryAdaptiveRetrievalController
from src.retrieval.query_decomposer import DynamicQueryProcessor
from src.retrieval.router import LLMQueryRouter
from src.retrieval.schemas import CandidateChunk, RetrievalMode, RetrievalRoute, RouterOutput


def test_comparison_query_decomposition_and_balanced_retrieval():
    router = LLMQueryRouter(config=RetrievalConfig(groq_api_key="", dynamic_mode=True))
    out = router.route("Compare Acme Corp vs Globex Corp")

    assert out.is_comparison is True
    assert out.sub_queries == ["Acme Corp", "Globex Corp"]
    assert out.strategy == RetrievalRoute.HYBRID

    mock_hybrid = MagicMock()
    mock_hybrid.retrieve.side_effect = [
        [CandidateChunk(chunk_id="c_acme", text="Acme Corp invoice INV-100", score=0.9, metadata={"vendor": "Acme Corp"})],
        [CandidateChunk(chunk_id="c_globex", text="Globex Corp invoice INV-200", score=0.88, metadata={"vendor": "Globex Corp"})],
    ]
    ctrl = QueryAdaptiveRetrievalController(
        config=RetrievalConfig(dynamic_mode=True, enable_retrieval_evaluator=False),
        hybrid_retriever=mock_hybrid,
    )
    chunks, assessment, telemetry = ctrl.execute_adaptive_retrieval("Compare Acme Corp vs Globex Corp", out)

    assert telemetry["query_decomposition_applied"] is True
    assert len(chunks) == 2
    assert {c.chunk_id for c in chunks} == {"c_acme", "c_globex"}

    # Also verify "Between X and Y, which..." decomposition with IDs
    out_between = router.route("Between defect BUG-000001 and BUG-000003, which record has a higher severity level?")
    assert out_between.is_comparison is True
    assert len(out_between.sub_queries) == 2
    assert "BUG-000001" in out_between.sub_queries[0]
    assert "BUG-000003" in out_between.sub_queries[1]


def test_rag_fusion_multi_query_rrf():
    router = LLMQueryRouter(config=RetrievalConfig(groq_api_key="", dynamic_mode=True, enable_rag_fusion=True))
    out = router.route("Explain checkout session timeout handling")

    assert out.is_comparison is False
    assert len(out.fusion_queries) >= 1

    mock_dense = MagicMock()
    mock_dense.retrieve.side_effect = [
        [
            CandidateChunk(chunk_id="c1", text="Checkout timeout after 30s", score=0.8),
            CandidateChunk(chunk_id="c2", text="Session token refresh", score=0.7),
        ],
        [
            CandidateChunk(chunk_id="c2", text="Session token refresh", score=0.85),
            CandidateChunk(chunk_id="c3", text="Gateway retry policy", score=0.75),
        ],
        [
            CandidateChunk(chunk_id="c2", text="Session token refresh", score=0.82),
        ],
    ]
    ctrl = QueryAdaptiveRetrievalController(
        config=RetrievalConfig(dynamic_mode=True, enable_retrieval_evaluator=False),
        hybrid_retriever=mock_dense,
    )
    chunks, assessment, telemetry = ctrl.execute_adaptive_retrieval("Explain checkout session timeout handling", out)

    assert telemetry["rag_fusion_applied"] is True
    assert len(chunks) >= 2
    # c2 appeared across all variations so RRF ranks it first
    assert chunks[0].chunk_id == "c2"


def test_progressive_filter_relaxation():
    calls: List[Optional[Dict[str, Any]]] = []

    def fake_retrieve(query: str, top_k=None, filters=None):
        calls.append(filters)
        # Tier 1 (strict AND with region + vendor) returns empty;
        # Tier 2 (after dropping 'region', keeping 'vendor') returns a hit
        if filters and "region" in filters:
            return []
        return [CandidateChunk(chunk_id="c_relaxed", text="Acme Corp invoice", score=0.9)]

    mock_hybrid = MagicMock()
    mock_hybrid.retrieve.side_effect = fake_retrieve

    ctrl = QueryAdaptiveRetrievalController(
        config=RetrievalConfig(dynamic_mode=True, enable_filter_relaxation=True, enable_retrieval_evaluator=False),
        hybrid_retriever=mock_hybrid,
    )
    router_out = RouterOutput(
        intent="Filtered lookup",
        strategy=RetrievalRoute.HYBRID,
        retrieval_mode=RetrievalMode.CONCEPTUAL,
        validated_filters={"region": "EMEA", "vendor": "Acme Corp"},
        reasoning="Test relaxation",
    )
    chunks, assessment, telemetry = ctrl.execute_adaptive_retrieval("invoices for Acme Corp", router_out)

    assert telemetry.get("filter_relaxation_applied") is True
    assert telemetry.get("filter_relaxation_tier") == "dropped_region"
    assert len(chunks) == 1
    assert chunks[0].chunk_id == "c_relaxed"


def test_retrieval_evaluator_rejects_low_rerank_scores():
    mock_dense = MagicMock()
    mock_dense.retrieve.return_value = [
        CandidateChunk(chunk_id="c_noise", text="Unrelated cafeteria menu", score=0.45),
    ]
    mock_reranker = MagicMock()
    mock_reranker.rerank.return_value = [
        CandidateChunk(chunk_id="c_noise", text="Unrelated cafeteria menu", score=0.45, rerank_score=-6.2),
    ]

    ctrl = QueryAdaptiveRetrievalController(
        config=RetrievalConfig(dynamic_mode=True, enable_retrieval_evaluator=True, reranker_min_score=-2.5),
        dense_retriever=mock_dense,
        reranker=mock_reranker,
    )
    router_out = RouterOutput(
        intent="Unanswerable query",
        strategy=RetrievalRoute.DENSE,
        retrieval_mode=RetrievalMode.CONCEPTUAL,
        reasoning="Test evaluator gate",
    )
    chunks, assessment, telemetry = ctrl.execute_adaptive_retrieval("What is the Mars rover battery voltage?", router_out)

    assert telemetry["retrieval_evaluator_rejected"] is True
    assert assessment.quality_status == "insufficient"
    assert assessment.is_sufficient is False
    assert chunks == []


def test_answer_generator_retries_on_transient_500(monkeypatch):
    import json
    from types import SimpleNamespace
    from src.retrieval.answer_generator import EvidenceGroundedAnswerGenerator
    from src.retrieval.schemas import RetrievalStatus

    monkeypatch.setattr("src.retrieval.answer_generator.time.sleep", lambda _s: None)

    mock_llm = MagicMock()
    mock_llm.invoke.side_effect = [
        RuntimeError("Internal Server Error (500)"),
        SimpleNamespace(
            content=json.dumps({
                "status": "answered",
                "answer": "Minimum rights for assigned duties.",
                "retrieval_route": "hybrid",
                "evidence": [{"chunk_id": "c1", "source_file": "SRS.pdf", "record_id": "SRS_P10", "supporting_text": "Minimum rights for assigned duties"}],
                "limitations": [],
            })
        ),
    ]

    gen = EvidenceGroundedAnswerGenerator(
        config=RetrievalConfig(generator_llm_provider="groq", groq_api_key="dummy"),
        llm=mock_llm,
    )
    res = gen.generate(
        question="What access principle governs Operator?",
        candidates=[CandidateChunk(chunk_id="c1", text="Operator: Minimum rights for assigned duties", score=0.9)],
        retrieval_route=RetrievalRoute.HYBRID,
    )

    assert mock_llm.invoke.call_count == 2
    assert res.status == RetrievalStatus.ANSWERED
    assert "Minimum rights" in res.answer


def test_unanswerable_refusal_standardization_and_grading():
    from evaluation.metrics.generation_metrics import GenerationMetricsEvaluator
    from src.retrieval.answer_generator import EvidenceGroundedAnswerGenerator
    from src.retrieval.schemas import RetrievalStatus

    gen = EvidenceGroundedAnswerGenerator(config=RetrievalConfig(groq_api_key=""))
    res = gen.generate(
        question="What is the title of defect BUG-999999?",
        candidates=[],
        retrieval_route=RetrievalRoute.HYBRID,
    )
    assert res.status == RetrievalStatus.INSUFFICIENT_EVIDENCE
    assert "Insufficient evidence in the provided dataset." in res.answer

    evaluator = GenerationMetricsEvaluator()
    scores = evaluator.evaluate_generation(
        query="What is the title of defect BUG-999999?",
        generated_answer=res.answer,
        expected_answer="Insufficient evidence in the provided dataset.",
        retrieved_contexts=[],
    )
    assert scores["faithfulness"] == 1.0
    assert scores["answer_relevancy"] == 1.0
    assert scores["answer_correctness"] == 1.0
