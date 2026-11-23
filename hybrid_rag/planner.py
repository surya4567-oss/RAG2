"""
Hybrid RAG Planner.
Implements the cascading threshold-gated decision logic between VanillaRAG and GraphRAG.
"""

import sys
import time
import logging
from pathlib import Path
from typing import Dict, Any, List, Optional
from dataclasses import dataclass, asdict

# Ensure workspace root is in sys.path
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from hybrid_rag.config import CONFIDENCE_THRESHOLD, TOP_N_EVIDENCE
from hybrid_rag.adapters import (
    VanillaRAGAdapter,
    GraphRAGAdapter,
    RetrievalEvidence,
)

logger = logging.getLogger("hybrid_rag.planner")


@dataclass
class PlannerDecisionTrace:
    """Detailed telemetry and audit log of the planning decision."""
    query: str
    threshold: float
    vanilla_scores: List[float]
    vanilla_max_score: float
    threshold_matched: bool
    escalated_to_graph: bool
    graph_scores: List[float]
    graph_max_score: float
    route_chosen: str
    decision_reasoning: str
    latency_ms: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class HybridRAGPlanner:
    """
    Hierarchical Confidence-Gated Hybrid RAG Planner.
    
    Workflow:
        (1) User Query
        (2) Query Vanilla RAG (Vector DB)
        (3) Receive Vanilla Scores -> Check 'Threshold matched?'
        (4) If No -> Escalate Query to Graph RAG
        (5) If Yes -> Route Top 'n' Chunks to Generation
    """

    def __init__(
        self,
        threshold: float = CONFIDENCE_THRESHOLD,
        top_n: int = TOP_N_EVIDENCE,
        vanilla_adapter: Optional[VanillaRAGAdapter] = None,
        graph_adapter: Optional[GraphRAGAdapter] = None,
    ):
        self.threshold = threshold
        self.top_n = top_n
        self.vanilla_adapter = vanilla_adapter or VanillaRAGAdapter()
        self.graph_adapter = graph_adapter or GraphRAGAdapter()

    async def initialize(self):
        """Pre-warm both retrieval adapters."""
        self.vanilla_adapter.initialize()
        await self.graph_adapter.initialize()

    def evaluate_confidence(self, candidates: List[RetrievalEvidence]) -> float:
        """Calculates peak confidence score from candidates."""
        if not candidates:
            return 0.0
        return max(c.score for c in candidates)

    def is_complex_relational_query(self, query: str) -> bool:
        """
        Detects whether the question demands multi-hop graph traversal or aggregation
        (e.g., 'most unstable', 'most failing', 'root causes across sprints').
        """
        q = query.lower()
        relational_keywords = [
            "most unstable",
            "most failing",
            "highest failure",
            "failure rate",
            "root cause analysis",
            "connected test cases",
            "found by execution",
            "linked defects",
            "cross module",
            "linked to",
            "connected to",
            "linked feature",
            "which feature",
            "what feature",
            "knowledge graph",
            "graph rag",
        ]
        return any(kw in q for kw in relational_keywords)

    async def execute_plan(self, query: str) -> Dict[str, Any]:
        """
        Executes the planning and routing workflow for the query.
        """
        start_time = time.perf_counter()
        logger.info(f"Hybrid Planner evaluating query: '{query}'")

        # Step 1 & 2: Query Vanilla RAG
        vanilla_candidates = self.vanilla_adapter.retrieve(query, limit=self.top_n * 2)
        vanilla_scores = [c.score for c in vanilla_candidates]
        vanilla_max = self.evaluate_confidence(vanilla_candidates)

        is_complex = self.is_complex_relational_query(query)
        threshold_matched = (vanilla_max >= self.threshold) and not is_complex

        graph_scores: List[float] = []
        graph_max = 0.0
        selected_evidence: List[RetrievalEvidence] = []
        route_chosen = "vanilla_rag"
        escalated_to_graph = False

        if threshold_matched:
            # FAST PATH: Vanilla RAG confidence is high
            selected_evidence = vanilla_candidates[:self.top_n]
            decision_reasoning = (
                f"Vanilla RAG score ({vanilla_max:.2f}) satisfies threshold ({self.threshold:.2f}). "
                "No graph escalation needed."
            )
            logger.info(f"✓ Fast path selected: {decision_reasoning}")

        else:
            # ESCALATION PATH: Query Graph RAG
            escalated_to_graph = True
            route_chosen = "graph_rag"
            reason_suffix = " (Complex relational query detected)" if is_complex else f" (Score {vanilla_max:.2f} < {self.threshold:.2f})"
            decision_reasoning = f"Escalated to GraphRAG{reason_suffix}. Traversed Knowledge Graph relationships."

            logger.info(f"⚡ Escalating to GraphRAG: {decision_reasoning}")
            graph_candidates = await self.graph_adapter.retrieve(query, limit=self.top_n)
            graph_scores = [c.score for c in graph_candidates]
            graph_max = self.evaluate_confidence(graph_candidates)
            selected_evidence = graph_candidates[:self.top_n]

        latency_ms = (time.perf_counter() - start_time) * 1000.0

        trace = PlannerDecisionTrace(
            query=query,
            threshold=self.threshold,
            vanilla_scores=vanilla_scores,
            vanilla_max_score=round(vanilla_max, 4),
            threshold_matched=threshold_matched,
            escalated_to_graph=escalated_to_graph,
            graph_scores=graph_scores,
            graph_max_score=round(graph_max, 4),
            route_chosen=route_chosen,
            decision_reasoning=decision_reasoning,
            latency_ms=round(latency_ms, 2),
        )

        return {
            "query": query,
            "route_chosen": route_chosen,
            "threshold_matched": threshold_matched,
            "escalated_to_graph": escalated_to_graph,
            "top_evidence": selected_evidence,
            "trace": trace.to_dict(),
        }
