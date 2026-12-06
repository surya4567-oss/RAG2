"""Reciprocal Rank Fusion (RRF) and candidate deduplication for hybrid retrieval."""

from typing import Dict, List, Optional
from src.observability.tracer import trace_stage
from src.retrieval.schemas import CandidateChunk


def reciprocal_rank_fusion(
    dense_candidates: List[CandidateChunk],
    sparse_candidates: List[CandidateChunk],
    k: int = 60,
    top_n: int = 50,
) -> List[CandidateChunk]:
    """Combine ranked results from dense and sparse retrieval using Reciprocal Rank Fusion."""
    with trace_stage(
        "rrf_fusion",
        attributes={"dense_count": len(dense_candidates), "sparse_count": len(sparse_candidates), "rrf_k": k},
    ) as span_rec:
        fused_scores: Dict[str, float] = {}
        dense_ranks: Dict[str, int] = {}
        sparse_ranks: Dict[str, int] = {}
        chunk_map: Dict[str, CandidateChunk] = {}

        # 1. Process dense candidates
        for rank, candidate in enumerate(dense_candidates, start=1):
            cid = candidate.chunk_id
            dense_ranks[cid] = rank
            fused_scores[cid] = fused_scores.get(cid, 0.0) + (1.0 / (k + rank))
            if cid not in chunk_map or len(candidate.text) > len(chunk_map[cid].text):
                chunk_map[cid] = candidate

        # 2. Process sparse candidates
        for rank, candidate in enumerate(sparse_candidates, start=1):
            cid = candidate.chunk_id
            sparse_ranks[cid] = rank
            fused_scores[cid] = fused_scores.get(cid, 0.0) + (1.0 / (k + rank))
            if cid not in chunk_map or len(candidate.text) > len(chunk_map[cid].text):
                chunk_map[cid] = candidate

        # 3. Sort by fused RRF score descending
        sorted_chunk_ids = sorted(
            fused_scores.keys(),
            key=lambda x: fused_scores[x],
            reverse=True,
        )

        fused_candidates: List[CandidateChunk] = []
        for final_rank, cid in enumerate(sorted_chunk_ids[:top_n], start=1):
            base = chunk_map[cid]
            # Create a clean fused copy with rank and score preservation
            fused_chunk = CandidateChunk(
                chunk_id=base.chunk_id,
                text=base.text,
                score=round(fused_scores[cid], 6),
                original_rank=final_rank,
                retrieval_route="hybrid",
                metadata=dict(base.metadata),
                dense_rank=dense_ranks.get(cid),
                sparse_rank=sparse_ranks.get(cid),
                rrf_score=round(fused_scores[cid], 6),
                rerank_score=None,
            )
            fused_candidates.append(fused_chunk)

        if span_rec is not None:
            span_rec.attributes["fused_count"] = len(fused_candidates)
        return fused_candidates


def multi_query_rrf(
    ranked_lists: List[List[CandidateChunk]],
    k: int = 60,
    top_n: int = 50,
) -> List[CandidateChunk]:
    """Fuse an arbitrary number of ranked candidate lists using Reciprocal Rank Fusion."""
    with trace_stage(
        "rrf_fusion",
        attributes={"num_lists": len(ranked_lists), "rrf_k": k},
    ) as span_rec:
        fused_scores: Dict[str, float] = {}
        chunk_map: Dict[str, CandidateChunk] = {}

        for ranked in ranked_lists:
            for rank, candidate in enumerate(ranked, start=1):
                cid = candidate.chunk_id
                fused_scores[cid] = fused_scores.get(cid, 0.0) + (1.0 / (k + rank))
                if cid not in chunk_map:
                    chunk_map[cid] = candidate

        sorted_ids = sorted(fused_scores.keys(), key=lambda x: fused_scores[x], reverse=True)
        fused: List[CandidateChunk] = []
        for new_rank, cid in enumerate(sorted_ids[:top_n], start=1):
            base = chunk_map[cid]
            fused.append(
                CandidateChunk(
                    chunk_id=base.chunk_id,
                    text=base.text,
                    score=round(fused_scores[cid], 6),
                    original_rank=new_rank,
                    retrieval_route="rag_fusion",
                    metadata=dict(base.metadata or {}),
                    dense_rank=base.dense_rank,
                    sparse_rank=base.sparse_rank,
                    rrf_score=round(fused_scores[cid], 6),
                    rerank_score=base.rerank_score,
                )
            )
        if span_rec is not None:
            span_rec.attributes["fused_count"] = len(fused)
        return fused
