"""Dynamic query decomposition (comparisons), RAG-Fusion multi-query generation, and schema discovery."""

import json
import re
from typing import Any, Dict, List, Optional, Set, Tuple

from langchain_core.messages import HumanMessage, SystemMessage
from qdrant_client import QdrantClient

from src.ingestion.logging_config import logger


_STOPWORDS = {
    "what", "is", "are", "was", "were", "the", "a", "an", "of", "in", "on", "at",
    "to", "for", "with", "about", "how", "why", "when", "where", "which", "who",
    "explain", "describe", "tell", "me", "give", "details", "show", "find", "list",
    "can", "you", "does", "do", "did", "and", "or", "between", "compare", "versus",
}


class DynamicQueryProcessor:
    """Domain-agnostic query decomposer, RAG-Fusion generator, and Qdrant payload schema inspector."""

    _COMPARISON_PATTERNS = [
        # "compare X and Y" / "compare X vs Y" / "compare X with Y" / "compare X to Y"
        re.compile(
            r"\bcompare\s+(.+?)\s+(?:and|vs\.?|versus|with|to)\s+(.+?)(?:[?.!]|$)",
            re.IGNORECASE,
        ),
        # "difference(s) between X and Y"
        re.compile(
            r"\bdifferences?\s+between\s+(.+?)\s+(?:and|vs\.?|versus)\s+(.+?)(?:[?.!]|$)",
            re.IGNORECASE,
        ),
        # "X vs Y" / "X versus Y"
        re.compile(
            r"^(.+?)\s+(?:vs\.?|versus)\s+(.+?)(?:[?.!]|$)",
            re.IGNORECASE,
        ),
        # "between X and Y, ..."
        re.compile(
            r"\bbetween\s+(.+?)\s+(?:and|vs\.?|versus)\s+([^,?.!]+)",
            re.IGNORECASE,
        ),
    ]

    @classmethod
    def detect_and_decompose_comparison(
        cls,
        question: str,
        llm: Optional[Any] = None,
    ) -> Tuple[bool, List[str]]:
        """Detect comparison queries and decompose them into independent atomic sub-queries."""
        q = (question or "").strip()
        if not q:
            return False, []

        # 1. Fast deterministic comparison pattern matching
        for pattern in cls._COMPARISON_PATTERNS:
            m = pattern.search(q)
            if m:
                left = m.group(1).strip(" ,:;\"'")
                right = m.group(2).strip(" ,:;\"'")
                if left and right and left.lower() != right.lower():
                    return True, [left, right]

        # 2. Check comparison cue words + LLM decomposition if available
        q_lower = q.lower()
        has_cue = any(
            cue in q_lower
            for cue in ("compare", "comparison", "difference between", "differences between", " vs ", " versus ", "better than")
        )
        if not has_cue:
            return False, []

        if llm is not None:
            try:
                sys_msg = SystemMessage(
                    content=(
                        "Decompose the user's comparison question into 2 to 4 independent, "
                        "self-contained search queries (one per entity/item being compared). "
                        'Return ONLY a JSON array of strings, e.g. ["entity A details", "entity B details"].'
                    )
                )
                hum_msg = HumanMessage(content=q)
                resp = llm.invoke([sys_msg, hum_msg])
                raw = str(getattr(resp, "content", resp)).strip()
                match = re.search(r"\[.*\]", raw, re.DOTALL)
                if match:
                    parsed = json.loads(match.group(0))
                    cleaned = [str(s).strip() for s in parsed if str(s).strip()]
                    if len(cleaned) >= 2:
                        return True, cleaned[:4]
            except Exception as exc:
                logger.debug(f"LLM comparison decomposition fallback: {exc}")

        return False, []

    @classmethod
    def generate_rag_fusion_queries(
        cls,
        question: str,
        num_queries: int = 3,
        llm: Optional[Any] = None,
    ) -> List[str]:
        """Generate diverse query variations for RAG-Fusion multi-query retrieval."""
        q = (question or "").strip()
        if not q or num_queries <= 0:
            return []

        if llm is not None:
            try:
                sys_msg = SystemMessage(
                    content=(
                        f"Generate {num_queries} diverse, concise search query variations "
                        "to retrieve relevant documents for the user's question from different angles. "
                        'Return ONLY a JSON array of strings.'
                    )
                )
                hum_msg = HumanMessage(content=q)
                resp = llm.invoke([sys_msg, hum_msg])
                raw = str(getattr(resp, "content", resp)).strip()
                match = re.search(r"\[.*\]", raw, re.DOTALL)
                if match:
                    parsed = json.loads(match.group(0))
                    variations = [
                        str(s).strip()
                        for s in parsed
                        if str(s).strip() and str(s).strip().lower() != q.lower()
                    ]
                    if variations:
                        return variations[:num_queries]
            except Exception as exc:
                logger.debug(f"LLM RAG-Fusion query generation fallback: {exc}")

        # Deterministic fallback: keyword-focused & normalized phrasing variations
        tokens = re.findall(r"[a-zA-Z0-9_-]+", q)
        keywords = [t for t in tokens if t.lower() not in _STOPWORDS and len(t) > 1]
        variations: List[str] = []

        if keywords:
            kw_query = " ".join(keywords)
            if kw_query.lower() != q.lower():
                variations.append(kw_query)
            if len(keywords) >= 3:
                # Reversed / core-noun emphasis variation for sparse + dense diversity
                variations.append(" ".join(reversed(keywords[:5])))

        return variations[:num_queries]

    @staticmethod
    def discover_collection_metadata_schema(
        client: QdrantClient,
        collection_name: str,
        sample_size: int = 50,
    ) -> Dict[str, Set[Any]]:
        """Inspect Qdrant payloads dynamically to discover available filter keys & sample values."""
        schema: Dict[str, Set[Any]] = {}
        try:
            points, _ = client.scroll(
                collection_name=collection_name,
                limit=sample_size,
                with_payload=True,
                with_vectors=False,
            )
            for pt in points:
                payload = pt.payload or {}
                meta = payload.get("metadata") if isinstance(payload.get("metadata"), dict) else payload
                for k, v in meta.items():
                    if k in ("page_content", "text", "content_hash", "ingestion_timestamp"):
                        continue
                    if isinstance(v, (str, int, float, bool)):
                        bucket = schema.setdefault(k, set())
                        if len(bucket) < 50:
                            bucket.add(v)
        except Exception as exc:
            logger.debug(f"Dynamic schema discovery skipped: {exc}")
        return schema
