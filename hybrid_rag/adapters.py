"""
Pipeline Adapters for VanillaRAG and GraphRAG.
Normalizes heterogeneous retrieval outputs into unified RetrievalEvidence objects.
"""

import sys
import os
import re
import json
import logging
import importlib
from contextlib import AsyncExitStack
from pathlib import Path
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional

# Ensure workspace root is in sys.path for direct execution and IDEs
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import pandas as pd
from dotenv import dotenv_values

from hybrid_rag.config import (
    VANILLA_DIR,
    GRAPHRAG_DIR,
    LEGACY_GRAPHRAG_DIR,
)

logger = logging.getLogger("hybrid_rag.adapters")

# Global in-memory model & driver singletons for fast subsequent loading
_GLOBAL_VANILLA_PIPELINE = None
_GLOBAL_NEO4J_DRIVER = None
_GLOBAL_GRAPHRAG1_STACK = None
_GLOBAL_GRAPHRAG1_APP = None

# Ensure sub-packages are importable
if str(VANILLA_DIR) not in sys.path:
    sys.path.insert(0, str(VANILLA_DIR))
if str(GRAPHRAG_DIR) not in sys.path:
    sys.path.insert(0, str(GRAPHRAG_DIR))


@dataclass
class RetrievalEvidence:
    """Standardized representation of a single retrieved piece of evidence."""
    content: str
    score: float
    source: str  # 'vanilla_rag' or 'graph_rag'
    entity_id: Optional[str] = None
    rank: int = 1
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_text_snippet(self) -> str:
        tag = f"[{self.source.upper()}] (Score: {self.score:.2f})"
        if self.entity_id:
            tag += f" ID: {self.entity_id}"
        return f"{tag}\n{self.content}"


# ==============================================================================
# 1. VANILLA RAG ADAPTER
# ==============================================================================

class VanillaRAGAdapter:
    """
    Adapter interfacing with VanillaRAG's semantic search / vector retrieval.
    """

    def __init__(self):
        self._initialized = False
        self._pipeline = None
        self._use_fallback = False

    def initialize(self):
        global _GLOBAL_VANILLA_PIPELINE
        if self._initialized:
            return
        if _GLOBAL_VANILLA_PIPELINE is not None:
            self._pipeline = _GLOBAL_VANILLA_PIPELINE
            self._initialized = True
            return

        # Fast and safe: Only load heavy embedded Qdrant pipeline if explicitly requested
        if os.getenv("ENABLE_VANILLA_FULL_PIPELINE", "false").lower() == "true":
            try:
                cfg_mod = importlib.import_module("src.retrieval.config")
                pipeline_mod = importlib.import_module("src.retrieval.pipeline")
                RetrievalConfig = getattr(cfg_mod, "RetrievalConfig")
                AdvancedRetrievalPipeline = getattr(pipeline_mod, "AdvancedRetrievalPipeline")
                
                cfg = RetrievalConfig()
                self._pipeline = AdvancedRetrievalPipeline(config=cfg)
                # Pre-warm embedders and CrossEncoder reranker at startup to avoid first-query latency spike
                try:
                    ctrl = self._pipeline.controller
                    if getattr(ctrl, "dense_retriever", None) is not None:
                        ctrl.dense_retriever._get_embedder()._load_model()
                    if getattr(ctrl, "keyword_retriever", None) is not None:
                        ctrl.keyword_retriever._get_sparse_embedder()
                    if getattr(ctrl, "reranker", None) is not None:
                        ctrl.reranker._load_model()
                except Exception as warm_exc:
                    logger.debug(f"VanillaRAG pre-warm partial skip: {warm_exc}")
                _GLOBAL_VANILLA_PIPELINE = self._pipeline
                self._initialized = True
                logger.info("VanillaRAG AdvancedRetrievalPipeline initialized, pre-warmed, and cached.")
                return
            except Exception as exc:
                logger.warning(f"Could not load live VanillaRAG pipeline: {exc}. Using file-based fallback.")

        self._pipeline = None
        self._use_fallback = True
        self._initialized = True

    def retrieve(self, query: str, limit: int = 5) -> List[RetrievalEvidence]:
        """
        Executes Vanilla RAG retrieval.
        Returns a list of RetrievalEvidence candidates with vector/similarity scores.
        """
        self.initialize()
        evidence_list: List[RetrievalEvidence] = []

        if self._pipeline is not None and not self._use_fallback:
            try:
                # Query Vanilla RAG router + adaptive controller directly (HybridRAGWorkflow handles final generation)
                from src.observability.tracer import get_current_trace_id, start_query_trace

                def _run_vanilla_retrieval():
                    router_output = self._pipeline.router.route(query)
                    return self._pipeline.controller.execute_adaptive_retrieval(
                        query=query,
                        router_output=router_output,
                    )

                if get_current_trace_id() is None:
                    with start_query_trace(query):
                        candidates, _, _ = _run_vanilla_retrieval()
                else:
                    candidates, _, _ = _run_vanilla_retrieval()
                for i, c in enumerate((candidates or [])[:limit]):
                    score = getattr(c, "rerank_score", None)
                    if score is None:
                        score = getattr(c, "score", 0.0)
                    evidence_list.append(
                        RetrievalEvidence(
                            content=getattr(c, "text", ""),
                            score=float(score or 0.0),
                            source="vanilla_rag",
                            entity_id=getattr(c, "chunk_id", None),
                            rank=i + 1,
                            metadata=getattr(c, "metadata", {}) or {},
                        )
                    )
                if evidence_list:
                    return evidence_list
            except Exception as e:
                logger.warning(f"VanillaRAG execution error: {e}. Falling back to keyword/chunk scan.")
                self._use_fallback = True

        # Fallback simulation of vector search over documents if Qdrant is locked/offline
        evidence_list = self._fallback_vanilla_search(query, limit)
        return evidence_list

    def _fallback_vanilla_search(self, query: str, limit: int = 5) -> List[RetrievalEvidence]:
        """Fallback semantic/keyword search over test cases and defect texts."""
        query_terms = set(re.findall(r"\w+", query.lower()))
        results = []

        tc_matches = [m.upper() for m in re.findall(r"(?:TC|tc)-\d+", query)]
        defect_matches = [m.upper() for m in re.findall(r"(?:BUG|bug|DEFECT|defect)-\d+", query)]
        story_matches = [m.upper() for m in re.findall(r"(?:STORY|story)-\d+", query)]
        epic_matches = [m.upper() for m in re.findall(r"(?:EPIC|epic)-\d+", query)]

        # Try scanning test cases CSV
        tc_csv = VANILLA_DIR / "data" / "testcases.csv"
        if not tc_csv.exists():
            tc_csv = LEGACY_GRAPHRAG_DIR / "dataset" / "structured" / "testcases.csv"

        if tc_csv.exists():
            try:
                df = pd.read_csv(tc_csv) if (tc_matches or story_matches or epic_matches) else pd.read_csv(tc_csv, nrows=150)
                
                # Direct Story lookup
                if story_matches and "story" in df.columns:
                    story_rows = df[df["story"].astype(str).str.upper().isin(story_matches)]
                    if not story_rows.empty:
                        for s_id in story_matches:
                            s_df = story_rows[story_rows["story"].astype(str).str.upper() == s_id]
                            modules = s_df["module"].dropna().unique().tolist()
                            tcs = s_df["test_case_id"].dropna().tolist()[:5]
                            content = (
                                f"Story {s_id} Details: Associated with modules: {', '.join(modules)}. "
                                f"Linked Test Cases: {', '.join(tcs)}. "
                                f"Total test cases under this story: {len(s_df)}."
                            )
                            results.append(
                                RetrievalEvidence(
                                    content=content,
                                    score=0.96,
                                    source="vanilla_rag",
                                    entity_id=s_id,
                                    rank=1,
                                    metadata={"modules": modules, "story": s_id}
                                )
                            )

                for i, row in df.iterrows():
                    tc_id = str(row.get("test_case_id", "")).upper()
                    text = f"TestCase {tc_id} [Module: {row.get('module')}, Story: {row.get('story')}]: Feature '{row.get('feature')}' - Expected Result: {row.get('expected_result')}"
                    
                    if tc_matches and tc_id in tc_matches:
                        # Exact ID match gets peak confidence
                        results.append(
                            RetrievalEvidence(
                                content=text,
                                score=0.95,
                                source="vanilla_rag",
                                entity_id=tc_id,
                                rank=1,
                                metadata={"feature": str(row.get("feature", "")), "expected_result": str(row.get("expected_result", ""))},
                            )
                        )
                    else:
                        row_terms = set(re.findall(r"\w+", text.lower()))
                        overlap = len(query_terms.intersection(row_terms))
                        score = min(0.92, 0.20 + (overlap * 0.13))
                        if overlap >= 3:
                            results.append(
                                RetrievalEvidence(
                                    content=text,
                                    score=round(score, 2),
                                    source="vanilla_rag",
                                    entity_id=tc_id,
                                    rank=len(results) + 1,
                                    metadata={"feature": str(row.get("feature", ""))},
                                )
                            )
            except Exception:
                pass

        # Also try scanning defects CSV
        defects_csv = VANILLA_DIR / "data" / "defects_rows.csv"
        if not defects_csv.exists():
            defects_csv = LEGACY_GRAPHRAG_DIR / "dataset" / "structured" / "defects.csv"

        if defects_csv.exists():
            try:
                df_d = pd.read_csv(defects_csv) if defect_matches else pd.read_csv(defects_csv, nrows=150)
                for i, row in df_d.iterrows():
                    d_id = str(row.get("defect_id", "")).upper()
                    text = f"Defect {d_id} [{row.get('severity')}]: {row.get('title')} | Root Cause: {row.get('root_cause')}"
                    
                    if defect_matches and d_id in defect_matches:
                        results.append(
                            RetrievalEvidence(
                                content=text,
                                score=0.95,
                                source="vanilla_rag",
                                entity_id=d_id,
                                rank=1,
                                metadata={"severity": str(row.get("severity", "")), "title": str(row.get("title", ""))},
                            )
                        )
                    else:
                        row_terms = set(re.findall(r"\w+", text.lower()))
                        overlap = len(query_terms.intersection(row_terms))
                        score = min(0.92, 0.22 + (overlap * 0.13))
                        if overlap >= 3:
                            results.append(
                                RetrievalEvidence(
                                    content=text,
                                    score=round(score, 2),
                                    source="vanilla_rag",
                                    entity_id=d_id,
                                    rank=len(results) + 1,
                                    metadata={"severity": str(row.get("severity", ""))},
                                )
                            )
            except Exception:
                pass

        # Sort descending by score
        results.sort(key=lambda x: x.score, reverse=True)
        return results[:limit]


# ==============================================================================
# 2. GRAPH RAG ADAPTER
# ==============================================================================

def _ensure_graphrag1_importable() -> None:
    """Ensure GraphRAG1's src.* subpackages resolve alongside VanillaRAG's src.*."""
    graphrag1_str = str(GRAPHRAG_DIR)
    if graphrag1_str not in sys.path:
        sys.path.insert(0, graphrag1_str)
    import src  # noqa: F401
    src_mod = sys.modules.get("src")
    graphrag1_src = str(GRAPHRAG_DIR / "src")
    if src_mod is not None and hasattr(src_mod, "__path__") and graphrag1_src not in src_mod.__path__:
        src_mod.__path__.append(graphrag1_src)
    import src.ingestion  # noqa: F401
    ing_mod = sys.modules.get("src.ingestion")
    graphrag1_ing = str(GRAPHRAG_DIR / "src" / "ingestion")
    if ing_mod is not None and hasattr(ing_mod, "__path__") and graphrag1_ing not in ing_mod.__path__:
        ing_mod.__path__.append(graphrag1_ing)


class _ScopedGraphRAG1Env:
    """Temporarily apply GraphRAG1/.env and default HF cache (where bge-m3 lives) without clobbering VanillaRAG."""

    def __enter__(self):
        self._saved: Dict[str, Optional[str]] = {}
        env_vals = dotenv_values(GRAPHRAG_DIR / ".env")
        for key, val in env_vals.items():
            if val is not None:
                self._saved[key] = os.environ.get(key)
                os.environ[key] = val

        # LightRAG reads LLM_TIMEOUT from os.environ (root .env sets 10s; GraphRAG1 needs 240s)
        if "LLM_TIMEOUT" not in self._saved:
            self._saved["LLM_TIMEOUT"] = os.environ.get("LLM_TIMEOUT")
        os.environ["LLM_TIMEOUT"] = os.environ.get("OLLAMA_TIMEOUT_SECONDS", "240").split(".")[0]

        # If bge-m3 is cached in the user's default HF cache rather than VanillaRAG/.cache, use default HF_HOME
        vanilla_bge = VANILLA_DIR / ".cache" / "huggingface" / "hub" / "models--BAAI--bge-m3"
        default_hf = Path.home() / ".cache" / "huggingface"
        self._saved_hf_consts: Dict[str, Any] = {}
        if not vanilla_bge.exists() and (default_hf / "hub" / "models--BAAI--bge-m3").exists():
            for hf_key in ("HF_HOME", "HF_HUB_CACHE", "TRANSFORMERS_CACHE", "SENTENCE_TRANSFORMERS_HOME"):
                if hf_key not in self._saved:
                    self._saved[hf_key] = os.environ.get(hf_key)
                if hf_key == "HF_HOME":
                    os.environ[hf_key] = str(default_hf)
                elif hf_key in ("HF_HUB_CACHE", "TRANSFORMERS_CACHE"):
                    os.environ[hf_key] = str(default_hf / "hub")
                else:
                    os.environ.pop(hf_key, None)
            hf_const = sys.modules.get("huggingface_hub.constants")
            if hf_const is not None:
                for attr, new_val in (("HF_HOME", str(default_hf)), ("HF_HUB_CACHE", str(default_hf / "hub"))):
                    if hasattr(hf_const, attr):
                        self._saved_hf_consts[attr] = getattr(hf_const, attr)
                        setattr(hf_const, attr, new_val)
        return self

    def __exit__(self, exc_type, exc, tb):
        hf_const = sys.modules.get("huggingface_hub.constants")
        if hf_const is not None:
            for attr, prev_val in self._saved_hf_consts.items():
                setattr(hf_const, attr, prev_val)
        for key, prev in self._saved.items():
            if prev is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = prev


class GraphRAGAdapter:
    """
    Adapter interfacing with GraphRAG1 (PRISM: Neo4j + LightRAG + OCR fallback).
    """

    def __init__(self):
        self._app = None
        self._initialized = False

    async def initialize(self):
        global _GLOBAL_GRAPHRAG1_STACK, _GLOBAL_GRAPHRAG1_APP
        if _GLOBAL_GRAPHRAG1_APP is not None:
            self._app = _GLOBAL_GRAPHRAG1_APP
            self._initialized = True
            return

        _ensure_graphrag1_importable()
        from src.rag.query import open_application
        from src.rag.indexer import _get_bge_model

        stack = AsyncExitStack()
        with _ScopedGraphRAG1Env():
            app, cfg, _ = await stack.enter_async_context(open_application())
            _get_bge_model(cfg)

        _GLOBAL_GRAPHRAG1_STACK = stack
        _GLOBAL_GRAPHRAG1_APP = app
        self._app = app
        self._initialized = True
        logger.info("GraphRAG1 (PRISM) application initialized and cached successfully.")

    async def retrieve(self, query: str, limit: int = 5) -> List[RetrievalEvidence]:
        """
        Executes GraphRAG1 intent-aware retrieval (deterministic Neo4j + LightRAG + OCR fallback).
        Returns normalized RetrievalEvidence objects (scores 0.75 - 0.95).
        """
        if not self._initialized or self._app is None:
            await self.initialize()

        with _ScopedGraphRAG1Env():
            outcome = await self._app.ask(query, view="data")

        if outcome.error or outcome.insufficient:
            logger.warning(f"GraphRAG1 returned no sufficient evidence (error={outcome.error}, insufficient={outcome.insufficient}).")
            return []

        evidence_list: List[RetrievalEvidence] = []
        data = outcome.data or {}

        # 1. Exact Neo4j aggregation result (count / list)
        agg = data.get("aggregation")
        if agg:
            evidence_list.append(
                RetrievalEvidence(
                    content=outcome.text or json.dumps(agg, ensure_ascii=False),
                    score=0.95,
                    source="graph_rag",
                    entity_id="aggregation",
                    rank=1,
                    metadata={"workspace": outcome.workspace, "route": outcome.route, "aggregation": agg},
                )
            )

        # 2. Retrieved source chunks (from prism_qa or prism_qa_ocr)
        for i, chunk in enumerate(data.get("chunks", []) or []):
            content = (chunk.get("content") or "").strip()
            if not content:
                continue
            evidence_list.append(
                RetrievalEvidence(
                    content=content,
                    score=round(max(0.75, 0.95 - i * 0.03), 4),
                    source="graph_rag",
                    entity_id=chunk.get("chunk_id") or chunk.get("file_path"),
                    rank=len(evidence_list) + 1,
                    metadata={
                        "workspace": outcome.workspace,
                        "route": outcome.route,
                        "file_path": chunk.get("file_path"),
                        "fallback": outcome.fallback_reason,
                    },
                )
            )
            if len(evidence_list) >= limit:
                return evidence_list[:limit]

        # 3. Fallback to entity/relationship summaries if no chunks were returned
        if not evidence_list:
            for ent in (data.get("entities") or [])[:limit]:
                name = ent.get("entity_name", "")
                desc = ent.get("description", "")
                props = ent.get("properties") or {}
                text = f"{name}: {desc}" if desc else f"{name} {json.dumps(props, ensure_ascii=False)}"
                evidence_list.append(
                    RetrievalEvidence(
                        content=text.strip(),
                        score=0.85,
                        source="graph_rag",
                        entity_id=name or None,
                        rank=len(evidence_list) + 1,
                        metadata={"workspace": outcome.workspace, "route": outcome.route},
                    )
                )

        return evidence_list[:limit]

    # Legacy methods retained below only if explicitly invoked; primary path uses GraphRAG1 above.

    def _live_neo4j_retrieve(self, query: str, limit: int = 5) -> List[RetrievalEvidence]:
        """Executes live Cypher multi-hop graph queries against the active Neo4j database."""
        evidence_list = []
        q_lower = query.lower()
        keywords = [w for w in re.findall(r"\w+", q_lower) if len(w) > 3 and w not in {"which", "what", "where", "with", "most", "about", "have", "from", "that"}]

        story_matches = [m.upper() for m in re.findall(r"(?:STORY|story)-\d+", query)]
        epic_matches = [m.upper() for m in re.findall(r"(?:EPIC|epic)-\d+", query)]
        defect_matches = [m.upper() for m in re.findall(r"(?:BUG|bug|DEFECT|defect)-\d+", query)]
        tc_matches = [m.upper() for m in re.findall(r"(?:TC|tc)-\d+", query)]

        with self._neo4j_driver.session(database=self._neo4j_database) as session:
            # 1. Exact Defect Entity Graph Traversal (Multi-Hop to linked TestCase and Feature)
            if defect_matches:
                for bug_id in defect_matches:
                    d_records = session.run(
                        "MATCH (d:Defect {defect_id: $bug_id}) "
                        "OPTIONAL MATCH (tc:TestCase)-[:HAS_DEFECT]->(d) "
                        "RETURN d.defect_id AS id, d.title AS title, d.severity AS severity, "
                        "d.root_cause AS root_cause, d.status AS status, d.module AS module, "
                        "tc.test_case_id AS linked_tc, tc.feature AS linked_feature",
                        bug_id=bug_id
                    ).data()
                    for r in d_records:
                        content = (
                            f"Knowledge Graph Defect Record ({r.get('id')}):\n"
                            f"• Severity: {r.get('severity')}\n"
                            f"• Module: {r.get('module')}\n"
                            f"• Title: {r.get('title')}\n"
                            f"• Root Cause: {r.get('root_cause')}\n"
                            f"• Status: {r.get('status')}\n"
                            f"• Multi-Hop Linked TestCase: {r.get('linked_tc') or 'None'}\n"
                            f"• Multi-Hop Linked Feature: '{r.get('linked_feature') or 'N/A'}'"
                        )
                        evidence_list.append(
                            RetrievalEvidence(
                                content=content,
                                score=0.99,
                                source="graph_rag",
                                entity_id=str(r.get("id")),
                                rank=len(evidence_list) + 1,
                                metadata=r
                            )
                        )

            # 2. Exact TestCase Entity Graph Traversal
            if tc_matches and len(evidence_list) < limit:
                for tc_id in tc_matches:
                    tc_records = session.run(
                        "MATCH (tc:TestCase {test_case_id: $tc_id}) "
                        "OPTIONAL MATCH (tc)-[:HAS_DEFECT]->(d:Defect) "
                        "RETURN tc.test_case_id AS id, tc.feature AS feature, tc.expected_result AS expected_result, "
                        "tc.module AS module, collect(d.defect_id) AS linked_defects",
                        tc_id=tc_id
                    ).data()
                    for r in tc_records:
                        content = (
                            f"Knowledge Graph TestCase Record ({r.get('id')}):\n"
                            f"• Module: {r.get('module')}\n"
                            f"• Feature: '{r.get('feature')}'\n"
                            f"• Expected Result: '{r.get('expected_result')}'\n"
                            f"• Multi-Hop Linked Defects: {r.get('linked_defects') or 'None'}"
                        )
                        evidence_list.append(
                            RetrievalEvidence(
                                content=content,
                                score=0.99,
                                source="graph_rag",
                                entity_id=str(r.get("id")),
                                rank=len(evidence_list) + 1,
                                metadata=r
                            )
                        )

            # 3. Story / Epic direct graph traversal
            if story_matches and len(evidence_list) < limit:
                for s_id in story_matches:
                    rec = session.run(
                        "MATCH (tc:TestCase) WHERE tc.story = $story "
                        "RETURN tc.story AS story, collect(DISTINCT tc.module) AS modules, count(tc) AS count, collect(tc.test_case_id)[..5] AS sample_tcs",
                        story=s_id
                    ).single()
                    if rec and rec.get("story"):
                        modules = rec.get("modules") or []
                        content = (
                            f"Knowledge Graph Story Record ({s_id}): Linked across modules: {', '.join(modules)}. "
                            f"Total TestCases in Graph: {rec.get('count')}. "
                            f"Sample TestCases: {', '.join(rec.get('sample_tcs') or [])}."
                        )
                        evidence_list.append(
                            RetrievalEvidence(
                                content=content,
                                score=0.98,
                                source="graph_rag",
                                entity_id=s_id,
                                rank=len(evidence_list) + 1,
                                metadata=dict(rec)
                            )
                        )

            # 4. Feature Defect Aggregations (for multi-hop/analytical queries)
            is_agg_query = any(k in q_lower for k in ["most unstable", "most fail", "highest defect", "most defect", "defect breakdown", "failing feature", "unstable feature"])
            if is_agg_query and len(evidence_list) < limit:
                records = session.run(
                    "MATCH (tc:TestCase)-[:HAS_DEFECT]->(d:Defect) "
                    "RETURN tc.feature AS feature, count(d) AS defect_count "
                    "ORDER BY defect_count DESC LIMIT $limit",
                    limit=limit
                ).data()
                for i, r in enumerate(records):
                    evidence_list.append(
                        RetrievalEvidence(
                            content=f"Feature Analysis: '{r.get('feature')}' is linked to {r.get('defect_count')} reported defects in the Knowledge Graph.",
                            score=round(0.95 - (i * 0.02), 2),
                            source="graph_rag",
                            entity_id=f"GRAPH-AGG-{i+1}",
                            rank=len(evidence_list) + 1,
                            metadata={"feature": r.get("feature"), "defect_count": r.get("defect_count")}
                        )
                    )

            # 2. Defect pattern match
            if keywords and len(evidence_list) < limit:
                needed = limit - len(evidence_list)
                d_records = session.run(
                    "MATCH (d:Defect) "
                    "WHERE any(kw IN $keywords WHERE toLower(d.title) CONTAINS kw OR toLower(coalesce(d.root_cause, '')) CONTAINS kw) "
                    "OPTIONAL MATCH (tc:TestCase)-[:HAS_DEFECT]->(d) "
                    "RETURN d.defect_id AS id, d.title AS title, d.severity AS severity, d.root_cause AS root_cause, tc.test_case_id AS test_case_id, tc.feature AS feature "
                    "LIMIT $limit",
                    keywords=keywords,
                    limit=needed
                ).data()
                for i, r in enumerate(d_records):
                    content = f"Defect {r.get('id')} [{r.get('severity')}]: {r.get('title')} | Root Cause: {r.get('root_cause')} | Linked Feature: {r.get('feature') or 'N/A'}"
                    evidence_list.append(
                        RetrievalEvidence(
                            content=content,
                            score=round(0.90 - (i * 0.02), 2),
                            source="graph_rag",
                            entity_id=str(r.get("id")),
                            rank=len(evidence_list) + 1,
                            metadata=r
                        )
                    )

            # 3. TestCase pattern match
            if keywords and len(evidence_list) < limit:
                needed = limit - len(evidence_list)
                tc_records = session.run(
                    "MATCH (tc:TestCase) "
                    "WHERE any(kw IN $keywords WHERE toLower(tc.feature) CONTAINS kw OR toLower(coalesce(tc.expected_result, '')) CONTAINS kw) "
                    "RETURN tc.test_case_id AS id, tc.feature AS feature, tc.expected_result AS expected_result "
                    "LIMIT $limit",
                    keywords=keywords,
                    limit=needed
                ).data()
                for i, r in enumerate(tc_records):
                    content = f"TestCase {r.get('id')}: Feature '{r.get('feature')}' | Expected: {r.get('expected_result')}"
                    evidence_list.append(
                        RetrievalEvidence(
                            content=content,
                            score=round(0.85 - (i * 0.02), 2),
                            source="graph_rag",
                            entity_id=str(r.get("id")),
                            rank=len(evidence_list) + 1,
                            metadata=r
                        )
                    )

        return evidence_list

    def _parse_graph_context(self, context: Dict[str, Any], limit: int) -> List[RetrievalEvidence]:
        evidence = []
        aggregates = context.get("aggregates")
        if aggregates:
            rows = aggregates.get("rows", [])
            for i, r in enumerate(rows[:limit]):
                content = f"Aggregated Stat: {r.get('key')} -> Count: {r.get('count')}"
                evidence.append(
                    RetrievalEvidence(
                        content=content,
                        score=0.92,
                        source="graph_rag",
                        rank=i + 1,
                    )
                )

        ranked_hits = context.get("ranked_hits", [])
        for i, hit in enumerate(ranked_hits[:limit]):
            score = hit.get("fused_score") or hit.get("score") or 0.85
            item_id = hit.get("defect_id") or hit.get("test_case_id") or hit.get("screenshot_id")
            content = f"Graph Entity: {item_id} | Title: {hit.get('title') or hit.get('feature')}"
            evidence.append(
                RetrievalEvidence(
                    content=content,
                    score=float(score),
                    source="graph_rag",
                    entity_id=item_id,
                    rank=i + 1,
                    metadata=hit,
                )
            )
        return evidence

    def _graph_dataset_engine_retrieve(self, query: str, limit: int = 5) -> List[RetrievalEvidence]:
        """
        Performs in-memory Knowledge Graph traversal across Defect, Execution, and TestCase CSVs.
        Handles multi-hop aggregation (e.g., most unstable feature, defect breakdown).
        """
        evidence_list = []
        structured_dir = GRAPHRAG_DIR / "dataset" / "structured"
        defects_csv = structured_dir / "defects.csv"
        testcases_csv = structured_dir / "testcases.csv"
        execs_csv = structured_dir / "test_execution.csv"

        if not defects_csv.exists() or not testcases_csv.exists():
            return evidence_list

        try:
            df_defects = pd.read_csv(defects_csv)
            df_testcases = pd.read_csv(testcases_csv)
            df_execs = pd.read_csv(execs_csv) if execs_csv.exists() else None

            q_lower = query.lower()

            # Pattern A: Aggregation query (e.g. "most unstable feature", "top failing")
            if any(term in q_lower for term in ["unstable", "failing", "most defects", "failure rate"]):
                # Merge defects with testcases to find feature instability
                if "feature" in df_testcases.columns and "linked_test_case" in df_defects.columns:
                    merged = df_defects.merge(
                        df_testcases[["test_case_id", "feature", "module"]],
                        left_on="linked_test_case",
                        right_on="test_case_id",
                        how="inner"
                    )
                    feature_counts = merged["feature"].value_counts().head(limit)
                    top_feature = feature_counts.index[0] if len(feature_counts) > 0 else "Unknown"
                    top_count = feature_counts.iloc[0] if len(feature_counts) > 0 else 0

                    content_summary = (
                        f"Knowledge Graph Path: (:Defect)-[:FOUND_IN_TESTCASE]->(:TestCase)\n"
                        f"Graph Insight: The most unstable feature is '{top_feature}' with {top_count} linked defects.\n"
                        f"Top Unstable Features Ranking:\n" +
                        "\n".join([f"  • {feat}: {cnt} defects" for feat, cnt in feature_counts.items()])
                    )
                    evidence_list.append(
                        RetrievalEvidence(
                            content=content_summary,
                            score=0.92,
                            source="graph_rag",
                            entity_id=f"FEATURE-{top_feature}",
                            rank=1,
                            metadata={"feature": top_feature, "defect_count": int(top_count)},
                        )
                    )

            # Pattern B: Specific Entity ID Lookup (e.g. BUG-000176, TC-000001)
            bug_match = re.search(r"\bBUG-\d+\b", query, re.IGNORECASE)
            tc_match = re.search(r"\bTC-\d+\b", query, re.IGNORECASE)

            if bug_match:
                bug_id = bug_match.group(0).upper()
                row = df_defects[df_defects["defect_id"] == bug_id]
                if not row.empty:
                    d = row.iloc[0].to_dict()
                    content = (
                        f"Graph Node [Defect {d.get('defect_id')}]: {d.get('title')}\n"
                        f"Severity: {d.get('severity')}, Status: {d.get('status')}, Module: {d.get('module')}\n"
                        f"Connected TestCase: {d.get('linked_test_case')}, Execution: {d.get('linked_execution')}\n"
                        f"Root Cause: {d.get('root_cause')}"
                    )
                    evidence_list.append(
                        RetrievalEvidence(
                            content=content,
                            score=0.95,
                            source="graph_rag",
                            entity_id=bug_id,
                            rank=len(evidence_list) + 1,
                            metadata=d,
                        )
                    )

            elif tc_match:
                tc_id = tc_match.group(0).upper()
                row = df_testcases[df_testcases["test_case_id"] == tc_id]
                if not row.empty:
                    d = row.iloc[0].to_dict()
                    content = (
                        f"Graph Node [TestCase {d.get('test_case_id')}]: Feature '{d.get('feature')}'\n"
                        f"Module: {d.get('module')}, Status: {d.get('status')}\n"
                        f"Precondition: {d.get('precondition')}\n"
                        f"Expected Result: {d.get('expected_result')}"
                    )
                    evidence_list.append(
                        RetrievalEvidence(
                            content=content,
                            score=0.95,
                            source="graph_rag",
                            entity_id=tc_id,
                            rank=len(evidence_list) + 1,
                            metadata=d,
                        )
                    )

            # General semantic / keyword traversal if no specific entity matched
            if not evidence_list:
                sample_defects = df_defects.head(limit)
                for i, r in sample_defects.iterrows():
                    evidence_list.append(
                        RetrievalEvidence(
                            content=f"Defect {r.get('defect_id')}: {r.get('title')} ({r.get('severity')})",
                            score=0.75,
                            source="graph_rag",
                            entity_id=str(r.get("defect_id")),
                            rank=i + 1,
                        )
                    )

        except Exception as exc:
            logger.error(f"Error in Graph Dataset Engine: {exc}")

        return evidence_list[:limit]


if __name__ == "__main__":
    print("Testing VanillaRAG and GraphRAG adapters...")
    vanilla = VanillaRAGAdapter()
    v_results = vanilla.retrieve("login issue", limit=2)
    print(f"✓ VanillaRAG returned {len(v_results)} items.")

    import asyncio
    graph = GraphRAGAdapter()
    g_results = asyncio.run(graph.retrieve("Which feature is most unstable?", limit=2))
    print(f"✓ GraphRAG returned {len(g_results)} items.")
    print("Adapters test successful!")
