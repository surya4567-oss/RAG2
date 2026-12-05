"""End-to-end tests for dynamic LangChain ingestion (Phases 1, 2, 5, 7, 9)."""

import json
from pathlib import Path
from typing import List

from langchain_core.embeddings import Embeddings
from langchain_qdrant import FastEmbedSparse

from src.ingestion.config import PipelineConfig
from src.ingestion.indexer import LangChainHybridIndexer
from src.ingestion.pipeline import IngestionPipeline


class _DeterministicTestEmbeddings(Embeddings):
    """Lightweight deterministic Embeddings for fast unit/integration tests."""

    def __init__(self, dim: int = 8):
        self.dim = dim

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return [self.embed_query(t) for t in texts]

    def embed_query(self, text: str) -> List[float]:
        seed = sum(ord(c) for c in text) % 97 + 1
        return [float((seed + i) % 10) / 10.0 for i in range(self.dim)]


def test_dynamic_incremental_and_full_replacement_ingestion(tmp_path: Path):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    processed_dir = tmp_path / "processed"
    quarantine_dir = tmp_path / "quarantine"
    reports_dir = tmp_path / "reports"
    qdrant_dir = tmp_path / "qdrant_db"

    # Arbitrary non-QA dataset A: CSV + JSON + TXT
    (data_dir / "patients.csv").write_text(
        "patient_id,diagnosis,notes\nP-101,Flu,Mild fever and cough\nP-102,Asthma,Uses inhaler daily\n",
        encoding="utf-8",
    )
    (data_dir / "clinic_notes.json").write_text(
        json.dumps([{"note_id": "N-1", "summary": "Follow up scheduled next week"}]),
        encoding="utf-8",
    )

    cfg = PipelineConfig(
        data_dir=data_dir,
        processed_dir=processed_dir,
        quarantine_dir=quarantine_dir,
        reports_dir=reports_dir,
        qdrant_path=str(qdrant_dir),
        qdrant_collection="dynamic_test_col",
        embedding_dimension=8,
        sparse_model_name="Qdrant/bm25",
        sparse_vector_name="bm25",
        cleanup_mode="incremental",
        record_manager_db_url=f"sqlite:///{(processed_dir / 'rm.db').as_posix()}",
    )

    emb = _DeterministicTestEmbeddings(dim=8)
    sparse = FastEmbedSparse(model_name="Qdrant/bm25")

    # 1. Initial ingestion
    pipeline = IngestionPipeline(config=cfg)
    # Inject fast test embeddings into LangChainHybridIndexer via monkeypatch-free helper
    docs, inv = pipeline.dynamic_loader.load_all()
    assert len(docs) == 3
    assert inv.total_files_discovered == 2

    enriched = pipeline.enricher.enrich_batch(docs)
    chunks = pipeline.chunker.chunk_documents(enriched)

    indexer = LangChainHybridIndexer(config=cfg, embeddings=emb, sparse_embeddings=sparse)
    res1 = indexer.index_chunks(chunks)
    assert res1.points_inserted == 3
    assert res1.points_deleted == 0
    assert res1.collection_final_count == 3
    assert res1.smoke_test_passed is True

    # 2. Re-run unchanged -> all skipped
    res2 = indexer.index_chunks(chunks)
    assert res2.points_inserted == 0
    assert res2.points_skipped == 3
    assert res2.collection_final_count == 3

    # 3. New data arrives in existing dataset (new file added)
    (data_dir / "lab_results.txt").write_text(
        "Patient P-101 blood panel normal. Hemoglobin 14.2 g/dL.",
        encoding="utf-8",
    )
    docs_inc, _ = pipeline.dynamic_loader.load_all()
    chunks_inc = pipeline.chunker.chunk_documents(pipeline.enricher.enrich_batch(docs_inc))
    res3 = indexer.index_chunks(chunks_inc)
    assert res3.points_inserted == 1
    assert res3.points_skipped == 3
    assert res3.collection_final_count == 4

    # 4. Replace old dataset with completely new dataset (cleanup_mode='full')
    for f in data_dir.iterdir():
        f.unlink()
    (data_dir / "invoices.csv").write_text(
        "invoice_id,vendor,amount\nINV-900,Acme Corp,1250.00\n",
        encoding="utf-8",
    )
    cfg.cleanup_mode = "full"
    docs_new, _ = pipeline.dynamic_loader.load_all()
    chunks_new = pipeline.chunker.chunk_documents(pipeline.enricher.enrich_batch(docs_new))
    res4 = indexer.index_chunks(chunks_new)
    assert res4.points_inserted == 1
    assert res4.points_deleted == 4
    assert res4.collection_final_count == 1

    # 5. Verify DenseRetriever, KeywordRetriever, and HybridRetriever work on QdrantVectorStore collection
    from src.retrieval.config import RetrievalConfig
    from src.retrieval.dense_retriever import DenseRetriever
    from src.retrieval.keyword_retriever import KeywordRetriever
    from src.retrieval.hybrid_retriever import HybridRetriever
    from src.ingestion.sparse_embeddings import LocalBM25SparseEmbeddings

    ret_cfg = RetrievalConfig(
        qdrant_path=str(qdrant_dir),
        dense_collection="dynamic_test_col",
        sparse_collection="dynamic_test_col",
        sparse_vector_name="bm25",
        dynamic_mode=True,
    )
    dense_ret = DenseRetriever(config=ret_cfg, client=indexer.vector_store.client, embedder=emb)
    kw_ret = KeywordRetriever(
        config=ret_cfg,
        client=indexer.vector_store.client,
        sparse_embedder=LocalBM25SparseEmbeddings(model_name="Qdrant/bm25"),
    )
    hybrid_ret = HybridRetriever(config=ret_cfg, dense_retriever=dense_ret, keyword_retriever=kw_ret)

    dense_hits = dense_ret.retrieve("Acme Corp invoice", top_k=3)
    assert len(dense_hits) == 1
    assert "INV-900" in dense_hits[0].text
    assert "Acme Corp" in dense_hits[0].text
    assert dense_hits[0].metadata.get("file_type") == "csv"

    kw_hits = kw_ret.retrieve("INV-900 Acme", top_k=3)
    assert len(kw_hits) == 1
    assert "INV-900" in kw_hits[0].text

    hyb_hits = hybrid_ret.retrieve("Acme Corp INV-900", top_k=3)
    assert len(hyb_hits) == 1
    assert "INV-900" in hyb_hits[0].text

    indexer.vector_store.close()
