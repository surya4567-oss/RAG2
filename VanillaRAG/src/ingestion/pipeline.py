
"""Main ingestion orchestrator executing the 15-step pipeline."""

import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from langchain_core.documents import Document

from src.ingestion.chunker import SourceAwareChunker
from src.ingestion.cleaners import QuarantineManager
from src.ingestion.config import PipelineConfig, default_config
from src.ingestion.dynamic_loader import DynamicDatasetLoader
from src.ingestion.indexer import IndexingResult, LangChainHybridIndexer
from src.ingestion.logging_config import logger
from src.ingestion.metadata_enricher import MetadataEnricher
from src.ingestion.reporting import IngestionReporter
from src.ingestion.validators import RelationshipReport


class IngestionPipeline:
    """End-to-end dynamic LangChain Vanilla RAG ingestion pipeline."""

    def __init__(self, config: Optional[PipelineConfig] = None):
        self.config = config or default_config
        self.quarantine_manager = QuarantineManager(
            self.config.quarantine_dir
        )
        self.dynamic_loader = DynamicDatasetLoader(
            self.config,
            quarantine_manager=self.quarantine_manager,
        )
        self.enricher = MetadataEnricher(self.config)
        self.chunker = SourceAwareChunker(self.config)
        self.reporter = IngestionReporter(self.config)
        self.indexer: Optional[LangChainHybridIndexer] = None

    def run(self) -> Tuple[Path, Path]:
        """Execute ingestion and report timings for each major stage."""
        pipeline_start = time.perf_counter()
        logger.info("=" * 80)
        logger.info("Starting Vanilla RAG Ingestion Pipeline")
        logger.info(
            f"Started at: {time.strftime('%Y-%m-%d %H:%M:%S')}"
        )
        logger.info(
            f"Target collection: '{self.config.qdrant_collection}' | "
            f"Dry run: {self.config.dry_run}"
        )
        logger.info("=" * 80)

        errors: List[str] = []
        warnings: List[str] = []

        # Phases 1-2: Dynamic discovery and LangChain loading
        preprocessing_start = time.perf_counter()
        logger.info("[Phase 1-2] Discovering and loading dataset files via LangChain...")
        logical_documents, inventory = self.dynamic_loader.load_all()

        if not logical_documents and self.config.cleanup_mode != "full":
            msg = f"No documents loaded from {self.config.data_dir}"
            warnings.append(msg)
            logger.warning(msg)

        doc_counts_by_type: Dict[str, int] = {}
        for doc in logical_documents:
            dtype = str(doc.metadata.get("file_type") or doc.metadata.get("document_type") or "generic")
            doc_counts_by_type[dtype] = doc_counts_by_type.get(dtype, 0) + 1

        logger.info(
            f"Logical documents: {len(logical_documents):,} | "
            f"Types: {doc_counts_by_type}"
        )

        relationship_report = RelationshipReport()

        # Phase 5: Dynamic metadata enrichment
        logger.info("[Phase 5] Enriching metadata dynamically...")
        enriched_documents = self.enricher.enrich_batch(logical_documents)

        # Phase 6: Chunk documents
        logger.info("[Phase 6] Chunking documents...")
        final_chunks = self.chunker.chunk_documents(enriched_documents)

        chunk_sizes = [len(chunk.page_content) for chunk in final_chunks]
        chunk_stats = {
            "total_chunks": len(final_chunks),
            "min_size": min(chunk_sizes) if chunk_sizes else 0,
            "max_size": max(chunk_sizes) if chunk_sizes else 0,
            "avg_size": (
                round(sum(chunk_sizes) / len(chunk_sizes), 1)
                if chunk_sizes else 0
            ),
        }

        preprocessing_elapsed = time.perf_counter() - preprocessing_start
        logger.info(
            f"PREPROCESSING TIME: {preprocessing_elapsed / 60:.2f} minutes"
        )
        logger.info(f"Chunks ready for indexing: {len(final_chunks):,}")

        # Steps 11-14: Index vectors
        indexing_result = IndexingResult(
            total_chunks=len(final_chunks)
        )
        indexing_elapsed = 0.0

        if self.config.dry_run:
            logger.info("[DRY RUN] Skipping embedding and Qdrant indexing.")
            indexing_result.points_skipped = len(final_chunks)
        else:
            logger.info(
                f"[Phases 7 & 9] Initializing LangChainHybridIndexer (cleanup_mode={self.config.cleanup_mode})..."
            )
            self.indexer = LangChainHybridIndexer(self.config)

            index_start = time.perf_counter()
            logger.info(
                f"INDEXING STARTED: {len(final_chunks):,} chunks"
            )

            try:
                indexing_result = self.indexer.index_chunks(final_chunks)
            except BaseException:
                indexing_elapsed = time.perf_counter() - index_start
                total_elapsed = time.perf_counter() - pipeline_start

                logger.exception("Indexing was interrupted or failed.")
                logger.info(
                    f"TIME BEFORE INTERRUPTION — indexing: "
                    f"{indexing_elapsed / 60:.2f} minutes"
                )
                logger.info(
                    f"TIME BEFORE INTERRUPTION — total: "
                    f"{total_elapsed / 60:.2f} minutes"
                )
                raise

            indexing_elapsed = time.perf_counter() - index_start
            logger.info(
                f"INDEXING TIME: {indexing_elapsed / 60:.2f} minutes "
                f"({indexing_elapsed / 3600:.2f} hours)"
            )

        # Step 15: Generate reports
        logger.info("[Step 15/15] Generating reports...")
        duration = time.perf_counter() - pipeline_start

        if self.quarantine_manager.quarantined_records:
            self.quarantine_manager.save_quarantine_file()

        json_report, markdown_report = self.reporter.generate_report(
            inventory_summary=inventory.summary(),
            relationship_summary=relationship_report.summary(),
            deduplication_summary={
                "total_evaluated": len(final_chunks),
                "unique_kept": indexing_result.points_inserted + indexing_result.points_updated,
                "exact_duplicates_skipped": indexing_result.points_skipped,
                "stale_deleted": indexing_result.points_deleted,
                "cleanup_mode": self.config.cleanup_mode,
            },
            doc_counts_by_type=doc_counts_by_type,
            chunk_stats=chunk_stats,
            indexing_summary={
                "points_inserted": indexing_result.points_inserted,
                "points_updated": indexing_result.points_updated,
                "points_failed": indexing_result.points_failed,
                "points_skipped": indexing_result.points_skipped,
                "points_deleted": indexing_result.points_deleted,
                "collection_final_count": (
                    indexing_result.collection_final_count
                ),
                "smoke_test_passed": indexing_result.smoke_test_passed,
                "smoke_test_details": indexing_result.smoke_test_details,
            },
            quarantine_count=len(
                self.quarantine_manager.quarantined_records
            ),
            dry_run=self.config.dry_run,
            duration_seconds=duration,
            errors=errors + indexing_result.errors,
            warnings=warnings,
        )

        logger.info("=" * 80)
        logger.info(
            f"TOTAL PIPELINE TIME: {duration / 60:.2f} minutes "
            f"({duration / 3600:.2f} hours)"
        )
        logger.info(f"Preprocessing time: {preprocessing_elapsed / 60:.2f} minutes")
        logger.info(f"Indexing time: {indexing_elapsed / 60:.2f} minutes")
        logger.info(
            f"Completed at: {time.strftime('%Y-%m-%d %H:%M:%S')}"
        )
        logger.info(f"JSON report: {json_report}")
        logger.info(f"Markdown report: {markdown_report}")
        logger.info("=" * 80)

        return json_report, markdown_report
