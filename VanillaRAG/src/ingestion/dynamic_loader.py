"""Dynamic, schema-agnostic dataset discovery and loading via LangChain loaders."""

import json
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Set

from langchain_community.document_loaders import (
    CSVLoader,
    DirectoryLoader,
    PyPDFLoader,
    TextLoader,
)
from langchain_core.document_loaders import BaseLoader
from langchain_core.documents import Document

from src.ingestion.cleaners import QuarantineManager
from src.ingestion.config import PipelineConfig, default_config
from src.ingestion.discovery import DiscoveredSource, InventoryReport
from src.ingestion.logging_config import logger


EXCLUDED_DIRS: Set[str] = {
    "processed",
    "quarantine",
    "qdrant_db",
    "data1",
    "reports",
    "sparse_checkpoints",
    "__pycache__",
    ".pytest_cache",
    ".cache",
}


class DynamicJsonLoader(BaseLoader):
    """Schema-agnostic LangChain loader for .json and .jsonl files (no jq required)."""

    def __init__(self, file_path: str | Path, encoding: str = "utf-8"):
        self.file_path = Path(file_path)
        self.encoding = encoding

    def _record_to_document(self, record: Any, idx: int) -> Document:
        if isinstance(record, dict):
            lines = [
                f"{k}: {v}"
                for k, v in record.items()
                if v is not None and str(v).strip() != ""
            ]
            content = "\n".join(lines) if lines else json.dumps(record, ensure_ascii=False)
            meta = {
                k: v
                for k, v in record.items()
                if isinstance(v, (str, int, float, bool))
            }
        else:
            content = str(record)
            meta = {}

        meta["source"] = str(self.file_path.as_posix())
        meta["row"] = idx
        return Document(page_content=content, metadata=meta)

    def lazy_load(self) -> Iterator[Document]:
        suffix = self.file_path.suffix.lower()
        with open(self.file_path, "r", encoding=self.encoding, errors="replace") as f:
            if suffix == ".jsonl":
                for idx, line in enumerate(f):
                    stripped = line.strip()
                    if not stripped:
                        continue
                    yield self._record_to_document(json.loads(stripped), idx)
            else:
                data = json.load(f)
                if isinstance(data, list):
                    for idx, item in enumerate(data):
                        yield self._record_to_document(item, idx)
                elif isinstance(data, dict):
                    # Handle wrapper dicts like {"records": [...]} or {"items": [...]}
                    list_values = [v for v in data.values() if isinstance(v, list)]
                    if len(data) == 1 and len(list_values) == 1:
                        for idx, item in enumerate(list_values[0]):
                            yield self._record_to_document(item, idx)
                    else:
                        yield self._record_to_document(data, 0)
                else:
                    yield self._record_to_document(data, 0)


class DynamicDatasetLoader:
    """Discovers and loads any supported dataset files dynamically using LangChain."""

    EXTENSION_LOADERS = {
        ".csv": (CSVLoader, {"encoding": "utf-8"}),
        ".pdf": (PyPDFLoader, {}),
        ".txt": (TextLoader, {"encoding": "utf-8", "autodetect_encoding": True}),
        ".log": (TextLoader, {"encoding": "utf-8", "autodetect_encoding": True}),
        ".md": (TextLoader, {"encoding": "utf-8", "autodetect_encoding": True}),
        ".json": (DynamicJsonLoader, {"encoding": "utf-8"}),
        ".jsonl": (DynamicJsonLoader, {"encoding": "utf-8"}),
    }

    def __init__(
        self,
        config: Optional[PipelineConfig] = None,
        quarantine_manager: Optional[QuarantineManager] = None,
    ):
        self.config = config or default_config
        self.quarantine_manager = quarantine_manager

    def _is_excluded(self, path: Path) -> bool:
        try:
            rel_parts = path.relative_to(self.config.data_dir).parts
        except ValueError:
            rel_parts = path.parts
        return any(part in EXCLUDED_DIRS for part in rel_parts)

    def discover_files(self) -> List[Path]:
        """Find all supported files in data_dir, excluding internal pipeline directories."""
        data_root = Path(self.config.data_dir)
        if not data_root.exists():
            logger.error(f"Data directory not found: {data_root}")
            return []

        files: List[Path] = []
        for path in sorted(data_root.rglob("*")):
            if not path.is_file():
                continue
            if self._is_excluded(path):
                continue
            if path.suffix.lower() not in self.EXTENSION_LOADERS:
                continue
            if self.config.source_filter:
                if self.config.source_filter.lower() not in path.as_posix().lower():
                    continue
            files.append(path)
        return files

    def load_all(self) -> tuple[List[Document], InventoryReport]:
        """Discover and load all documents dynamically via LangChain loaders."""
        report = InventoryReport()
        files = self.discover_files()

        if not files:
            logger.warning(f"No supported dataset files found in {self.config.data_dir}")
            return [], report

        all_docs: List[Document] = []
        sample_limit = self.config.sample_limit

        for file_path in files:
            size = file_path.stat().st_size
            ext = file_path.suffix.lower()
            if size == 0:
                report.empty_sources.append(str(file_path))
                continue

            loader_cls, loader_kwargs = self.EXTENSION_LOADERS[ext]
            try:
                # Use LangChain DirectoryLoader per-file pattern or direct loader
                loader = loader_cls(str(file_path), **loader_kwargs)
                file_docs: List[Document] = []
                for idx, doc in enumerate(loader.lazy_load()):
                    if sample_limit is not None and idx >= sample_limit:
                        break
                    # Normalize source path consistently for SQLRecordManager
                    doc.metadata["source"] = file_path.as_posix()
                    doc.metadata["source_path"] = str(file_path.resolve())
                    doc.metadata["file_type"] = ext.lstrip(".")
                    if ext == ".csv":
                        # Copy CSV key: value columns into metadata for dynamic filtering
                        for line in doc.page_content.splitlines():
                            if ": " in line:
                                k, v = line.split(": ", 1)
                                key_clean = k.strip().lower().replace(" ", "_")
                                val_clean = v.strip()
                                if key_clean and val_clean and key_clean not in doc.metadata:
                                    doc.metadata[key_clean] = val_clean
                    file_docs.append(doc)

                all_docs.extend(file_docs)
                report.discovered_sources.append(
                    DiscoveredSource(
                        category=ext.lstrip("."),
                        path=file_path,
                        relative_path=file_path.as_posix(),
                        file_type=ext.lstrip("."),
                        size_bytes=size,
                        record_count=len(file_docs),
                        is_valid=True,
                    )
                )
                logger.info(f"Loaded {len(file_docs)} documents from {file_path.as_posix()}")

            except Exception as exc:
                logger.error(f"Failed to load {file_path}: {exc}")
                report.discovered_sources.append(
                    DiscoveredSource(
                        category=ext.lstrip("."),
                        path=file_path,
                        relative_path=file_path.as_posix(),
                        file_type=ext.lstrip("."),
                        size_bytes=size,
                        record_count=0,
                        is_valid=False,
                        error_message=str(exc),
                    )
                )
                if self.quarantine_manager:
                    self.quarantine_manager.quarantine(
                        record_id=file_path.name,
                        source_file=file_path.as_posix(),
                        reason=f"Loader error: {exc}",
                        raw_data={"path": str(file_path)},
                    )

        report.total_files_discovered = len(report.discovered_sources)
        report.total_records_discovered = sum(
            s.record_count for s in report.discovered_sources if s.is_valid
        )
        return all_docs, report
