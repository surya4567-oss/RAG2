"""
Central Configuration for the Hybrid RAG Pipeline.
Binds VanillaRAG, GraphRAG1, and the Kaggle LLM service.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# Base paths
ROOT_DIR = Path(__file__).resolve().parent.parent
VANILLA_DIR = ROOT_DIR / "VanillaRAG"
GRAPHRAG_DIR = ROOT_DIR / "GraphRAG1"
LEGACY_GRAPHRAG_DIR = ROOT_DIR / "GraphRAG"

# Route HuggingFace, PyTorch, and Transformers cache to pre-downloaded cache in VanillaRAG/.cache
CACHE_DIR = VANILLA_DIR / ".cache" / "huggingface"
if not CACHE_DIR.exists():
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

os.environ["HF_HOME"] = str(CACHE_DIR)
os.environ["HF_HUB_CACHE"] = str(CACHE_DIR)
os.environ["TRANSFORMERS_CACHE"] = str(CACHE_DIR)
os.environ["SENTENCE_TRANSFORMERS_HOME"] = str(CACHE_DIR)
os.environ["TORCH_HOME"] = str(VANILLA_DIR / ".cache" / "torch")

# Load environment files (root .env first, then VanillaRAG .env)
load_dotenv(ROOT_DIR / ".env")
load_dotenv(VANILLA_DIR / ".env")
load_dotenv(GRAPHRAG_DIR / ".env")

# Kaggle / Colab LLM Endpoint
KAGGLE_LLM_BASE_URL = (
    os.getenv("KAGGLE_LLM_BASE_URL")
    or os.getenv("COLAB_LLM_BASE_URL")
    or "https://promenade-lucid-tactful.ngrok-free.dev/v1"
)
KAGGLE_LLM_API_KEY = (
    os.getenv("KAGGLE_LLM_API_KEY")
    or os.getenv("COLAB_LLM_API_KEY")
    or "EMPTY"
)
KAGGLE_LLM_MODEL = (
    os.getenv("KAGGLE_LLM_MODEL")
    or os.getenv("COLAB_LLM_MODEL")
    or "Qwen/Qwen2.5-7B-Instruct"
)
LLM_TIMEOUT = max(120.0, float(os.getenv("LLM_TIMEOUT", "120.0")))
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.0"))

# Threshold Gate Configuration
# If VanillaRAG max candidate score >= CONFIDENCE_THRESHOLD, VanillaRAG is accepted.
# Otherwise, query escalates to GraphRAG.
CONFIDENCE_THRESHOLD = float(os.getenv("CONFIDENCE_THRESHOLD", "0.65"))
TOP_N_EVIDENCE = int(os.getenv("TOP_N_EVIDENCE", "5"))

# Neo4j Settings
NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "qazwsxedc")
NEO4J_DATABASE = os.getenv("NEO4J_DATABASE", "neo4j")

# Qdrant Settings
QDRANT_PATH = str(VANILLA_DIR / os.getenv("QDRANT_PATH", "data/data1/qdrant_db"))
QDRANT_URL = os.getenv("QDRANT_URL", None)
QDRANT_COLLECTION = os.getenv("QDRANT_COLLECTION", "qa_knowledge")
