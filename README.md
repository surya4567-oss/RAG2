# Hybrid RAG: AI-Powered Test Execution Insights

A production-grade **Hybrid RAG System** combining **Vanilla RAG** (vector embeddings & lexical retrieval via Qdrant) with **Graph RAG** (relational knowledge graph traversal via Neo4j) and a **Confidence-Gated Hybrid Planner** running on a **Kaggle / Remote LLM** via **LangChain**.

---

## Architecture Overview

```mermaid
flowchart TD
    UQ(["(1) User Query<br/><i>'Which feature is most unstable in SmartThings project?'</i>"]) --> VR["(2) Vanilla RAG<br/>(Vector DB / Qdrant)"]
    VR --> VS["(3) Vector Retrieval Scores<br/>[Score: 0.36, 0.40, ...]"]
    VS --> HP{"Hybrid RAG Planner<br/>Threshold Matched?<br/><i>(Score ≥ 0.65)</i>"}

    HP -- "No (Low confidence / Multi-hop)" --> GR["(4) Escalation to Graph RAG<br/>(Neo4j Knowledge Graph Traversal)"]
    GR --> GS["Graph Retrieval Scores<br/>[Score: 0.92, 0.95]"]
    GS --> HP

    HP -- "Yes (Threshold Matched)" --> AG["(5) Augment<br/>Prompt + Top 'n' Evidence Chunks"]
    AG --> LLM["Generate<br/>(Kaggle LLM: Qwen2.5 / Qwen3 / Mistral)"]
    LLM --> RES(["Final Grounded Answer"])
```

1. **Vanilla RAG (Fast Path)**: Evaluates semantic similarity over test cases, defects, failure logs, and screenshot OCR. If confidence score $\ge \tau$ (default $\tau = 0.65$), Vanilla RAG answers directly.
2. **Graph RAG (Deep Path)**: If similarity is low or the query requires multi-hop relational aggregations (e.g. *"most unstable feature"*), the Hybrid Planner escalates to Graph RAG to traverse:
   $$\text{(:TestCase)} \xrightarrow{\text{HAS\_DEFECT}} \text{(:Defect)} \xleftarrow{\text{FOUND\_DEFECT}} \text{(:Execution)}$$
3. **Kaggle LLM via LangChain**: An evidence-grounded LCEL pipeline synthesizes the final response with full attribution.

---

## Clean Project Structure

```text
Hybrid RAG/
├── VanillaRAG/                  # Vanilla RAG Pipeline (Qdrant, BGE embeddings, reranker)
│   ├── data/                    # Datasets (testcases, defects, SRS, failure logs, screenshots)
│   ├── evaluation/              # RAGAS metrics & benchmarking pipeline
│   ├── scripts/                 # Operations & retrieval CLI
│   ├── src/                     # Ingestion & retrieval source code
│   ├── tests/                   # Unit & integration test suites
│   ├── .env.example
│   ├── requirements.txt
│   └── README.md
│
├── GraphRAG/                    # Graph RAG Pipeline (Neo4j, Cypher, Entity Traversal)
│   ├── dataset/                 # Structured CSVs and unstructured logs / OCR
│   ├── embedding/               # Semantic vector embeddings & text builders
│   ├── graph/                   # Neo4j schema, retrievers, context assembler
│   ├── scripts/                 # Graph verification & audit scripts
│   ├── tests/                   # Graph retrieval tests
│   ├── .env.example
│   └── requirements.txt
│
├── hybrid_rag/                  # Unified Hybrid Planner Package
│   ├── __init__.py
│   ├── config.py                # Central threshold gate & model settings
│   ├── adapters.py              # Normalized adapters for VanillaRAG and GraphRAG
│   ├── planner.py               # Hierarchical confidence-gated decision engine
│   ├── kaggle_llm.py            # LangChain ChatOpenAI client for Kaggle ngrok tunnel
│   ├── prompt.py                # Evidence-grounded ChatPromptTemplate
│   └── workflow.py              # End-to-end LCEL pipeline
│
├── query_hybrid.py              # Unified CLI entrypoint
├── HYBRID_PLANNER_RESULT.md     # Architectural report & live execution traces
├── requirements.txt             # Top-level dependencies
├── .env.example                 # Master environment configuration template
├── .env                         # Master environment configuration (git-ignored)
└── .gitignore                   # Unified repository exclusion rules
```

---

## Quick Start

### 1. Configuration
Copy `.env.example` to `.env` and configure your Kaggle ngrok tunnel URL:
```ini
KAGGLE_LLM_BASE_URL=https://your-ngrok-tunnel.ngrok-free.dev/v1
CONFIDENCE_THRESHOLD=0.65
TOP_N_EVIDENCE=5
```

### 2. Run Queries
```bash
# Query 1: Direct entity lookup (Vanilla RAG fast path)
python query_hybrid.py "What is the expected result for TC-000001 with Customizable 4thgeneration support?"

# Query 2: Multi-hop aggregation (Graph RAG escalation path)
python query_hybrid.py "Which feature is most unstable in SmartThings project with highest failure defects?"

# Interactive mode
python query_hybrid.py --interactive
```

---

## Detailed Report
For in-depth architecture diagrams, scoring formulas, and verified execution traces, refer to [HYBRID_PLANNER_RESULT.md](HYBRID_PLANNER_RESULT.md).
