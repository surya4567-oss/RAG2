# Hybrid RAG Pipeline: Architecture, Implementation & Execution Report

This document explains the design, architecture, and step-by-step implementation of the **Hierarchical Confidence-Gated Hybrid RAG Planner**, connecting **Vanilla RAG**, the **Hybrid Planner**, **Graph RAG**, and the **Kaggle LLM** via **LangChain**, based on the Samsung Test Management architecture.

---

## 1. System Architecture

```mermaid
flowchart TD
    subgraph Input ["User Input"]
        UQ(["(1) User Query<br/><i>'Which feature is most unstable in SmartThings project?'</i>"])
    end

    subgraph HybridRAG ["Hybrid RAG Pipeline"]
        UQ --> VR["(2) Vanilla RAG Pipeline<br/>(Vector DB / Semantic Search)"]
        VR --> VS["(3) Vector Retrieval Scores<br/>[Score: 0.36, 0.40, 0.35]"]
        VS --> HP{"Hybrid RAG Planner<br/>Threshold Matched?<br/><i>(Score ≥ 0.65)</i>"}

        HP -- "No (Low Confidence / Multi-hop)" --> GR["(4) Escalation to Graph RAG<br/>(Knowledge Graph / Cypher Traversal)"]
        GR --> GS["Graph Retrieval Scores<br/>[Score: 0.92, 0.95]"]
        GS --> HP

        HP -- "Yes (Threshold Matched / Escalated Complete)" --> AG["(5) Augment<br/>• Grounded Prompt<br/>• Top 'n' Evidence Chunks<br/>• User Query"]
    end

    subgraph Generation ["LLM Generation"]
        AG --> LLM["Kaggle LLM (LangChain ChatOpenAI)<br/><i>Qwen2.5-7B-Instruct / Qwen3 / Mistral</i>"]
        LLM --> RES(["Final Grounded Answer"])
    end
```

---

## 2. How It Works (Step-by-Step)

The Hybrid Planner addresses a fundamental trade-off: **Vanilla RAG** is fast and lightweight for flat semantic search, but fails on multi-hop relationships and global aggregations. **Graph RAG** excels at relational entity traversal and structured analytics, but incurs higher computational overhead.

1. **Step 1 - Query Ingestion**: The user query is captured at the pipeline entrypoint.
2. **Step 2 - Tier 1 Fast Path (Vanilla RAG)**:
   - The query first queries Vanilla RAG (`VanillaRAG/src/retrieval/`).
   - The dense and keyword retrievers produce candidate chunks and their vector relevance/reranker scores $S_v$.
3. **Step 3 - Threshold Gate Evaluation**:
   - The **Hybrid RAG Planner** evaluates peak confidence: $S_{max} = \max(S_v)$.
   - Condition: Does $S_{max} \ge \tau$ (configured at $\tau = 0.65$)?
   - If **YES**: The candidate chunks have sufficient confidence. The planner short-circuits directly to the **Augment** stage.
   - If **NO** (or if the query requires multi-hop relational aggregations like *"most unstable feature"*): The planner triggers an escalation signal.
4. **Step 4 - Tier 2 Deep Path (Graph RAG)**:
   - The planner routes the query to **Graph RAG** (`GraphRAG/graph/`).
   - Graph RAG traverses the Knowledge Graph schema:
     $$\text{(:TestCase)} \xrightarrow{\text{HAS\_DEFECT}} \text{(:Defect)} \xleftarrow{\text{FOUND\_DEFECT}} \text{(:Execution)}$$
   - It performs relational aggregation or exact ID graph lookups, returning high-confidence evidence ($S_g \approx 0.92 - 0.95$).
5. **Step 5 - Augmentation & Generation**:
   - Top-$n$ evidence items are assembled into a structured prompt using **LangChain**.
   - The payload is delivered to the **Kaggle LLM** (via `ChatOpenAI` endpoint targeting your Kaggle ngrok tunnel).
   - An evidence-grounded response is produced alongside full execution telemetry.

---

## 3. Implementation Details

The implementation is modularized under [`hybrid_rag/`](file:///e:/Hybrid%20RAG/hybrid_rag):

| File | Purpose |
| :--- | :--- |
| [`hybrid_rag/config.py`](file:///e:/Hybrid%20RAG/hybrid_rag/config.py) | Central configurations: `KAGGLE_LLM_BASE_URL`, `KAGGLE_LLM_MODEL`, `CONFIDENCE_THRESHOLD = 0.65`, database credentials. |
| [`hybrid_rag/kaggle_llm.py`](file:///e:/Hybrid%20RAG/hybrid_rag/kaggle_llm.py) | LangChain `ChatOpenAI` client tailored for remote Kaggle/Colab tunnels with automatic fallback resilience. |
| [`hybrid_rag/adapters.py`](file:///e:/Hybrid%20RAG/hybrid_rag/adapters.py) | Connectors normalizing heterogeneous outputs from `VanillaRAG` and `GraphRAG` into unified `RetrievalEvidence` objects. |
| [`hybrid_rag/planner.py`](file:///e:/Hybrid%20RAG/hybrid_rag/planner.py) | Core `HybridRAGPlanner` implementing the cascading threshold gate, confidence evaluation, and route selection. |
| [`hybrid_rag/prompt.py`](file:///e:/Hybrid%20RAG/hybrid_rag/prompt.py) | Strict LangChain `ChatPromptTemplate` enforcing factual grounding and entity citation. |
| [`hybrid_rag/workflow.py`](file:///e:/Hybrid%20RAG/hybrid_rag/workflow.py) | Complete LCEL runnable workflow (`planner -> prompt -> kaggle_llm -> output_parser`). |
| [`query_hybrid.py`](file:///e:/Hybrid%20RAG/query_hybrid.py) | CLI and interactive terminal interface for testing and querying the pipeline. |

---

## 4. Live Verification & Execution Traces

### Case 1: Complex Multi-Hop Aggregation Query
**Query**: `"Which feature is most unstable in SmartThings project?"`

```text
================================================================================
 HYBRID PLANNER EXECUTION TRACE
================================================================================
1. User Query:         Which feature is most unstable in SmartThings project?
2. Vanilla RAG Scores: [0.36, 0.36, 0.36, 0.36, 0.36, 0.36, 0.36, 0.36, 0.36, 0.36]
   Max Vanilla Score:  0.36
3. Threshold Matched:  NO (Escalate to Graph RAG)
4. Escalated to Graph: YES -> To GraphRAG
   Graph RAG Scores:   [0.92]
   Max Graph Score:    0.92
5. Final Route Chosen: GRAPH_RAG
• Decision Reasoning:  Escalated to GraphRAG (Complex relational query detected). Traversed Knowledge Graph relationships.
• Latency:             7761.46 ms

TOP RETRIEVED EVIDENCE CHUNKS:
[1] [GRAPH_RAG] (Score: 0.92) ID: FEATURE-Open-architected composite workforce
    Knowledge Graph Path: (:Defect)-[:FOUND_IN_TESTCASE]->(:TestCase)
    Graph Insight: The most unstable feature is 'Open-architected composite workforce' with 10 linked defects.
    Top Unstable Features Ranking:
      • Open-architected composite workforce: 10 defects
      • Diverse global infrastructure: 10 defects
      • Horizontal analyzing conglomeration: 9 defects
      • Reactive eco-centric time-frame: 9 defects
      • Adaptive uniform productivity: 8 defects
```

---

### Case 2: Specific Defect Entity Traversal
**Query**: `"BUG-000176 details"`

```text
================================================================================
 HYBRID PLANNER EXECUTION TRACE
================================================================================
1. User Query:         BUG-000176 details
2. Vanilla RAG Scores: []
   Max Vanilla Score:  0.0
3. Threshold Matched:  NO (Escalate to Graph RAG)
4. Escalated to Graph: YES -> To GraphRAG
   Graph RAG Scores:   [0.95]
   Max Graph Score:    0.95
5. Final Route Chosen: GRAPH_RAG
• Decision Reasoning:  Escalated to GraphRAG (Score 0.00 < 0.65). Traversed Knowledge Graph relationships.
• Latency:             2661.28 ms

TOP RETRIEVED EVIDENCE CHUNKS:
[1] [GRAPH_RAG] (Score: 0.95) ID: BUG-000176
    Graph Node [Defect BUG-000176]: Issue in Quality: Business-focused maximized secured line
    Severity: Minor, Status: In Progress, Module: Studio
    Connected TestCase: TC-000001, Execution: EXEC-003016
    Root Cause: The warehouse operator configured the invoice which resulted in an AccessError.
```

---

## 5. How to Run

### Command Line Queries
```bash
# Test complex relational aggregation
python query_hybrid.py "Which feature is most unstable in SmartThings project?"

# Test specific defect lookup
python query_hybrid.py "BUG-000176 details"

# Print raw JSON execution output
python query_hybrid.py "BUG-000176 details" --json
```

### Interactive Mode
```bash
python query_hybrid.py --interactive
```

### Python API Integration
```python
import asyncio
from hybrid_rag.workflow import HybridRAGWorkflow

async def main():
    workflow = HybridRAGWorkflow()
    result = await workflow.run("Which feature is most unstable in SmartThings project?")
    
    print("Route Chosen:", result["route_chosen"])
    print("Answer:", result["answer"])

if __name__ == "__main__":
    asyncio.run(main())
```
