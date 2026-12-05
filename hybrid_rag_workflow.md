# RAG Architectures & Hybrid RAG Workflow

## 1. Overview

**Hybrid RAG** (Retrieval-Augmented Generation) combines **unstructured semantic search** (Vanilla RAG) with **structured knowledge graph retrieval** (GraphRAG) into a unified pipeline.

By routing queries across complementary retrieval channels and fusing their results before generation, Hybrid RAG overcomes the limitations of single-method systems:
- **Vanilla RAG** struggles with exact identifiers, multi-hop relationships, and structured aggregations (e.g., counts and groupings).
- **GraphRAG** excels at relationships and structured facts, while **Hybrid RAG** bridges both worlds to deliver high recall, exact factual precision, and grounded answers.

---

## 2. How Vanilla RAG Works

**Vanilla RAG** is the classic retrieval-augmented generation approach built around **text chunking** and **vector similarity search**.

```mermaid
flowchart LR
    A["Documents / Data"] --> B["Chunking"]
    B --> C["Embedding Model"]
    C --> D["Vector Database"]

    Q["User Query"] --> QE["Query Embedding"]
    QE --> VS["Top-K Similarity Search"]
    D --> VS
    VS --> RR["Optional Reranker"]
    RR --> P["Prompt + Top-K Chunks"]
    P --> LLM["LLM"]
    LLM --> ANS["Answer"]
```

### Workflow Steps
1. **Document Ingestion & Chunking:** Raw documents or records are split into smaller, overlapping text chunks.
2. **Embedding & Indexing:** Each chunk is converted into a dense numerical vector using an embedding model and stored in a vector database.
3. **Query Embedding:** When a user asks a question, the query is embedded into the same vector space.
4. **Top-K Similarity Search:** The vector database finds the *K* chunks whose embeddings are mathematically closest (e.g., cosine similarity) to the query vector.
5. **Optional Reranking:** A cross-encoder model may rescore the top candidates for higher relevance.
6. **Prompt Assembly & Generation:** The retrieved chunks are inserted into a prompt alongside the user's question, and the LLM generates an answer based on those passages.

### Strengths & Limitations
- **Strengths:** Simple to build, great for unstructured prose, conceptual questions, and paraphrased queries.
- **Limitations:**
  - **No Global Awareness:** Only sees the top-K chunks, so it cannot accurately count, group, or summarize across an entire dataset.
  - **Weak Multi-Hop Reasoning:** Struggles when an answer requires connecting facts scattered across multiple separate documents.
  - **Filter & Exact-ID Sensitivity:** Dense embeddings blur exact IDs, codes, or strict property filters.

---

## 3. How GraphRAG Works

**GraphRAG** structures knowledge as a **Knowledge Graph** of interconnected **nodes (entities)** and **edges (relationships)** rather than isolated text chunks.

```mermaid
flowchart LR
    A["Structured & Unstructured Data"] --> B["Entity & Relation Extraction / Schema Mapping"]
    B --> C["Knowledge Graph<br/>(Nodes + Edges)"]

    Q["User Query"] --> QU["Query Understanding<br/>(Entities, Intent, Filters)"]
    QU --> GT["Graph Query / Multi-Hop Traversal"]
    C --> GT
    GT --> CS["Subgraph & Path Context"]
    CS --> GV["Grounding Check"]
    GV --> LLM["LLM"]
    LLM --> ANS["Answer"]
```

### Workflow Steps
1. **Knowledge Graph Construction:** Entities (e.g., people, products, defects, test cases, concepts) and their typed relationships are extracted from text or mapped from structured schemas into a graph database.
2. **Query Understanding:** The incoming query is analyzed to identify target entities, exact identifiers, filters, and the type of operation needed (lookup, traversal, count, or thematic summary).
3. **Graph Traversal & Querying:** Instead of only matching text similarity, the system traverses edges across **1 to N hops** (e.g., *Entity A → related to → Entity B → caused → Entity C*) or runs structured graph aggregations over the full graph.
4. **Subgraph Context Assembly:** The retrieved nodes, properties, and relationship paths (or community summaries) are formatted into structured context.
5. **Grounded Generation:** The LLM answers using the explicit facts and relationship paths returned by the graph, often checked by a grounding validator.

### Strengths & Limitations
- **Strengths:** Excels at multi-hop reasoning, exact entity lookups, relationship tracing, and dataset-wide counts/aggregations.
- **Limitations:**
  - **Graph Construction Effort:** Requires either a well-defined schema or expensive entity-extraction pipelines.
  - **Fuzzy / Unstructured Queries:** Pure graph lookups can miss answers when users describe symptoms or concepts without naming known graph entities or schema properties.

---

## 4. Hybrid RAG End-to-End Workflow

```mermaid
flowchart TD
    A["User Query"] --> B["1. Query Understanding<br/>(Intent, Entities, Filters)"]
    B --> C["2. Query Router & Planner"]

    C -->|Structured / Multi-Hop / Exact ID| D["3A. Knowledge Graph Retrieval<br/>(Graph Traversal & Aggregation)"]
    C -->|Conceptual / Unstructured| E["3B. Semantic & Lexical Retrieval<br/>(Dense Vector + Keyword Search)"]
    C -->|Complex / Mixed| D
    C -->|Complex / Mixed| E

    E --> F["4. Fusion & Reranking<br/>(RRF + Cross-Encoder)"]
    D --> G["5. Context Assembly & Normalization"]
    F --> G

    G --> H{"Sufficient Evidence?"}
    H -->|No| I["Fallback Retrieval Channel"]
    I --> G
    H -->|Yes| J["6. Grounding & Verification Gate"]

    J --> K["7. LLM Answer Generation"]
    K --> L["Final Cited Response"]
```

---

## 5. Hybrid RAG Step-by-Step Breakdown

### Step 1: Query Understanding
Before retrieving any data, the system analyzes the incoming user question to extract structured signals:
- **Intent Classification:** Determines whether the user is asking for an exact lookup, a filtered list, a count/aggregation, a multi-hop relationship, or an open-ended explanation.
- **Entity & Identifier Extraction:** Detects specific IDs, names, categories, or domain entities mentioned in the query.
- **Filter Detection:** Identifies constraints such as status, severity, category, date range, or environment.

### Step 2: Query Routing & Planning
Based on the extracted signals, a **Router / Planner** decides the optimal execution strategy:
- **Graph-First Route:** Selected when the query asks for exact identifiers, multi-hop relationships, counts, or property-based filtering.
- **Semantic-First Route:** Selected when the query is descriptive, exploratory, or lacks structured identifiers.
- **Hybrid Route:** Selected when the query contains *both* structured constraints/relationships and unstructured descriptive symptoms or concepts, triggering multiple retrievers in parallel.

### Step 3: Multi-Channel Retrieval
Depending on the routing plan, one or more retrieval engines execute:

1. **Knowledge Graph Retrieval (Structured)**
   - Executes deterministic graph queries to fetch exact entity attributes, traverse multi-hop relationships, and compute exact aggregations (`COUNT`, `GROUP BY`, filtering) over the full dataset.
2. **Dense Vector Retrieval (Semantic)**
   - Converts the query into a dense embedding vector and searches a vector index to find conceptually similar passages, even when exact wording differs.
3. **Sparse / Lexical Retrieval (Keyword)**
   - Performs full-text/BM25 keyword matching to ensure exact terms, error messages, codes, and rare tokens are not missed by semantic embeddings.

### Step 4: Fusion & Reranking
When multiple unstructured or hybrid result sets are returned:
- **Rank Fusion:** Results from dense vector search and sparse keyword search are merged (commonly using **Reciprocal Rank Fusion**) so items appearing strongly across multiple signals rise to the top.
- **Cross-Encoder Reranking:** Top candidates are scored jointly against the original query using a cross-encoder model to filter out false positives and order the most relevant evidence first.

### Step 5: Context Assembly & Normalization
All retrieved evidence—structured graph paths, tabular counts, and ranked text passages—is unified into a clean, deduplicated context payload:
- Duplicate entities or overlapping chunks are merged.
- Relationships and metadata are formatted clearly so the language model can easily trace how entities connect.
- Context size is bounded to stay within the model's prompt window.

### Step 6: Fallback & Resilience Handling
If the primary retrieval channel returns empty or insufficient results (for example, an overly strict filter returns zero matches):
- The pipeline automatically triggers a **fallback chain** (such as broadening from exact structured matching to semantic vector/graph search) before giving up.
- If no relevant evidence exists across any channel, the system explicitly reports insufficient evidence rather than guessing.

### Step 7: Grounding & Answer Generation
- **Prompt Construction:** The assembled evidence is packaged with strict instructions requiring the model to rely solely on the retrieved context.
- **Generation:** The Large Language Model (LLM) synthesizes a clear, human-readable answer.
- **Grounding Validation:** A verification step checks that cited entities, facts, and numbers in the generated response align with the retrieved evidence, minimizing hallucinations.

---

## 6. Comparison: Vanilla RAG vs. GraphRAG vs. Hybrid RAG

| Dimension | Vanilla RAG | GraphRAG | Hybrid RAG |
| :--- | :--- | :--- | :--- |
| **Data Representation** | Flat text chunks + vector embeddings | Knowledge Graph (nodes + typed edges) | Knowledge Graph + Vector & Lexical indexes |
| **Primary Retrieval** | Top-K vector similarity search | Graph traversal & structured queries | Intelligent routing across Graph + Vector + Keyword |
| **Multi-Hop Reasoning** | Weak (limited to isolated chunks) | Strong (follows explicit relationship paths) | Strong (combines graph paths with text context) |
| **Exact IDs & Aggregations** | Poor (approximated from top-K chunks) | Exact (full-graph lookups, counts, groupings) | Exact (routed directly to structured graph engine) |
| **Fuzzy / Descriptive Queries** | Strong (semantic similarity) | Moderate (depends on entity/text coverage) | Strong (vector + keyword + reranking) |
| **Hallucination Risk** | Higher when context is fragmented | Low for structured facts | Lowest (cross-channel evidence + grounding check) |

---

## 7. Summary of Hybrid RAG Benefits

| Capability | How Hybrid RAG Achieves It |
| :--- | :--- |
| **Exact Factual Accuracy** | Direct graph/structured lookups and full-dataset aggregations |
| **High Semantic Recall** | Dense vector embeddings capture paraphrased and conceptual queries |
| **Keyword Precision** | Sparse/lexical search preserves exact term and identifier matching |
| **Multi-Hop Reasoning** | Graph traversals connect related entities across multiple steps |
| **Low Hallucination** | Reranked, deduplicated evidence paired with grounding verification |
