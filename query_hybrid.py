"""
Interactive and CLI Query Entrypoint for the Complete Hybrid RAG System.
Connects: Vanilla RAG -> Hybrid Planner -> Graph RAG -> Kaggle LLM.
"""

import sys
import json
import asyncio
import argparse
from pathlib import Path

# Ensure root in sys.path
ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

from hybrid_rag.workflow import HybridRAGWorkflow
from hybrid_rag.config import (
    CONFIDENCE_THRESHOLD,
    KAGGLE_LLM_BASE_URL,
    KAGGLE_LLM_MODEL,
)


def format_header(title: str, width: int = 80):
    print("=" * width)
    print(f" {title}")
    print("=" * width)


_GLOBAL_WORKFLOW = None

async def execute_query(query: str, show_json: bool = False, workflow: HybridRAGWorkflow = None):
    global _GLOBAL_WORKFLOW
    format_header(f"HYBRID RAG PIPELINE: {query}")
    print(f"• LLM Model:           {KAGGLE_LLM_MODEL}")
    print(f"• Endpoint:            {KAGGLE_LLM_BASE_URL}")
    print(f"• Threshold (Tau):     {CONFIDENCE_THRESHOLD}")
    print("-" * 80)

    if workflow is None:
        if _GLOBAL_WORKFLOW is None:
            _GLOBAL_WORKFLOW = HybridRAGWorkflow()
        workflow = _GLOBAL_WORKFLOW

    result = await workflow.run(query)

    trace = result["trace"]

    format_header("HYBRID PLANNER EXECUTION TRACE")
    print(f"1. User Query:         {query}")
    print(f"2. Vanilla RAG Scores: {trace.get('vanilla_scores')}")
    print(f"   Max Vanilla Score:  {trace.get('vanilla_max_score')}")
    print(f"3. Threshold Matched:  {'YES (Proceed with Vanilla)' if trace.get('threshold_matched') else 'NO (Escalate to Graph RAG)'}")
    
    if trace.get("escalated_to_graph"):
        print(f"4. Escalated to Graph: YES -> To GraphRAG")
        print(f"   Graph RAG Scores:   {trace.get('graph_scores')}")
        print(f"   Max Graph Score:    {trace.get('graph_max_score')}")
    else:
        print(f"4. Escalated to Graph: NO (Fast path used)")

    print(f"5. Final Route Chosen: {result['route_chosen'].upper()}")
    print(f"• Decision Reasoning:  {trace.get('decision_reasoning')}")
    print(f"• Latency:             {trace.get('latency_ms')} ms")

    format_header("TOP RETRIEVED EVIDENCE CHUNKS")
    for i, evidence in enumerate(result["top_evidence"], 1):
        print(f"[{i}] {evidence}\n")

    format_header("FINAL ANSWER (KAGGLE LLM)")
    print(result["answer"])
    print("=" * 80)

    if show_json:
        format_header("FULL JSON RESPONSE")
        print(json.dumps(result, indent=2, ensure_ascii=False, default=str))


def main():
    parser = argparse.ArgumentParser(description="Query the Hybrid RAG System (Vanilla RAG + Graph RAG + Kaggle LLM)")
    parser.add_argument("query", nargs="?", type=str, help="Question or query string")
    parser.add_argument("--json", action="store_true", help="Print full JSON output")
    parser.add_argument("-i", "--interactive", action="store_true", help="Run interactive query prompt")
    args = parser.parse_args()

    if args.interactive:
        print("Interactive Hybrid RAG CLI. Type 'exit' or 'quit' to quit.\n")
        print("Warming up model cache and Knowledge Graph driver...")
        workflow = HybridRAGWorkflow()
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        loop.run_until_complete(workflow.initialize())
        print("✓ Models and drivers cached in memory. Ready for instant queries!\n")
        while True:
            try:
                q = input("Query > ").strip()
                if not q:
                    continue
                if q.lower() in ("exit", "quit"):
                    break
                loop.run_until_complete(execute_query(q, show_json=args.json, workflow=workflow))
                print("\n")
            except (KeyboardInterrupt, EOFError):
                break
        print("Goodbye!")
        return

    query_str = args.query
    if not query_str:
        query_str = "Which feature is most unstable in SmartThings project?"

    asyncio.run(execute_query(query_str, show_json=args.json))


if __name__ == "__main__":
    main()
