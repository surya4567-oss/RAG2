"""
Complete End-to-End Hybrid RAG Workflow.
Connects VanillaRAG, Hybrid Planner, GraphRAG, and Kaggle LLM using LangChain.
"""

import sys
import asyncio
import logging
from pathlib import Path
from typing import Dict, Any, Optional

# Ensure workspace root is in sys.path
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda

from hybrid_rag.planner import HybridRAGPlanner
from hybrid_rag.kaggle_llm import get_kaggle_llm
from hybrid_rag.prompt import get_grounded_prompt_template

logger = logging.getLogger("hybrid_rag.workflow")


class HybridRAGWorkflow:
    """
    Complete Hybrid RAG Pipeline orchestrating:
        User Query -> Hybrid Planner (Vanilla / Graph) -> LangChain Prompt -> Kaggle LLM
    """

    def __init__(
        self,
        planner: Optional[HybridRAGPlanner] = None,
        llm: Optional[Any] = None,
    ):
        self.planner = planner or HybridRAGPlanner()
        self.llm = llm or get_kaggle_llm()
        self.prompt_template = get_grounded_prompt_template()
        self.output_parser = StrOutputParser()
        self._initialized = False

    async def initialize(self):
        """Initializes underlying retrievers and services."""
        if not self._initialized:
            await self.planner.initialize()
            self._initialized = True

    async def run(self, query: str) -> Dict[str, Any]:
        """
        Runs the full end-to-end workflow on a user query.
        """
        await self.initialize()

        # Step 1: Hybrid RAG Planning & Retrieval
        plan_output = await self.planner.execute_plan(query)

        route_chosen = plan_output["route_chosen"]
        top_evidence = plan_output["top_evidence"]
        trace = plan_output["trace"]

        # Step 2: Format context for LangChain Prompt
        context_str = "\n\n".join([
            f"Evidence [{i+1}] (Source: {e.source}, Score: {e.score:.2f})\n{e.content}"
            for i, e in enumerate(top_evidence)
        ])

        if not context_str:
            context_str = "No directly relevant test or defect evidence was found."

        # Step 3: LangChain Prompt & Kaggle LLM Generation
        prompt_inputs = {
            "source_type": route_chosen.replace("_", " ").title(),
            "context": context_str,
            "query": query,
        }

        # Build LCEL chain
        chain = self.prompt_template | self.llm | self.output_parser

        try:
            answer = await chain.ainvoke(prompt_inputs)
        except Exception as exc:
            logger.warning(f"Async LLM generation failed ({exc}). Retrying synchronously...")
            try:
                answer = chain.invoke(prompt_inputs)
            except Exception as sync_exc:
                logger.error(f"Synchronous LLM generation error: {sync_exc}")
                answer = (
                    f"Answer based on {route_chosen.upper()} evidence:\n"
                    f"{context_str}\n\n(Remote LLM unreachable: {sync_exc})"
                )

        return {
            "query": query,
            "answer": answer,
            "route_chosen": route_chosen,
            "threshold_matched": plan_output["threshold_matched"],
            "escalated_to_graph": plan_output["escalated_to_graph"],
            "confidence_score": trace.get("graph_max_score") if plan_output["escalated_to_graph"] else trace.get("vanilla_max_score"),
            "top_evidence": [e.to_text_snippet() for e in top_evidence],
            "trace": trace,
        }

    def run_sync(self, query: str) -> Dict[str, Any]:
        """Synchronous wrapper for run()."""
        return asyncio.run(self.run(query))
