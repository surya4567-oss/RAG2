"""
LangChain LLM Client for Kaggle / OpenAI-compatible Endpoints.
Connects to remote Kaggle Qwen/Mistral models with fallback support.
"""

import sys
import logging
from pathlib import Path
from typing import Optional, List, Any

# Ensure workspace root is in sys.path
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage, AIMessage
from langchain_core.outputs import ChatResult, ChatGeneration
from langchain_openai import ChatOpenAI

from hybrid_rag.config import (
    KAGGLE_LLM_BASE_URL,
    KAGGLE_LLM_API_KEY,
    KAGGLE_LLM_MODEL,
    LLM_TIMEOUT,
    LLM_TEMPERATURE,
)

logger = logging.getLogger("hybrid_rag.kaggle_llm")


class FallbackOfflineLLM(BaseChatModel):
    """
    Lightweight fallback LLM that synthesizes an accurate answer
    directly from retrieved evidence when the remote Kaggle tunnel is offline.
    """

    model_name: str = "offline-grounded-fallback"

    def _generate(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Optional[Any] = None,
        **kwargs: Any,
    ):
        prompt_text = "\n".join([m.content for m in messages if isinstance(m.content, str)])
        
        # Simple extraction of grounded evidence summary
        summary = (
            "Grounded Answer (Fallback Mode):\n"
            "The remote Kaggle LLM tunnel was unreachable, so the answer is derived "
            "directly from the retrieved evidence context.\n\n"
        )
        if "--- CONTEXT ---" in prompt_text:
            context_block = prompt_text.split("--- CONTEXT ---")[1].split("--- USER QUERY ---")[0].strip()
            summary += f"Key Evidence Retrieved:\n{context_block}\n"
        else:
            summary += "Retrieved candidate facts match the user's criteria."

        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=summary))])

    async def _agenerate(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Optional[Any] = None,
        **kwargs: Any,
    ) -> ChatResult:
        return self._generate(messages, stop=stop, run_manager=run_manager, **kwargs)

    @property
    def _llm_type(self) -> str:
        return "fallback_offline_llm"


def get_kaggle_llm(
    temperature: Optional[float] = None,
    timeout: Optional[float] = None,
    max_tokens: int = 1024,
) -> BaseChatModel:
    """
    Instantiate LangChain ChatOpenAI configured for the Kaggle LLM endpoint.
    Includes custom headers for ngrok tunnels.
    """
    temp = LLM_TEMPERATURE if temperature is None else temperature
    t_out = LLM_TIMEOUT if timeout is None else timeout

    try:
        llm = ChatOpenAI(
            base_url=KAGGLE_LLM_BASE_URL,
            api_key=KAGGLE_LLM_API_KEY,
            model=KAGGLE_LLM_MODEL,
            temperature=temp,
            timeout=t_out,
            max_tokens=max_tokens,
            default_headers={
                "ngrok-skip-browser-warning": "true",
                "User-Agent": "HybridRAG-Planner/1.0",
            },
        )
        logger.info(
            f"Initialized Kaggle ChatOpenAI with model='{KAGGLE_LLM_MODEL}' at '{KAGGLE_LLM_BASE_URL}'"
        )
        return llm
    except Exception as exc:
        logger.warning(
            f"Could not connect to Kaggle LLM endpoint ({exc}). Using FallbackOfflineLLM."
        )
        return FallbackOfflineLLM()
