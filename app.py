"""
Streamlit Chatbot Frontend for Hybrid RAG Assistant.
Connects directly to the existing HybridRAGWorkflow without modifying backend pipelines.
"""

import asyncio
import logging
import sys
import threading
from pathlib import Path
from typing import Any, Coroutine, TypeVar

import streamlit as st

# Ensure RAG3 root is in sys.path so hybrid_rag imports resolve cleanly
ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from hybrid_rag.workflow import HybridRAGWorkflow

logger = logging.getLogger("hybrid_rag.frontend")

T = TypeVar("T")


class _AsyncLoopRunner:
    """
    Runs a single persistent asyncio event loop on a dedicated daemon thread.
    Ensures Neo4j, LightRAG, and AsyncExitStack resources remain bound to the
    same event loop across all Streamlit reruns.
    """

    def __init__(self) -> None:
        self._loop = asyncio.new_event_loop()
        self._lock = threading.Lock()
        self._thread = threading.Thread(
            target=self._run_loop,
            name="hybrid-rag-async-loop",
            daemon=True,
        )
        self._thread.start()

    def _run_loop(self) -> None:
        asyncio.set_event_loop(self._loop)
        self._loop.run_forever()

    def run(self, coro: Coroutine[Any, Any, T]) -> T:
        """Execute a coroutine on the persistent loop and return its result."""
        with self._lock:
            future = asyncio.run_coroutine_threadsafe(coro, self._loop)
            return future.result()


@st.cache_resource(show_spinner=False)
def _get_async_runner() -> _AsyncLoopRunner:
    """Create and cache the persistent asyncio loop runner."""
    return _AsyncLoopRunner()


@st.cache_resource(show_spinner="Initializing Hybrid RAG Assistant...")
def _get_workflow() -> HybridRAGWorkflow:
    """
    Initialize and cache HybridRAGWorkflow once across reruns and queries
    so models, embeddings, and database drivers are reused.
    """
    runner = _get_async_runner()
    workflow = HybridRAGWorkflow()
    runner.run(workflow.initialize())
    return workflow


def _run_query(query: str) -> str:
    """Execute a user query through HybridRAGWorkflow and return only result['answer']."""
    workflow = _get_workflow()
    runner = _get_async_runner()
    result = runner.run(workflow.run(query))
    answer = result.get("answer") if isinstance(result, dict) else None
    if not answer or not isinstance(answer, str):
        return "I could not generate a response for that query. Please try rephrasing your question."
    return answer


def _inject_styles() -> None:
    """Apply clean, modern, ChatGPT-inspired styling."""
    st.markdown(
        """
        <style>
        /* Layout & container */
        .block-container {
            max-width: 820px;
            padding-top: 2rem;
            padding-bottom: 5rem;
        }

        /* Header styling */
        .app-header-title {
            font-size: 1.75rem;
            font-weight: 700;
            letter-spacing: -0.02em;
            margin: 0;
            line-height: 1.2;
        }
        .app-header-subtitle {
            font-size: 0.95rem;
            opacity: 0.72;
            margin-top: 0.25rem;
            margin-bottom: 0;
        }
        .header-divider {
            border: none;
            border-top: 1px solid rgba(128, 128, 128, 0.22);
            margin: 0.9rem 0 1.4rem 0;
        }

        /* Welcome card */
        .welcome-box {
            border: 1px solid rgba(128, 128, 128, 0.22);
            border-radius: 14px;
            padding: 1.5rem 1.75rem;
            margin: 2rem 0 1.5rem 0;
            background: rgba(128, 128, 128, 0.04);
        }
        .welcome-box h3 {
            margin: 0 0 0.5rem 0;
            font-size: 1.15rem;
            font-weight: 600;
        }
        .welcome-box p {
            margin: 0;
            font-size: 0.95rem;
            line-height: 1.55;
            opacity: 0.85;
        }

        /* Separate alignment for user vs assistant messages */
        div[data-testid="stChatMessage"]:has(div[data-testid="stChatMessageAvatarUser"]) {
            flex-direction: row-reverse;
            text-align: right;
            background: transparent;
        }
        div[data-testid="stChatMessage"]:has(div[data-testid="stChatMessageAvatarUser"])
            div[data-testid="stChatMessageContent"] {
            background-color: rgba(99, 102, 241, 0.12);
            border: 1px solid rgba(99, 102, 241, 0.22);
            border-radius: 16px 16px 4px 16px;
            padding: 0.75rem 1.05rem;
            max-width: 78%;
            margin-left: auto;
            text-align: left;
        }

        div[data-testid="stChatMessage"]:has(div[data-testid="stChatMessageAvatarAssistant"]) {
            background: transparent;
        }
        div[data-testid="stChatMessage"]:has(div[data-testid="stChatMessageAvatarAssistant"])
            div[data-testid="stChatMessageContent"] {
            padding: 0.35rem 0.25rem;
            max-width: 92%;
        }

        /* Markdown tables & code blocks */
        div[data-testid="stChatMessageContent"] table {
            width: 100%;
            border-collapse: collapse;
            margin: 0.75rem 0;
            font-size: 0.92rem;
        }
        div[data-testid="stChatMessageContent"] th,
        div[data-testid="stChatMessageContent"] td {
            border: 1px solid rgba(128, 128, 128, 0.28);
            padding: 0.45rem 0.7rem;
            text-align: left;
        }
        div[data-testid="stChatMessageContent"] pre {
            border-radius: 10px;
        }

        /* Responsive adjustments */
        @media (max-width: 640px) {
            .block-container {
                padding-top: 1.1rem;
                padding-left: 0.85rem;
                padding-right: 0.85rem;
            }
            div[data-testid="stChatMessage"]:has(div[data-testid="stChatMessageAvatarUser"])
                div[data-testid="stChatMessageContent"] {
                max-width: 88%;
            }
            div[data-testid="stChatMessage"]:has(div[data-testid="stChatMessageAvatarAssistant"])
                div[data-testid="stChatMessageContent"] {
                max-width: 100%;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _render_header() -> None:
    """Render the application header and New Chat button."""
    title_col, action_col = st.columns([4, 1], vertical_alignment="center")
    with title_col:
        st.markdown(
            """
            <div>
                <h1 class="app-header-title">Hybrid RAG Assistant</h1>
                <p class="app-header-subtitle">Intelligent ERP Knowledge Assistant</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with action_col:
        if st.button("New Chat", use_container_width=True, type="secondary"):
            st.session_state.messages = []
            st.rerun()

    st.markdown('<hr class="header-divider">', unsafe_allow_html=True)


def _render_welcome() -> None:
    """Render a simple welcome message before the first query."""
    st.markdown(
        """
        <div class="welcome-box">
            <h3>Welcome to Hybrid RAG Assistant</h3>
            <p>
                Ask questions about your ERP knowledge base, features, test cases,
                or reported defects. Enter a question below to begin.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    st.set_page_config(
        page_title="Hybrid RAG Assistant",
        page_icon="💬",
        layout="centered",
        initial_sidebar_state="collapsed",
    )

    _inject_styles()

    if "messages" not in st.session_state:
        st.session_state.messages = []

    _render_header()

    if not st.session_state.messages:
        _render_welcome()
    else:
        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])

    if prompt := st.chat_input("Ask a question..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Generating response..."):
                try:
                    answer = _run_query(prompt)
                except Exception as exc:
                    logger.exception("Error processing user query: %s", exc)
                    st.error(
                        "Unable to process your request right now. Please try again."
                    )
                    return

            st.markdown(answer)

        st.session_state.messages.append({"role": "assistant", "content": answer})


if __name__ == "__main__":
    main()
