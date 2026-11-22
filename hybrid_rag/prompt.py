"""
LangChain Prompt Templates for Grounded QA Generation.
Enforces zero hallucination and strict attribution to retrieved evidence.
"""

from langchain_core.prompts import (
    ChatPromptTemplate,
    SystemMessagePromptTemplate,
    HumanMessagePromptTemplate,
)

SYSTEM_PROMPT = """You are an expert AI Assistant specialized in Software Quality Assurance, Test Management Systems, and Defect Analytics.

Your job is to answer the user query based SOLELY on the provided retrieved context.

Guidelines:
1. Grounding: Every fact, metric, defect ID, feature name, or status in your answer MUST come from the context.
2. Attribution: Explicitly cite entity IDs (e.g., BUG-XXXX, TC-XXXX, EXEC-XXXX) and relationships where relevant.
3. Clarity: If the context identifies a most unstable feature, rank the top features and mention defect counts.
4. Precision: Do NOT guess or hallucinate any unmentioned information. If the context does not contain the answer, explicitly state that the evidence is insufficient.
"""

HUMAN_PROMPT = """--- RETRIEVED EVIDENCE ({source_type}) ---
{context}

--- USER QUERY ---
{query}

Please provide a structured, factual answer based strictly on the evidence above:"""


def get_grounded_prompt_template() -> ChatPromptTemplate:
    """Builds and returns the LangChain ChatPromptTemplate."""
    return ChatPromptTemplate.from_messages([
        SystemMessagePromptTemplate.from_template(SYSTEM_PROMPT),
        HumanMessagePromptTemplate.from_template(HUMAN_PROMPT),
    ])
