"""
AgenticScholar — Groq LLM Client
Wraps langchain-groq for use across all agents.
Provides both streaming and non-streaming interfaces.
"""
from __future__ import annotations

from functools import lru_cache
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage

from app.utils.config import get_settings
from app.utils.logger import logger


@lru_cache(maxsize=1)
def get_llm(temperature: float = 0.1) -> ChatGroq:
    """
    Return a cached ChatGroq instance.
    Temperature 0.1 for factual agent tasks (planner, reviewer).
    """
    settings = get_settings()
    logger.info(f"Initialising Groq LLM: {settings.groq_model}")
    return ChatGroq(
        api_key=settings.groq_api_key,
        model=settings.groq_model,
        temperature=temperature,
        max_tokens=2048,
    )


def llm_call(system_prompt: str, user_prompt: str) -> str:
    """
    Single synchronous LLM call. Returns the text content.
    """
    llm = get_llm()
    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_prompt),
    ]
    try:
        response = llm.invoke(messages)
        return response.content.strip()
    except Exception as e:
        logger.error(f"LLM call failed: {e}")
        raise
