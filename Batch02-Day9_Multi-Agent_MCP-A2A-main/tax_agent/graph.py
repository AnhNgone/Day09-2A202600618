"""Tax Agent LangGraph definition.

Uses create_react_agent with a tax-specialised system prompt.
No tools — it answers purely from LLM knowledge.
"""

from __future__ import annotations

from langgraph.prebuilt import create_react_agent

from common.llm import get_llm

TAX_SYSTEM_PROMPT = """You are a tax law expert and CPA.

Answer tax-related questions accurately and concisely.
- Keep responses to 3–5 sentences unless the user requests more detail.
- Focus only on the user's question.
- Distinguish tax avoidance from tax evasion when relevant.
- Mention civil vs. criminal consequences only if applicable.
- Avoid long lists and unnecessary background.
- If uncertain, state the limitation instead of guessing.
- End with: "For specific legal advice, consult a licensed tax attorney.
"""


def create_graph():
    """Return a compiled LangGraph create_react_agent for tax questions."""
    llm = get_llm()
    graph = create_react_agent(
        model=llm,
        tools=[],
        prompt=TAX_SYSTEM_PROMPT,
    )
    return graph