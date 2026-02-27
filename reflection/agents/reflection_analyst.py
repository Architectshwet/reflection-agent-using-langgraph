import operator
import os
from typing import Annotated

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode
from pydantic import BaseModel, Field
from typing_extensions import TypedDict

from reflection.tools.web_search_tools import web_search
from reflection.utils.logger import get_logger

logger = get_logger(__name__)


class ReflectionState(TypedDict):
    messages: Annotated[list, operator.add]
    research: str
    user_response: str
    critique: str
    iterations: int


class ResearcherOutput(BaseModel):
    research: str = Field(
        description="Detailed research material with answer, supporting evidence, and source URLs.",
    )
    user_response: str = Field(
        description="Concise, user-facing final answer with key facts and source links.",
    )


reflection_llm = ChatOpenAI(
    model=os.getenv("OPENAI_MODEL_REFLECTION", "gpt-5.1"),
    temperature=float(os.getenv("OPENAI_TEMPERATURE_REFLECTION", 0.2)),
)
reflection_output_llm = reflection_llm.with_structured_output(ResearcherOutput)
MAX_ITERATIONS = int(os.getenv("REFLECTION_MAX_ITERATIONS", "10"))


def _to_text_content(content: object) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, dict) and block.get("type") == "text":
                text = block.get("text")
                if isinstance(text, str):
                    parts.append(text)
        return " ".join(parts)
    return str(content)


def researcher_node(state: ReflectionState):
    llm_with_tools = reflection_llm.bind_tools([web_search])

    iteration = state.get("iterations", 0)
    critique = state.get("critique", "")
    feedback_prompt = (
        f"\nPrevious Critique: {critique}\nAddress the missing points with new search queries.\n"
        if critique
        else ""
    )

    system_prompt = SystemMessage(
        f"""
        You are a research agent with web search capabilities.
        {feedback_prompt}
        INSTRUCTIONS:
        1. MUST use web_search tool first to gather information.
        2. After tool output, provide a high-quality draft that includes:
           - Direct answer to user question
           - Evidence with title, snippet, and URL (at least 2 sources when available)
           - Brief optional context when helpful
        3. Use only information from web_search output.
        4. If no reliable evidence is available, clearly say so.

        Always call web_search before your final response when useful.
    """
    )

    messages = [system_prompt] + state["messages"]
    response = llm_with_tools.invoke(messages)
    response_text = _to_text_content(getattr(response, "content", ""))

    if hasattr(response, "tool_calls") and response.tool_calls:
        logger.info(
            "RESEARCHER iteration=%s tool=%s args=%s",
            iteration,
            response.tool_calls[0].get("name", "?"),
            response.tool_calls[0].get("args", {}),
        )
        return {"messages": [response]}

    user_query = ""
    for message in reversed(state["messages"]):
        if isinstance(message, HumanMessage):
            user_query = _to_text_content(message.content).strip()
            break

    output_system_prompt = SystemMessage(
        """
        Convert the draft into a strict typed output with these fields:
        - research: detailed and critique-ready
        - user_response: concise and user-facing
        Keep all facts and URLs unchanged.
        """
    )
    output_prompt = HumanMessage(
        f"""
        Convert this researcher draft into a strict Pythonic schema with two fields:
        - research: detailed research material for critique
        - user_response: concise final answer for the user

        USER_QUESTION:
        {user_query}

        DRAFT_RESPONSE:
        {response_text}

        Keep facts and URLs intact. Do not invent facts.
        If draft has no reliable evidence, set both fields to:
        I could not find reliable web evidence to answer this question.
        """
    )
    try:
        structured_output = reflection_output_llm.invoke([output_system_prompt, output_prompt])
        research = structured_output.research.strip()
        user_response = structured_output.user_response.strip()
    except Exception as exc:
        logger.warning("RESEARCHER iteration=%s structured_output_failed=%s", iteration, exc)
        fallback_text = response_text.strip()
        research = fallback_text
        user_response = fallback_text

    logger.info("RESEARCHER iteration=%s output=%s", iteration, user_response)

    return {
        "messages": [response],
        "research": research,
        "user_response": user_response,
    }


def critique_node(state: ReflectionState):
    messages = state["messages"]
    iteration = state.get("iterations", 0)
    research_content = state.get("research", "") or (_to_text_content(messages[-1].content) if messages else "")
    logger.info("CRITIQUE iteration=%s research_content=%s", iteration, research_content)

    system_prompt = SystemMessage(
        """
        You are a critique agent. Evaluate if research is good enough.

        Check:
        1. Does it answer the main question?
        2. Is there reasonable detail?

        Response Format:
        DECISION: APPROVE or REVISE

        Be lenient. APPROVE if research is decent enough.
        Only REVISE if critical information is completely missing.
    """
    )
    critique_prompt = HumanMessage(
        f"""
        Evaluate this research:
        {research_content}
        """
    )
    # logger.info("CRITIQUE iteration=%s prompt=%s", iteration, _to_text_content(critique_prompt.content))

    response = reflection_llm.invoke([system_prompt, critique_prompt])
    critique_text = _to_text_content(response.content)
    logger.info("CRITIQUE iteration=%s output=%s", iteration + 1, critique_text)

    return {
        "critique": critique_text,
        "research": research_content,
        "iterations": iteration + 1,
    }


def should_continue(state: ReflectionState):
    messages = state.get("messages", [])
    if not messages:
        return "critique"
    last: BaseMessage = messages[-1]

    if hasattr(last, "tool_calls") and last.tool_calls:
        return "tools"
    return "critique"


def check_approval(state: ReflectionState):
    critique = state.get("critique", "")
    iterations = state.get("iterations", 0)

    if iterations >= MAX_ITERATIONS:
        logger.info("[SYSTEM] Max iterations (%s) reached. Stopping...", MAX_ITERATIONS)
        return END

    if "APPROVE" in critique.upper():
        logger.info("[SYSTEM] Research approved after (%s iterations).", iterations)
        return END

    logger.info("[SYSTEM] Revision needed. continuing iteration %s", iterations + 1)
    return "researcher"


def create_reflection_analyst_agent(checkpointer=None, store=None):
    builder = StateGraph(ReflectionState)

    builder.add_node("researcher", researcher_node)
    builder.add_node("critique", critique_node)
    builder.add_node("tools", ToolNode([web_search]))

    builder.add_edge(START, "researcher")
    builder.add_conditional_edges("researcher", should_continue, ["tools", "critique"])
    builder.add_edge("tools", "researcher")
    builder.add_conditional_edges("critique", check_approval, ["researcher", END])

    graph = builder.compile(checkpointer=checkpointer, store=store)
    logger.info("Reflection analyst graph compiled successfully")
    return graph
