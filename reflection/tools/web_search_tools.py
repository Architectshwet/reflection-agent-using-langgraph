import os

from dotenv import load_dotenv
from langchain_core.tools import tool
from tavily import TavilyClient

from reflection.utils.logger import get_logger

logger = get_logger(__name__)
load_dotenv()


def _clean_text(text: str, limit: int = 450) -> str:
    compact = " ".join((text or "").split())
    if len(compact) <= limit:
        return compact
    return compact[:limit] + "..."


@tool("web_search")
def web_search(query: str, num_results: int = 5) -> str:
    """
    Use this tool whenever you need to access realtime or latest information.
    Search the web using Tavily.

    Args:
        query: Search query string
        num_results: Number of results to return (default: 5)

    Returns:
        Formatted search results with titles, descriptions, and URLs
    """
    logger.info("WEB_SEARCH input query=%s num_results=%s", query, num_results)
    api_key = os.getenv("TAVILY_API_KEY", "").strip()
    if not api_key:
        return "TAVILY_API_KEY is not configured."

    try:
        tavily_client = TavilyClient(api_key=api_key)
        response = tavily_client.search(
            query=query,
            max_results=num_results,
            search_depth="advanced",
            include_answer=True,
        )
        results = response.get("results", [])
        answer = response.get("answer", "")
    except Exception as exc:
        logger.error("web_search failed: %s", exc)
        return f"Search failed for '{query}': {exc}"

    if not results:
        return f"No results found for '{query}'"

    # Structured and concise output so researcher/critique prompts consume signal, not page noise.
    formatted_results = [
        "WEB_SEARCH TOOL OUTPUT",
        f"QUERY: {query}",
        f"RESULT_COUNT: {len(results)}",
    ]
    if answer:
        formatted_results.append(f"TAVILY_ANSWER: {_clean_text(str(answer), limit=350)}")
    formatted_results.append("RESULTS:")
    for i, result in enumerate(results, 1):
        title = result.get("title", "No title")
        href = result.get("url", "")
        body = result.get("content", "No description available")
        formatted_results.append(
            f"[{i}] TITLE: {_clean_text(title, limit=180)}\n"
            f"SNIPPET: {_clean_text(body, limit=420)}\n"
            f"URL: {href}"
        )

    output = "\n\n".join(formatted_results)
    logger.info("WEB_SEARCH output=%s", output)
    return output
