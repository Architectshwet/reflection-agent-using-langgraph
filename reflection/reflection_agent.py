from langgraph.checkpoint.memory import MemorySaver

from reflection.agents.reflection_analyst import create_reflection_analyst_agent
from reflection.state.checkpointer import get_checkpointer
from reflection.state.store import get_store
from reflection.utils.logger import get_logger

logger = get_logger(__name__)

_reflection_agent = None
_use_memory_checkpointer = False


def create_reflection_agent(use_memory_checkpointer: bool = False):
    if use_memory_checkpointer:
        checkpointer = MemorySaver()
        logger.info("Using in-memory checkpointer for development")
    else:
        checkpointer = get_checkpointer()
        if checkpointer is None:
            raise RuntimeError("POSTGRESQL_URL checkpointer is not available")

    store = get_store()
    reflection_agent = create_reflection_analyst_agent(
        checkpointer=checkpointer,
        store=store,
    )
    logger.info("Reflection Agent compiled successfully")
    return reflection_agent


def initialize_reflection_agent(use_memory_checkpointer: bool = False):
    global _use_memory_checkpointer
    _use_memory_checkpointer = use_memory_checkpointer
    logger.info("Reflection Agent config initialized (agents created on-the-fly)")
    return None


def create_reflection_agent_for_request():
    return create_reflection_agent(use_memory_checkpointer=_use_memory_checkpointer)


def get_reflection_agent():
    if _reflection_agent is None:
        raise RuntimeError(
            "Reflection agent has not been initialized. "
            "Call initialize_reflection_agent() after checkpointer.setup() in application lifespan."
        )
    return _reflection_agent


def reset_reflection_agent():
    global _reflection_agent
    _reflection_agent = None
    logger.info("Reflection Agent reset")


def create_reflection_agent_dev():
    return create_reflection_agent(use_memory_checkpointer=True)
