"""Long-term memory.

Two layers: the core memory (`core.py`), a small text in every conversation's system prompt, and structured long-term
memories (`records.py`, `edges.py`) searched through RAG (`searchable.py`). Both live in a LangGraph store
(`backend.py`). `extract.py` and `maintain.py` are the LLM-driven parts (writing memories after a turn, tidying them).
The older Markdown memory files are still read by RAG (`files.py`).
"""

# Design notes (the author's original, as implemented):
# important memory: add to context -> the core memory (core.py): a small text in the system prompt of every conversation,
#   kept by the LLM itself, its size capped in code
# normal memory: add to database for RAG -> the long-term memories (records.py), stored in the LangGraph store and indexed
#   by RAG (searchable.py)
# memory score: importance given by the LLM when created, recency, how often it is used -> models.strength (importance that
#   fades with disuse and grows with use, used to order lists and to pick what to tidy); the rank in a RAG search is
#   computed at search time and not stored
# auto re-evaluation every 100 memories: clear out dated ones and create possible reflections -> maintain.py
# auto add information to new memory (can be turned off in chat) -> extract.py after each turn, switch `memory_auto`
# categorised memory: long_term (the user is an engineer), short_term (a meeting at a cafe on Friday: expires after its
#   event_time), experience (ways to do tasks without making mistakes)
# auto check the Directed Acyclic Graph -> edges.link refuses a link that would create a cycle

from tools.memory.files import TEXT_SUFFIXES, iter_memory_files, memory_root, project_root, read_text_file

__all__ = ["TEXT_SUFFIXES", "iter_memory_files", "memory_root", "project_root", "read_text_file"]
