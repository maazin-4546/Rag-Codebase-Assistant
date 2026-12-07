from functools import lru_cache

from rag_assistant.search.hybrid_search import (HybridSearchEngine)
from rag_assistant.llm.answer_generator import (RAGAnswerGenerator)


@lru_cache(maxsize=1)
def get_search_engine():
    return HybridSearchEngine()


@lru_cache(maxsize=1)
def get_answer_generator():
    return RAGAnswerGenerator()


def search_code(
    repository_id: str,
    query: str,
    top_k: int = 5,
    include_history: bool = True,
    source_types: list[str] | None = None,
):

    engine = get_search_engine()

    return engine.search(
        query=query,
        repository_id=repository_id,
        top_k=top_k,
        include_history=include_history,
        source_types=source_types,
    )


def ask_codebase(
    repository_id: str,
    question: str,
    top_k: int = 5,
    include_history: bool = True,
    source_types: list[str] | None = None,
):

    search_results = search_code(
        repository_id=repository_id,
        query=question,
        top_k=top_k,
        include_history=include_history,
        source_types=source_types,
    )

    answer_generator = get_answer_generator()

    return answer_generator.generate_answer(
        question=question,
        search_results=search_results,
    )
