import os

from functools import lru_cache
from dotenv import load_dotenv

from rag_assistant.search.hybrid_search import (HybridSearchEngine)
from rag_assistant.llm.answer_generator import (RAGAnswerGenerator)

load_dotenv()


@lru_cache(maxsize=1)
def get_search_engine():

    database_path = os.getenv("SEARCH_DATABASE_PATH", "data/search_index.db")

    return HybridSearchEngine(
        database_path=database_path,
    )


@lru_cache(maxsize=1)
def get_answer_generator():
    return RAGAnswerGenerator()


def search_code(
    query: str,
    top_k: int = 5,
):

    engine = get_search_engine()

    return engine.search(
        query=query,
        top_k=top_k,
    )


def ask_codebase(
    question: str,
    top_k: int = 5,
):

    search_results = search_code(
        query=question,
        top_k=top_k,
    )

    answer_generator = get_answer_generator()

    return answer_generator.generate_answer(
        question=question,
        search_results=search_results,
    )