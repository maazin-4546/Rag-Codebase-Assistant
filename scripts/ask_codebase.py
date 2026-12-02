import argparse

from rag_assistant.search.hybrid_search import HybridSearchEngine
from rag_assistant.llm.answer_generator import (RAGAnswerGenerator)


def main():

    parser = argparse.ArgumentParser(
        description=("Ask questions about an indexed codebase using Gemini.")
    )

    parser.add_argument(
        "question",
        help="Your question about the repository.",
    )

    parser.add_argument(
        "--database",
        default="data/search_index.db",
        help="Path to the hybrid search database.",
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Number of code chunks to retrieve.",
    )

    args = parser.parse_args()

    print("\nSearching the indexed repository...")

    search_engine = HybridSearchEngine(database_path=args.database)

    search_results = search_engine.search(
        query=args.question,
        top_k=args.top_k,
    )

    if not search_results:
        print("\nNo relevant code was found.")
        return

    print(f"Retrieved {len(search_results)} code chunks.")

    print("\nGenerating answer using Google Gemini...")

    answer_generator = RAGAnswerGenerator()

    result = answer_generator.generate_answer(
        question=args.question,
        search_results=search_results,
    )

    print("\n" + "=" * 70)
    print("CODEBASE ASSISTANT ANSWER")
    print("=" * 70)

    print("\n" + result.answer)

    print("\n" + "=" * 70)
    print("CITATION VALIDATION")
    print("=" * 70)

    if result.validation is None:
        print("Validation: Not performed")

    elif result.validation.is_valid:
        print("Validation: PASSED")

        print(
            f"Valid citations: "
            f"{result.validation.citation_count}"
        )

    else:
        print("Validation: FAILED")

        for error in result.validation.errors:
            print(f"- {error}")

    if result.sources:

        print("\n" + "=" * 70)
        print("VERIFIED RETRIEVED SOURCES")
        print("=" * 70)

        for source in result.sources:

            print(
                f"\n[{source['source_id']}] "
                f"{source['file_path']}"
            )

            print(
                f"Lines: {source['start_line']}-"
                f"{source['end_line']}"
            )

            print(f"Commit: {source['commit_sha']}")

            if source["symbol_name"]:
                print(
                    f"Symbol: {source['symbol_name']}"
                )


if __name__ == "__main__":
    main()