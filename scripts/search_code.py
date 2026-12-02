import argparse

from rag_assistant.search import HybridSearchEngine


def main():

    parser = argparse.ArgumentParser(description="Search the indexed source code.")

    parser.add_argument(
        "query",
        help="Question or code-related search query.",
    )

    parser.add_argument(
        "--database",
        default="data/search_index.db",
        help="Path to the search index database.",
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=5,
        help="Maximum number of results.",
    )

    args = parser.parse_args()

    engine = HybridSearchEngine(database_path=args.database,)

    results = engine.search(
        query=args.query,
        top_k=args.limit,
    )

    if not results:
        print("\nNo matching code was found.")
        return

    print("\nHybrid Search Results")
    print("=" * 70)

    for index, result in enumerate(results, start=1):

        print(f"\nResult {index}")
        print("-" * 70)

        print(f"File: {result.file_path}")
        print(f"Language: {result.language}")
        print(f"Type: {result.chunk_type}")
        print(f"Symbol: {result.symbol_name or 'Module'}")

        print(
            f"Lines: {result.start_line}-{result.end_line}"
        )

        print(f"Commit: {result.commit_sha}")
        print(f"Ranking score: {result.score:.6f}")

        print(
            "Matched by: "
            + ", ".join(result.matched_by)
        )

        print("\nCode:")
        print(result.content)


if __name__ == "__main__":
    main()