import argparse
from rag_assistant.indexing.dependency_indexer import (build_dependency_map)


def main():
    parser = argparse.ArgumentParser(description="Build a dependency map for a source code repository.")

    parser.add_argument(
        "repository_path",
        help="Absolute path to the repository.",
    )

    args = parser.parse_args()

    try:
        result = build_dependency_map(args.repository_path)

        print("\nDependency Map Summary")
        print("=" * 60)

        print(f"Repository: {result.repository_path}")
        print(f"Commit SHA: {result.commit_sha}")
        print(f"Files analyzed: {result.total_files_analyzed}")
        print(f"Total dependencies: {result.total_dependencies}")
        print(f"Resolved dependencies: {result.resolved_dependencies}")
        print(f"Unresolved dependencies: {result.unresolved_dependencies}")

        print("\nDependency Details")
        print("=" * 60)

        for edge in result.edges:
            status = "RESOLVED" if edge.resolved else "UNRESOLVED"

            print(f"\nType: {edge.relation_type}")
            print(f"Source: {edge.source_file}")
            print(f"Target: {edge.target}")
            print(f"Target file: {edge.target_file or 'Not resolved'}")
            print(f"Line: {edge.line_number}")
            print(f"Status: {status}")

    except Exception as error:
        print(f"\nDependency map generation failed: {error}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()