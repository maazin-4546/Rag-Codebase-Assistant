import argparse

from pathlib import Path

from rag_assistant.ingestion.repository_scanner import (scan_repository_safely)

from rag_assistant.ingestion.code_chunker import (
    get_repository_commit,
    chunk_repository_files,
)

from rag_assistant.indexing.symbol_extractor import (extract_symbols)

from rag_assistant.search import HybridSearchEngine


def main():

    parser = argparse.ArgumentParser(description="Build the persistent hybrid code search index.")

    parser.add_argument(
        "repository_path",
        help="Path to the repository being indexed.",
    )

    parser.add_argument(
        "--database",
        default="data/search_index.db",
        help="SQLite search index database path.",
    )

    args = parser.parse_args()

    repository_path = Path(args.repository_path).resolve()

    if not repository_path.is_dir():
        raise SystemExit("Repository path does not exist.")

    print("\nRunning security scan...")

    scan_result = scan_repository_safely(str(repository_path))

    if scan_result.secret_scan.has_secrets:
        print(
            "Warning: Secret findings were detected. "
            "Flagged files will be excluded."
        )

    safe_files = scan_result.safe_files

    print(f"Safe files available: {len(safe_files)}")

    commit_sha = get_repository_commit(repository_path)

    print(f"Repository commit: {commit_sha}")

    # Generate code-aware chunks using the existing Step 5 component.
    print("\nGenerating code chunks...")
    
    chunks = chunk_repository_files(
        repository_path=repository_path,
        safe_files=safe_files,
    )

    print(f"Generated chunks: {len(chunks)}")

    # Extract symbol definitions using the existing Step 7 component.    
    print("\nExtracting symbol definitions...")

    symbols = []
    references = []

    for file_record in safe_files:

        absolute_path = repository_path / file_record.file_path

        try:
            source = absolute_path.read_bytes()
        except OSError:
            continue

        file_symbols, file_references = extract_symbols(
            source=source,
            file_path=file_record.file_path.replace("\\", "/"),
            language=file_record.language,
            commit_sha=commit_sha,
        )

        symbols.extend(file_symbols)
        references.extend(file_references)

    print(f"Extracted symbols: {len(symbols)}")
    print(f"Extracted references: {len(references)}")

    # Persist chunks, embeddings and symbols.
    print("\nBuilding hybrid search index...")

    engine = HybridSearchEngine(
        database_path=args.database,
    )

    result = engine.index_repository(
        chunks=chunks,
        symbols=symbols,
        replace_existing=True,
    )

    print("\nSearch Index Created Successfully")
    print("=" * 50)

    print(f"Indexed chunks: {result['indexed_chunks']}")
    print(f"Indexed symbols: {result['indexed_symbols']}")
    print(
        "Embedding dimensions: "
        f"{result['embedding_dimensions']}"
    )
    print(f"Database: {args.database}")


if __name__ == "__main__":
    main()