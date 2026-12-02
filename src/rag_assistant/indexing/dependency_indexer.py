from pathlib import Path

from rag_assistant.ingestion.repository_scanner import (scan_repository_safely)
from rag_assistant.ingestion.code_chunker import get_repository_commit

from rag_assistant.indexing.dependency_extractor import (extract_dependencies)
from rag_assistant.indexing.dependency_models import (DependencyMapResult)
from rag_assistant.indexing.symbol_extractor import (extract_symbols)


def build_dependency_map(repository_path: str) -> DependencyMapResult:
    root_path = Path(repository_path).resolve()

    if not root_path.exists() or not root_path.is_dir():
        raise ValueError("Repository path does not exist or is not a directory.")

    # Security scan must complete before source files are read.
    scan_result = scan_repository_safely(str(root_path))

    commit_sha = get_repository_commit(root_path)

    safe_files = scan_result.safe_files

    repository_files = {
        file.file_path.replace("\\", "/")
        for file in safe_files
    }

    all_edges = []
    all_symbols = []

    for file_record in safe_files:
        file_path = file_record.file_path.replace("\\", "/")
        absolute_path = root_path / file_record.file_path

        try:
            source = absolute_path.read_bytes()
        except OSError:
            continue

        # Extract definitions using the existing Symbol Index.
        extracted_result = extract_symbols(
            source=source,
            file_path=file_path,
            language=file_record.language,
            commit_sha=commit_sha,
        )

        # Handle both supported return structures:
        # 1. A list of SymbolRecord objects.
        # 2. A tuple containing (symbols, references).
        if isinstance(extracted_result, tuple):
            symbols = extracted_result[0]
        else:
            symbols = extracted_result

        # Ensure we only add individual symbol records.
        for symbol in symbols:
            if isinstance(symbol, list):
                all_symbols.extend(symbol)
            else:
                all_symbols.append(symbol)


        all_symbols.extend(symbols)

        # Extract imports, function calls and route handlers.
        edges = extract_dependencies(
            source=source,
            file_path=file_path,
            language=file_record.language,
            commit_sha=commit_sha,
            repository_files=repository_files,
        )

        all_edges.extend(edges)

    # Build a lookup of symbol names.
    symbol_lookup = {}

    for symbol in all_symbols:
        symbol_lookup.setdefault(symbol.name, []).append(symbol)

    # Resolve function calls and route handlers only when
    # exactly one matching symbol exists in the repository.
    for edge in all_edges:
        if edge.relation_type not in {"CALLS", "ROUTE_HANDLER"}:
            continue

        matching_symbols = symbol_lookup.get(edge.target, [])

        if len(matching_symbols) == 1:
            edge.target_file = matching_symbols[0].file_path
            edge.resolved = True

    resolved_count = sum(1 for edge in all_edges if edge.resolved)

    return DependencyMapResult(
        repository_path=str(root_path),
        commit_sha=commit_sha,
        total_files_analyzed=len(safe_files),
        total_dependencies=len(all_edges),
        resolved_dependencies=resolved_count,
        unresolved_dependencies=len(all_edges) - resolved_count,
        edges=all_edges,
    )