from pathlib import Path

from rag_assistant.ingestion.code_chunker import get_repository_commit

from rag_assistant.ingestion.repository_scanner import (
    scan_repository_safely,
)

from rag_assistant.indexing.symbol_extractor import (
    extract_symbols,
)

from rag_assistant.indexing.symbol_models import (
    SymbolRecord,
    SymbolReference,
)

def build_symbol_index(
    repository_path: str,
) -> tuple[list[SymbolRecord], list[SymbolReference]]:

    root_path = Path(repository_path).resolve()

    # STEP 1: Run security scan before reading source contents.
    scan_result = scan_repository_safely(
        str(root_path)
    )

    # STEP 2: Get the exact repository commit.
    from rag_assistant.ingestion.code_chunker import (
        get_repository_commit,
    )

    commit_sha = get_repository_commit(root_path)

    all_symbols = []
    all_references = []

    # STEP 3: Process only security-approved files.
    for file_record in scan_result.safe_files:

        symbols, references = extract_symbols(
            source=(root_path / file_record.file_path).read_bytes(),
            file_path=file_record.file_path,
            language=file_record.language,
            commit_sha=commit_sha,
        )

        all_symbols.extend(symbols)
        all_references.extend(references)
    
    # STEP 4: Resolve references across the entire repository.
    symbols_by_name = {}

    for symbol in all_symbols:
        symbols_by_name.setdefault(
            symbol.name,
            [],
        ).append(symbol)

    for reference in all_references:

        matches = symbols_by_name.get(
            reference.symbol_name,
            [],
        )

        # Resolve only unambiguous matches.
        if len(matches) == 1:
            reference.resolved_symbol_id = (
                matches[0].symbol_id
            )

        else:
            reference.resolved_symbol_id = None

    return all_symbols, all_references