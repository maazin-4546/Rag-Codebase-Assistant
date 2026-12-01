import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from rag_assistant.indexing.symbol_indexer import (build_symbol_index)

def main():

    if len(sys.argv) < 2:
        print(
            "Usage: python scripts/build_symbol_index.py "
            "<repository_path>"
        )
        return

    repository_path = sys.argv[1]

    try:
        symbols, references = build_symbol_index(repository_path)

        print("\n========== SYMBOL INDEX ==========\n")

        print(f"Total symbols: {len(symbols)}")
        print(f"Total references: {len(references)}")

        print("\n========== SYMBOL DEFINITIONS ==========\n")

        for symbol in symbols:
            print(
                f"{symbol.symbol_type.upper()} | "
                f"{symbol.qualified_name} | "
                f"{symbol.file_path} | "
                f"Lines: {symbol.start_line}-{symbol.end_line}"
            )

        print("\n========== SYMBOL REFERENCES ==========\n")

        for reference in references:
            resolved = (
                reference.resolved_symbol_id
                if reference.resolved_symbol_id
                else "Unresolved"
            )

            print(
                f"{reference.reference_type} | "
                f"{reference.symbol_name} | "
                f"{reference.file_path} | "
                f"Line: {reference.line_number} | "
                f"Resolution: {resolved}"
            )

        print("\n========== INDEXING COMPLETED ==========\n")

    except (FileNotFoundError, NotADirectoryError, RuntimeError, PermissionError) as error:
        print(f"ERROR: {error}")

if __name__ == "__main__":
    main()