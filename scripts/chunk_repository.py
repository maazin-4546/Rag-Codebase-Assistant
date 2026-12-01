import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from rag_assistant.ingestion.repository_scanner import (scan_repository_safely)
from rag_assistant.ingestion.code_chunker import (chunk_repository_files)


def main():

    if len(sys.argv) < 2:
        print(
            "Usage: python scripts/chunk_repository.py "
            "<repository_path>"
        )
        return

    repository_path = sys.argv[1]

    try:
        # STEP 1: Security scan and safe file discovery.
        scan_result = scan_repository_safely(repository_path)

        print("\n========== SECURITY SCAN ==========\n")
        print(
            f"Secret findings: "
            f"{len(scan_result.secret_scan.findings)}"
        )
        print(
            f"Safe files: "
            f"{len(scan_result.safe_files)}"
        )

        # STEP 2: Parse only approved files.
        chunks = chunk_repository_files(
            repository_path=repository_path,
            safe_files=scan_result.safe_files,
        )

        print("\n========== CHUNKING RESULTS ==========\n")
        print(f"Total chunks generated: {len(chunks)}")

        print("\n========== CHUNK DETAILS ==========\n")

        for chunk in chunks:
            print(
                f"Type: {chunk.chunk_type} | "
                f"Name: {chunk.symbol_name} | "
                f"File: {chunk.file_path} | "
                f"Lines: {chunk.start_line}-{chunk.end_line}"
            )

        print("\n========== CHUNKING COMPLETED ==========\n")

    except (FileNotFoundError, NotADirectoryError, RuntimeError, PermissionError) as error:
        print(f"ERROR: {error}")


if __name__ == "__main__":
    main()
