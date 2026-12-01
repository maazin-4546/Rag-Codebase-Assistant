import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from rag_assistant.ingestion.repository_scanner import (scan_repository_safely)


def main():

    if len(sys.argv) < 2:
        print(
            "Usage: python scripts/scan_repository.py "
            "<repository_path>"
        )
        return

    repository_path = sys.argv[1]

    try:
        result = scan_repository_safely(repository_path)

        print("\n========== SECURITY SCAN ==========\n")

        print(
            f"Secret findings: "
            f"{len(result.secret_scan.findings)}"
        )

        print(
            f"Files excluded: "
            f"{result.total_excluded_files}"
        )

        print(
            f"Safe files: "
            f"{len(result.safe_files)}"
        )

        if result.secret_scan.findings:
            print("\n========== SECRET FINDINGS ==========\n")

            for finding in result.secret_scan.findings:
                print(
                    f"{finding.file_path} | "
                    f"Line: {finding.line_number} | "
                    f"Rule: {finding.rule_id}"
                )

        print("\n========== SAFE FILES ==========\n")

        for file in result.safe_files:
            print(
                f"{file.file_path} | "
                f"{file.language} | "
                f"{file.size_bytes} bytes"
            )

        print("\n========== SCAN COMPLETED ==========\n")

    except (FileNotFoundError, NotADirectoryError, RuntimeError, PermissionError) as error:
        print(f"ERROR: {error}")


if __name__ == "__main__":
    main()