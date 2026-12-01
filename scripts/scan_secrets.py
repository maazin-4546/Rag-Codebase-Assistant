import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from rag_assistant.ingestion.secret_scanner import (scan_repository_for_secrets,)

def main():
    if len(sys.argv) < 2:
        print(
            "Usage: python scripts/scan_secrets.py "
            "<repository_path>"
        )
        return

    repository_path = sys.argv[1]

    try:
        result = scan_repository_for_secrets(repository_path)

        print("\n========== SECRET SCAN ==========\n")
        print(f"Repository: {result.scanned_repository}")
        print(f"Total findings: {len(result.findings)}")
        print(f"Files to exclude: {len(result.excluded_files)}")

        if result.findings:
            print("\n========== FINDINGS ==========\n")

            for finding in result.findings:
                print(
                    f"File: {finding.file_path} | "
                    f"Line: {finding.line_number} | "
                    f"Rule: {finding.rule_id}"
                )

            print(
                "\nWARNING: Files listed above must be "
                "excluded from ingestion."
            )
        else:
            print("\nNo secrets detected.")

        print("\n========== SCAN COMPLETED ==========\n")

    except (FileNotFoundError, NotADirectoryError, RuntimeError,) as error:
        print(f"ERROR: {error}")


if __name__ == "__main__":
    main()
