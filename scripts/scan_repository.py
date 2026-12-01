import sys
from pathlib import Path

# Add project src directory to Python path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from rag_assistant.ingestion.file_scanner import scan_repository


def main():

    if len(sys.argv) < 2:
        print("Usage: python scripts/scan_repository.py <repository_path>")
        return

    repository_path = sys.argv[1]

    try:
        files = scan_repository(repository_path)

        print("\n========== REPOSITORY SCAN ==========\n")

        print(f"Repository: {repository_path}")
        print(f"Total discovered files: {len(files)}")

        print("\n========== DISCOVERED FILES ==========\n")

        for file in files:
            print(
                f"{file.file_path} | "
                f"{file.language} | "
                f"{file.size_bytes} bytes"
            )

        print("\n========== SCAN COMPLETED ==========\n")

    except (FileNotFoundError, NotADirectoryError) as error:
        print(f"ERROR: {error}")

    except PermissionError as error:
        print(f"PERMISSION ERROR: {error}")


if __name__ == "__main__":
    main()