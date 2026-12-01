from dataclasses import dataclass

from rag_assistant.ingestion.file_scanner import (
    FileRecord,
    scan_repository,
)

from rag_assistant.ingestion.secret_scanner import (
    SecretScanResult,
    scan_repository_for_secrets,
)


@dataclass
class RepositoryScanResult:
    total_discovered_files: int
    total_excluded_files: int
    safe_files: list[FileRecord]
    secret_scan: SecretScanResult


def scan_repository_safely(repository_path: str) -> RepositoryScanResult:

    # STEP 1: Scan the repository for secrets FIRST.
    secret_scan_result = scan_repository_for_secrets(repository_path)

    # STEP 2: Discover supported repository files.
    discovered_files = scan_repository(repository_path)

    # STEP 3: Create a set of files flagged by Gitleaks.
    excluded_files = {
        path.replace("\\", "/").lower()
        for path in secret_scan_result.excluded_files
    }

    # STEP 4: Remove all secret-flagged files.
    safe_files = [
        file
        for file in discovered_files
        if file.file_path.replace("\\", "/").lower()
        not in excluded_files
    ]

    return RepositoryScanResult(
        total_discovered_files=len(discovered_files),
        total_excluded_files=(len(discovered_files) - len(safe_files)),
        safe_files=safe_files,
        secret_scan=secret_scan_result,
    )