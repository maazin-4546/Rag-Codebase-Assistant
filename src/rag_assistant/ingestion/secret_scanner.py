import json
import shutil
import subprocess
import tempfile

from dataclasses import dataclass
from pathlib import Path


@dataclass
class SecretFinding:
    file_path: str
    line_number: int
    rule_id: str


@dataclass
class SecretScanResult:
    scanned_repository: str
    findings: list[SecretFinding]
    excluded_files: list[str]

    @property
    def has_secrets(self) -> bool:
        return bool(self.findings)


def _normalize_file_path(file_path: str, root_path: Path) -> str:
    """
    Convert Gitleaks file paths into repository-relative paths.
    """
    path = Path(file_path)

    if path.is_absolute():
        try:
            path = path.resolve().relative_to(root_path)
        except ValueError:
            return ""

    return path.as_posix()


def scan_repository_for_secrets(repository_path: str,timeout_seconds: int = 600) -> SecretScanResult:
    """
    Scan a repository directory using Gitleaks.

    Only sanitized finding metadata is returned.
    Secret values are never printed or returned.
    """

    root_path = Path(repository_path).resolve()

    if not root_path.exists():
        raise FileNotFoundError(f"Repository does not exist: {root_path}")

    if not root_path.is_dir():
        raise NotADirectoryError(f"Expected a repository directory: {root_path}")

    gitleaks_path = shutil.which("gitleaks")

    if not gitleaks_path:
        raise RuntimeError("Gitleaks was not found. Install it and add it to PATH.")

    findings = []
    excluded_files = set()

    # Store the temporary report outside the repository.
    with tempfile.TemporaryDirectory(prefix="rag_secret_scan_") as temporary_directory:

        report_path = (Path(temporary_directory) / "gitleaks-report.json")

        command = [
            gitleaks_path,
            "dir",
            "--no-banner",
            "--redact=100",
            "--report-format",
            "json",
            "--report-path",
            str(report_path),
            "--exit-code",
            "2",
            str(root_path),
        ]

        try:
            result = subprocess.run(
                command,
                capture_output=True,
                text=True,
                timeout=timeout_seconds,
                check=False,
            )

        except subprocess.TimeoutExpired as error:
            raise RuntimeError("Gitleaks scan timed out.") from error

        if result.returncode not in (0, 2):
            # Do not include raw stdout/stderr in the exception.
            raise RuntimeError(
                "Gitleaks scan failed. "
                f"Exit code: {result.returncode}. "
                "Check the Gitleaks installation and scan configuration."
            )

        if not report_path.exists():
            raise RuntimeError("Gitleaks did not generate its report.")

        try:
            with report_path.open("r",encoding="utf-8") as report_file:
                report_data = json.load(report_file)

        except (json.JSONDecodeError, OSError) as error:
            raise RuntimeError("Unable to read the Gitleaks report.") from error

        if not isinstance(report_data, list):
            raise RuntimeError("Unexpected Gitleaks report format.")

        for item in report_data:
            if not isinstance(item, dict):
                continue

            raw_file_path = item.get("File", "")

            if not raw_file_path:
                continue

            relative_path = _normalize_file_path(
                raw_file_path,
                root_path
            )

            if not relative_path:
                continue

            try:
                line_number = int(item.get("StartLine", 0))
            except (TypeError, ValueError):
                line_number = 0

            rule_id = str(item.get("RuleID", "unknown"))

            findings.append(
                SecretFinding(
                    file_path=relative_path,
                    line_number=line_number,
                    rule_id=rule_id,
                )
            )

            # Exclude the entire file if any secret is detected.
            excluded_files.add(relative_path)

    return SecretScanResult(
        scanned_repository=str(root_path),
        findings=findings,
        excluded_files=sorted(excluded_files),
    )
