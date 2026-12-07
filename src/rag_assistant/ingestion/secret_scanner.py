import json
import re
import shutil
import subprocess
import tempfile

from dataclasses import dataclass
from pathlib import Path


_SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "private_key_block",
        re.compile(
            r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?(?:-----END [A-Z0-9 ]*PRIVATE KEY-----|$)",
            re.IGNORECASE,
        ),
    ),
    (
        "github_token",
        re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9_]{20,}|github_pat_[A-Za-z0-9_]{20,})\b"),
    ),
    (
        "aws_access_key",
        re.compile(r"\b(?:A3T[A-Z0-9]|AKIA|AGPA|AIDA|AROA|AIPA|ANPA|ANVA|ASIA)[A-Z0-9]{16}\b"),
    ),
    (
        "google_api_key",
        re.compile(r"\bAIza[0-9A-Za-z\-_]{35}\b"),
    ),
    (
        "slack_token",
        re.compile(r"\bxox[baprs]-[0-9A-Za-z-]{10,}\b"),
    ),
    (
        "sk_api_key",
        re.compile(r"\bsk-[A-Za-z0-9_-]{20,}\b"),
    ),
    (
        "bearer_token",
        re.compile(r"(?i)\b(?:Bearer|Basic)\s+[A-Za-z0-9._\-+/=]{16,}"),
    ),
    (
        "url_credentials",
        re.compile(r"https?://[^/\s:@]+:[^/\s@]+@"),
    ),
    (
        "credential_assignment",
        re.compile(
            r"(?i)\b(?:api[_-]?key|secret[_-]?key|access[_-]?token|refresh[_-]?token|"
            r"client[_-]?secret|webhook[_-]?secret|password|passwd|private[_-]?key)\b"
            r"\s*[:=]\s*[\"']?[A-Za-z0-9/+=._-]{12,}[\"']?"
        ),
    ),
)


def contains_secret(text: str | None) -> bool:
    """Return True if text matches any high-confidence secret pattern."""
    if not text:
        return False
    return any(pattern.search(text) for _, pattern in _SECRET_PATTERNS)


def redact_secrets(text: str | None) -> str:
    """Replace any detected secret patterns in text with a safe placeholder."""
    if not text:
        return ""
    sanitized = text
    for name, pattern in _SECRET_PATTERNS:
        if name == "url_credentials":
            sanitized = pattern.sub("https://[REDACTED_SECRET]@", sanitized)
        else:
            sanitized = pattern.sub("[REDACTED_SECRET]", sanitized)
    return sanitized


def sanitize_error_message(error: Exception | str, max_length: int = 500) -> str:
    """Sanitize an exception or error string so secrets are never persisted or exposed."""
    raw = str(error) if error is not None else ""
    cleaned = redact_secrets(raw).strip()
    if len(cleaned) > max_length:
        return cleaned[: max_length - 3] + "..."
    return cleaned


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
