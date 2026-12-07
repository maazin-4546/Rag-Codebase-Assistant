from dataclasses import dataclass
from pathlib import Path
import re

from rag_assistant.ingestion.code_chunker import get_repository_commit
from rag_assistant.ingestion.file_scanner import FileRecord
from rag_assistant.ingestion.secret_scanner import contains_secret


_HEADING_PATTERN = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
_ADR_DIR_NAMES = {
    "adr",
    "adrs",
    "decisions",
    "architecture-decisions",
    "decision-records",
}
_ADR_FILENAME_PATTERN = re.compile(r"(?i)^(?:adr[-_ ]?\d+|adr[-_].+)$")
_DOC_EXTENSIONS = {".md", ".mdx", ".rst", ".txt"}


@dataclass
class DocChunk:
    external_id: str
    source_type: str
    file_path: str
    title: str
    body: str
    start_line: int
    end_line: int
    commit_sha: str


def classify_documentation_file(file_path: str) -> str | None:
    """
    Classify a repository-relative file path as README, ADR, DOCUMENT, or None.
    """
    normalized = file_path.replace("\\", "/")
    path_obj = Path(normalized)
    suffix = path_obj.suffix.lower()
    stem = path_obj.stem.lower()
    name_lower = path_obj.name.lower()

    if stem == "readme" or name_lower.startswith("readme."):
        if suffix in _DOC_EXTENSIONS or suffix == "":
            return "README"

    if suffix not in _DOC_EXTENSIONS:
        return None

    parent_parts = {part.lower() for part in path_obj.parent.parts}
    if parent_parts & _ADR_DIR_NAMES:
        return "ADR"

    if _ADR_FILENAME_PATTERN.match(stem):
        return "ADR"

    if suffix in {".md", ".mdx"}:
        return "DOCUMENT"

    return None


def _split_lines_into_chunks(
    lines: list[str],
    base_start_line: int,
    heading: str | None,
    file_path: str,
    source_type: str,
    commit_sha: str,
    max_chars: int,
) -> list[DocChunk]:
    chunks: list[DocChunk] = []
    if not lines:
        return chunks

    current_lines: list[str] = []
    current_start = base_start_line
    current_chars = 0

    for offset, line in enumerate(lines):
        line_no = base_start_line + offset
        line_len = len(line) + 1

        if current_lines and (current_chars + line_len > max_chars):
            body = "\n".join(current_lines).strip()
            if body:
                end_line = line_no - 1
                title = f"{file_path} - {heading}" if heading else file_path
                chunks.append(
                    DocChunk(
                        external_id=f"doc:{file_path}:L{current_start}-L{end_line}",
                        source_type=source_type,
                        file_path=file_path,
                        title=title,
                        body=body,
                        start_line=current_start,
                        end_line=end_line,
                        commit_sha=commit_sha,
                    )
                )
            current_lines = [line]
            current_start = line_no
            current_chars = line_len
        else:
            current_lines.append(line)
            current_chars += line_len

    if current_lines:
        body = "\n".join(current_lines).strip()
        if body:
            end_line = base_start_line + len(lines) - 1
            title = f"{file_path} - {heading}" if heading else file_path
            chunks.append(
                DocChunk(
                    external_id=f"doc:{file_path}:L{current_start}-L{end_line}",
                    source_type=source_type,
                    file_path=file_path,
                    title=title,
                    body=body,
                    start_line=current_start,
                    end_line=end_line,
                    commit_sha=commit_sha,
                )
            )

    return chunks


def chunk_documentation_file(
    repository_path: Path,
    file_record: FileRecord,
    commit_sha: str,
    max_chars: int = 1600,
) -> list[DocChunk]:
    """
    Split a safe documentation file into heading-aware chunks with line ranges.
    """
    normalized_path = file_record.file_path.replace("\\", "/")
    source_type = classify_documentation_file(normalized_path)
    if source_type is None:
        return []

    absolute_path = repository_path / normalized_path
    if not absolute_path.is_file():
        return []

    text = absolute_path.read_text(encoding="utf-8", errors="replace")
    if not text.strip():
        return []

    # Defense-in-depth: never index documentation content containing secrets.
    if contains_secret(text):
        return []

    lines = text.splitlines()
    sections: list[tuple[str | None, int, list[str]]] = []
    current_heading: str | None = None
    current_start = 1
    current_lines: list[str] = []

    for index, line in enumerate(lines, start=1):
        heading_match = _HEADING_PATTERN.match(line)
        if heading_match:
            if current_lines and "\n".join(current_lines).strip():
                sections.append((current_heading, current_start, current_lines))
            current_heading = heading_match.group(2).strip()
            current_start = index
            current_lines = [line]
        else:
            current_lines.append(line)

    if current_lines and "\n".join(current_lines).strip():
        sections.append((current_heading, current_start, current_lines))

    chunks: list[DocChunk] = []
    for heading, start_line, section_lines in sections:
        chunks.extend(
            _split_lines_into_chunks(
                lines=section_lines,
                base_start_line=start_line,
                heading=heading,
                file_path=normalized_path,
                source_type=source_type,
                commit_sha=commit_sha,
                max_chars=max_chars,
            )
        )

    return chunks


def chunk_documentation_files(
    repository_path: str,
    safe_files: list[FileRecord],
    commit_sha: str | None = None,
    max_chars: int = 1600,
) -> list[DocChunk]:
    """
    Chunk all safe documentation files (README, ADR, Markdown) in a repository.
    """
    root_path = Path(repository_path).resolve()
    resolved_commit = commit_sha or get_repository_commit(root_path)

    all_chunks: list[DocChunk] = []
    for file_record in safe_files:
        all_chunks.extend(
            chunk_documentation_file(
                repository_path=root_path,
                file_record=file_record,
                commit_sha=resolved_commit,
                max_chars=max_chars,
            )
        )

    return all_chunks
