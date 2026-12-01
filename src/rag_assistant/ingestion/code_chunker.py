import hashlib
import subprocess

from dataclasses import dataclass
from pathlib import Path

import tree_sitter_python as ts_python
import tree_sitter_javascript as ts_javascript
import tree_sitter_typescript as ts_typescript

from tree_sitter import Language, Parser
from rag_assistant.ingestion.file_scanner import FileRecord


@dataclass
class CodeChunk:
    chunk_id: str
    file_path: str
    language: str
    chunk_type: str
    symbol_name: str
    start_line: int
    end_line: int
    commit_sha: str
    content: str


PARSERS = {
    "Python": lambda: Parser(
        Language(ts_python.language())
    ),
    "JavaScript": lambda: Parser(
        Language(ts_javascript.language())
    ),
    "React": lambda: Parser(
        Language(ts_javascript.language())
    ),
    "TypeScript": lambda: Parser(
        Language(ts_typescript.language_typescript())
    ),
    "React TypeScript": lambda: Parser(
        Language(ts_typescript.language_tsx())
    ),
}


DECLARATION_TYPES = {
    "Python": {
        "function_definition": "function",
        "class_definition": "class",
    },
    "JavaScript": {
        "function_declaration": "function",
        "generator_function_declaration": "function",
        "class_declaration": "class",
        "class": "class",
        "arrow_function": "function",
        "function_expression": "function",
    },
    "React": {
        "function_declaration": "function",
        "generator_function_declaration": "function",
        "class_declaration": "class",
        "class": "class",
        "arrow_function": "function",
        "function_expression": "function",
    },
    "TypeScript": {
        "function_declaration": "function",
        "generator_function_declaration": "function",
        "class_declaration": "class",
        "abstract_class_declaration": "class",
        "arrow_function": "function",
        "function_expression": "function",
    },
    "React TypeScript": {
        "function_declaration": "function",
        "generator_function_declaration": "function",
        "class_declaration": "class",
        "abstract_class_declaration": "class",
    },
}


def get_repository_commit(repository_path: Path) -> str:
    """
    Return the current Git commit SHA.
    """

    result = subprocess.run(
        [
            "git",
            "-C",
            str(repository_path),
            "rev-parse",
            "HEAD",
        ],
        capture_output=True,
        text=True,
        check=False,
    )

    if result.returncode != 0:
        raise RuntimeError("Unable to identify the repository Git commit.")

    return result.stdout.strip()


def get_node_name(node, source_bytes: bytes) -> str:
    """
    Extract a function or class name from a syntax node.
    """

    name_node = node.child_by_field_name("name")

    # Handle JavaScript/TypeScript arrow functions assigned
    # to variables, e.g. const calculateTotal = () => {}.
    if name_node is None and node.parent is not None:
        if node.parent.type == "variable_declarator":
            name_node = node.parent.child_by_field_name("name")

    if name_node is None:
        return "anonymous"

    return source_bytes[
        name_node.start_byte:name_node.end_byte
    ].decode("utf-8", errors="replace")


def collect_declarations(node,language: str,declarations: list,inside_declaration: bool = False,):
    """
    Collect top-level function and class declarations.

    Nested declarations are not separately emitted in this version.
    """

    declaration_types = DECLARATION_TYPES.get(language, {})

    if not inside_declaration and node.type in declaration_types:

        chunk_node = node
        
        # Include the variable declaration for arrow functions,        
        if (
            node.type in {"arrow_function", "function_expression"}
            and node.parent is not None
            and node.parent.type == "variable_declarator"
        ):
            chunk_node = node.parent

            if (
                chunk_node.parent is not None
                and chunk_node.parent.type in {
                    "lexical_declaration",
                    "variable_declaration",
                }
            ):
                chunk_node = chunk_node.parent

        # Preserve export syntax around exported declarations.
        parent = chunk_node.parent

        if parent is not None and parent.type == "export_statement":
            chunk_node = parent

        declarations.append(
            (
                chunk_node,
                declaration_types[node.type],
                node,
            )
        )

        return

    for child in node.named_children:
        collect_declarations(
            child,
            language,
            declarations,
            inside_declaration or node.type in declaration_types,
        )


def create_chunk(
    file_path: str,
    language: str,
    chunk_type: str,
    symbol_name: str,
    start_byte: int,
    end_byte: int,
    source_bytes: bytes,
    start_row: int,
    end_row: int,
    commit_sha: str,
) -> CodeChunk:

    content = source_bytes[
        start_byte:end_byte
    ].decode("utf-8", errors="replace")

    identity = (
        f"{commit_sha}:"
        f"{file_path}:"
        f"{chunk_type}:"
        f"{symbol_name}:"
        f"{start_row}:"
        f"{end_row}"
    )

    chunk_id = hashlib.sha256(
        identity.encode("utf-8")
    ).hexdigest()

    return CodeChunk(
        chunk_id=chunk_id,
        file_path=file_path,
        language=language,
        chunk_type=chunk_type,
        symbol_name=symbol_name,
        start_line=start_row + 1,
        end_line=max(start_row + 1, end_row),
        commit_sha=commit_sha,
        content=content,
    )


def chunk_file(repository_path: Path, file_record: FileRecord, commit_sha: str,) -> list[CodeChunk]:

    parser_factory = PARSERS.get(file_record.language)

    # Unsupported parser languages are skipped for now.
    if parser_factory is None:
        return []

    absolute_path = (repository_path / file_record.file_path)

    # This function receives only files approved by the
    # integrated security scanner.
    source_bytes = absolute_path.read_bytes()

    parser = parser_factory()
    tree = parser.parse(source_bytes)

    if tree is None:
        return []

    root_node = tree.root_node

    declarations = []

    collect_declarations(
        root_node,
        file_record.language,
        declarations,
    )

    chunks = []

    # Create function/class chunks.
    for chunk_node, chunk_type, declaration_node in declarations:

        symbol_name = get_node_name(
            declaration_node,
            source_bytes,
        )

        chunks.append(
            create_chunk(
                file_path=file_record.file_path,
                language=file_record.language,
                chunk_type=chunk_type,
                symbol_name=symbol_name,
                start_byte=chunk_node.start_byte,
                end_byte=chunk_node.end_byte,
                source_bytes=source_bytes,
                start_row=chunk_node.start_point.row,
                end_row=chunk_node.end_point.row + 1,
                commit_sha=commit_sha,
            )
        )


    # Create module chunks from top-level code that is not
    # already included in a function or class chunk.
    if declarations:

        declaration_ranges = [
            (item[0].start_byte, item[0].end_byte)
            for item in declarations
        ]

        module_segments = []
        current_segment = []

        for child in root_node.named_children:

            contains_declaration = any(
                child.start_byte <= start_byte
                and child.end_byte >= end_byte
                for start_byte, end_byte in declaration_ranges
            )

            if contains_declaration:
                if current_segment:
                    module_segments.append(current_segment)
                    current_segment = []
            else:
                current_segment.append(child)

        if current_segment:
            module_segments.append(current_segment)

        for index, segment in enumerate(module_segments, start=1):

            first_node = segment[0]
            last_node = segment[-1]

            if not source_bytes[
                first_node.start_byte:last_node.end_byte
            ].strip():
                continue

            chunks.append(
                create_chunk(
                    file_path=file_record.file_path,
                    language=file_record.language,
                    chunk_type="module",
                    symbol_name=(
                        f"{Path(file_record.file_path).stem}"
                        f":module:{index}"
                    ),
                    start_byte=first_node.start_byte,
                    end_byte=last_node.end_byte,
                    source_bytes=source_bytes,
                    start_row=first_node.start_point.row,
                    end_row=last_node.end_point.row + 1,
                    commit_sha=commit_sha,
                )
            )

    else:
        # Files without functions/classes become one module chunk.
        if source_bytes.strip():
            chunks.append(
                create_chunk(
                    file_path=file_record.file_path,
                    language=file_record.language,
                    chunk_type="module",
                    symbol_name=Path(
                        file_record.file_path
                    ).stem,
                    start_byte=0,
                    end_byte=len(source_bytes),
                    source_bytes=source_bytes,
                    start_row=0,
                    end_row=source_bytes.count(b"\n") + 1,
                    commit_sha=commit_sha,
                )
            )
            
    return chunks


def chunk_repository_files(repository_path: str, safe_files: list[FileRecord]) -> list[CodeChunk]:

    root_path = Path(repository_path).resolve()

    if not root_path.exists() or not root_path.is_dir():
        raise NotADirectoryError(f"Invalid repository directory: {root_path}")

    commit_sha = get_repository_commit(root_path)

    all_chunks = []

    for file_record in safe_files:
        file_chunks = chunk_file(
            repository_path=root_path,
            file_record=file_record,
            commit_sha=commit_sha,
        )

        all_chunks.extend(file_chunks)

    return all_chunks
