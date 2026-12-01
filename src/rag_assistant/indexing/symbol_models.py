from dataclasses import dataclass


@dataclass
class SymbolRecord:
    symbol_id: str
    name: str
    qualified_name: str
    symbol_type: str
    file_path: str
    language: str
    start_line: int
    end_line: int
    commit_sha: str


@dataclass
class SymbolReference:
    reference_id: str
    symbol_name: str
    reference_type: str
    file_path: str
    language: str
    line_number: int
    commit_sha: str
    resolved_symbol_id: str | None = None
