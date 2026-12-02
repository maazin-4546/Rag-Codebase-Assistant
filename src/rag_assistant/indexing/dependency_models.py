from dataclasses import dataclass


@dataclass
class DependencyEdge:
    source_file: str
    target: str
    relation_type: str
    line_number: int
    commit_sha: str
    target_file: str | None = None
    resolved: bool = False


@dataclass
class DependencyMapResult:
    repository_path: str
    commit_sha: str
    total_files_analyzed: int
    total_dependencies: int
    resolved_dependencies: int
    unresolved_dependencies: int
    edges: list[DependencyEdge]