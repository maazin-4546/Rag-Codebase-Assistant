from typing import Any

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str
    message: str


class IndexAcceptedResponse(BaseModel):
    status: str
    message: str


class IndexStatusResponse(BaseModel):
    status: str
    started_at: str | None = None
    completed_at: str | None = None

    total_discovered_files: int = 0
    total_safe_files: int = 0
    total_excluded_files: int = 0
    total_chunks: int = 0
    total_symbols: int = 0
    total_doc_chunks: int = 0

    error: str | None = None

    indexed_commit_sha: str | None = None
    latest_default_branch_commit_sha: str | None = None
    last_indexed_at: str | None = None
    last_history_synced_at: str | None = None
    sync_status: str = "IDLE"
    last_sync_error: str | None = None
    freshness_status: str = "NOT_INDEXED"
    is_stale: bool = False
    stale_reason: str | None = None


class SearchRequest(BaseModel):

    repository_id: str = Field(min_length=1)

    query: str = Field(
        min_length=1,
        max_length=2000,
    )

    top_k: int = Field(
        default=5,
        ge=1,
        le=20,
    )

    include_history: bool = True

    source_types: list[str] | None = None


class SearchResultItem(BaseModel):
    chunk_id: str
    file_path: str
    language: str
    chunk_type: str
    symbol_name: str | None = None

    start_line: int
    end_line: int

    commit_sha: str
    content: str

    score: float
    matched_by: str | list[str] | None = None

    repository_id: str
    source_type: str = "CODE"
    source_url: str | None = None
    title: str | None = None
    author: str | None = None
    metadata: dict[str, Any] | None = None


class SearchResponse(BaseModel):
    repository_id: str | None = None
    query: str
    total_results: int
    results: list[SearchResultItem]
    freshness_status: str | None = None
    is_stale: bool = False
    stale_warning: str | None = None
    indexed_commit_sha: str | None = None
    latest_default_branch_commit_sha: str | None = None


class AskRequest(BaseModel):

    repository_id: str = Field(min_length=1)

    question: str = Field(
        min_length=1,
        max_length=2000,
    )

    top_k: int = Field(
        default=5,
        ge=1,
        le=20,
    )

    include_history: bool = True

    source_types: list[str] | None = None


class AnswerSource(BaseModel):
    source_id: str
    file_path: str
    start_line: int
    end_line: int
    commit_sha: str
    symbol_name: str | None = None
    source_type: str = "CODE"
    source_url: str | None = None
    title: str | None = None
    author: str | None = None


class AskResponse(BaseModel):
    repository_id: str
    question: str
    answer: str
    sources: list[AnswerSource]
    citation_validation: str
    freshness_status: str | None = None
    is_stale: bool = False
    stale_warning: str | None = None
    indexed_commit_sha: str | None = None
    latest_default_branch_commit_sha: str | None = None


class RepositoryCreateRequest(BaseModel):

    repository_url: str = Field(
        min_length=1,
        max_length=500,
    )

    default_branch: str = Field(
        default="main",
        min_length=1,
        max_length=100,
    )


class RepositoryResponse(BaseModel):

    repository_id: str
    repository_url: str | None = None
    default_branch: str
    status: str
    indexed_commit_sha: str | None = None
    last_indexed_at: str | None = None
    latest_default_branch_commit_sha: str | None = None
    last_history_synced_at: str | None = None
    sync_status: str = "IDLE"
    last_sync_error: str | None = None
    freshness_status: str = "NOT_INDEXED"
    is_stale: bool = False
    stale_reason: str | None = None


class RepositoryListResponse(BaseModel):

    total_repositories: int
    repositories: list[RepositoryResponse]


class RepositoryStatusResponse(BaseModel):
    repository_id: str
    default_branch: str
    status: str
    indexed_commit_sha: str | None = None
    latest_default_branch_commit_sha: str | None = None
    last_indexed_at: str | None = None
    last_history_synced_at: str | None = None
    sync_status: str = "IDLE"
    last_sync_error: str | None = None
    freshness_status: str = "NOT_INDEXED"
    is_stale: bool = False
    stale_reason: str | None = None
    index_run_status: str | None = None


class HistorySyncResponse(BaseModel):
    repository_id: str
    sync_status: str
    latest_default_branch_commit_sha: str | None = None
    total_upserted: int = 0
    counts: dict[str, int] = Field(default_factory=dict)
    incremental: bool = False
    message: str | None = None
