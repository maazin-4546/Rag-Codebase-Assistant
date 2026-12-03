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

    error: str | None = None


class SearchRequest(BaseModel):
    query: str = Field(
        min_length=1,
        max_length=2000,
    )

    top_k: int = Field(
        default=5,
        ge=1,
        le=20,
    )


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


class SearchResponse(BaseModel):
    query: str
    total_results: int
    results: list[SearchResultItem]


class AskRequest(BaseModel):
    question: str = Field(
        min_length=1,
        max_length=2000,
    )

    top_k: int = Field(
        default=5,
        ge=1,
        le=20,
    )


class AnswerSource(BaseModel):
    source_id: str
    file_path: str
    start_line: int
    end_line: int
    commit_sha: str
    symbol_name: str | None = None


class AskResponse(BaseModel):
    question: str
    answer: str
    sources: list[AnswerSource]
    citation_validation: str