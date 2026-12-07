from fastapi import (APIRouter, BackgroundTasks, HTTPException, Query, status)

from rag_assistant.api.schemas import (IndexAcceptedResponse, IndexStatusResponse)
from rag_assistant.api.services.freshness_service import (get_repository_freshness)
from rag_assistant.api.services.indexing_service import (
    request_indexing,
    run_repository_indexing,
    get_index_status,
)

router = APIRouter()


@router.post(
    "/index",
    response_model=IndexAcceptedResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
def start_indexing(
    background_tasks: BackgroundTasks,
    repository_id: str = Query(..., description="Repository ID"),
):
    accepted = request_indexing(repository_id=repository_id)

    if not accepted:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Repository indexing is already queued or running.",
        )

    background_tasks.add_task(
        run_repository_indexing,
        repository_id,
    )

    return IndexAcceptedResponse(
        status="queued",
        message="Repository indexing has been scheduled.",
    )


@router.get(
    "/index/status",
    response_model=IndexStatusResponse,
)
def indexing_status(
    repository_id: str = Query(..., description="Repository ID"),
    refresh: bool = Query(
        False,
        description="Refresh latest default branch commit SHA from GitHub",
    ),
):
    in_memory = get_index_status(repository_id=repository_id)

    try:
        freshness = get_repository_freshness(
            repository_id=repository_id,
            refresh_from_github=refresh,
            in_memory_index_status=in_memory,
        )
        in_memory.update(
            {
                "indexed_commit_sha": freshness["indexed_commit_sha"],
                "latest_default_branch_commit_sha": freshness["latest_default_branch_commit_sha"],
                "last_indexed_at": freshness["last_indexed_at"],
                "last_history_synced_at": freshness["last_history_synced_at"],
                "sync_status": freshness["sync_status"],
                "last_sync_error": freshness["last_sync_error"],
                "freshness_status": freshness["freshness_status"],
                "is_stale": freshness["is_stale"],
                "stale_reason": freshness["stale_reason"],
            }
        )
    except ValueError:
        pass

    return in_memory
