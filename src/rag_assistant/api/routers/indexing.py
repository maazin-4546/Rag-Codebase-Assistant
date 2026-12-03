from fastapi import (APIRouter, BackgroundTasks, HTTPException, status)
from rag_assistant.api.schemas import (IndexAcceptedResponse, IndexStatusResponse)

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
):

    accepted = request_indexing()

    if not accepted:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Repository indexing is already queued or running.",
        )

    background_tasks.add_task(run_repository_indexing)

    return IndexAcceptedResponse(
        status="queued",
        message="Repository indexing has been scheduled.",
    )


@router.get(
    "/index/status",
    response_model=IndexStatusResponse,
)
def indexing_status():

    return get_index_status()