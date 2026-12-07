import logging

from fastapi import (APIRouter, BackgroundTasks, HTTPException, Query, status)

from rag_assistant.api.schemas import (
    HistorySyncResponse,
    RepositoryCreateRequest,
    RepositoryListResponse,
    RepositoryResponse,
    RepositoryStatusResponse,
)
from rag_assistant.api.services.freshness_service import (get_repository_freshness)
from rag_assistant.api.services.history_service import (sync_repository_history)
from rag_assistant.api.services.indexing_service import (get_index_status)
from rag_assistant.api.services.repository_service import (
    clone_repository,
    list_repositories,
    register_repository,
)
from rag_assistant.github.github_client import (GitHubAPIError)

logger = logging.getLogger(__name__)

router = APIRouter()


@router.post(
    "/repositories",
    response_model=RepositoryResponse,
    status_code=status.HTTP_201_CREATED,
)
def create_repository(request: RepositoryCreateRequest):

    try:
        repository = register_repository(
            repository_url=request.repository_url,
            default_branch=request.default_branch,
        )

        return repository

    except ValueError as error:

        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(error),
        ) from error

    except Exception as error:

        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Unable to register repository.",
        ) from error


@router.get(
    "/repositories",
    response_model=RepositoryListResponse,
)
def get_repositories():

    repositories = list_repositories()

    return {
        "total_repositories": len(repositories),
        "repositories": repositories,
    }


@router.post(
    "/repositories/{repository_id}/clone",
    response_model=RepositoryResponse,
)
def clone_registered_repository(repository_id: str):

    try:
        return clone_repository(repository_id=repository_id)

    except ValueError as error:
        error_status = (
            status.HTTP_404_NOT_FOUND
            if "not registered" in str(error).lower()
            else status.HTTP_400_BAD_REQUEST
        )

        raise HTTPException(
            status_code=error_status,
            detail=str(error),
        ) from error

    except RuntimeError as error:

        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=str(error),
        ) from error

    except Exception as error:

        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Unable to clone repository.",
        ) from error


@router.get(
    "/repositories/{repository_id}/status",
    response_model=RepositoryStatusResponse,
)
def get_repository_status(
    repository_id: str,
    refresh: bool = Query(
        False,
        description="Refresh latest default branch commit SHA from GitHub",
    ),
):
    try:
        index_status = get_index_status(repository_id)
        freshness = get_repository_freshness(
            repository_id=repository_id,
            refresh_from_github=refresh,
            in_memory_index_status=index_status,
        )
        return RepositoryStatusResponse(
            **freshness,
            index_run_status=index_status.get("status"),
        )
    except ValueError as error:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(error),
        ) from error
    except Exception as error:
        logger.exception("Unable to retrieve repository status.")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Unable to retrieve repository status.",
        ) from error


@router.post(
    "/repositories/{repository_id}/sync-history",
    response_model=HistorySyncResponse,
)
def trigger_history_sync(
    repository_id: str,
    background_tasks: BackgroundTasks,
    full_sync: bool = Query(False, description="Force full resync instead of incremental"),
    background: bool = Query(False, description="Run synchronization in the background"),
):
    try:
        # Validate repository exists and is GitHub-linked before returning or queuing.
        get_repository_freshness(repository_id=repository_id)

        if background:
            background_tasks.add_task(
                sync_repository_history,
                repository_id,
                full_sync,
            )
            return HistorySyncResponse(
                repository_id=repository_id,
                sync_status="SYNCING",
                message="GitHub history synchronization has been scheduled.",
            )

        result = sync_repository_history(
            repository_id=repository_id,
            full_sync=full_sync,
        )
        return HistorySyncResponse(
            **result,
            message="GitHub history synchronized successfully.",
        )

    except ValueError as error:
        error_status = (
            status.HTTP_404_NOT_FOUND
            if "not registered" in str(error).lower()
            else status.HTTP_400_BAD_REQUEST
        )
        raise HTTPException(
            status_code=error_status,
            detail=str(error),
        ) from error

    except GitHubAPIError as error:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=str(error),
        ) from error

    except Exception as error:
        logger.exception("GitHub history synchronization failed.")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="GitHub history synchronization failed. Check server logs.",
        ) from error
