from fastapi import (APIRouter, HTTPException, status)

from rag_assistant.api.schemas import (RepositoryCreateRequest, RepositoryResponse, RepositoryListResponse)
from rag_assistant.api.services.repository_service import (
    register_repository,
    list_repositories,
    clone_repository,
)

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