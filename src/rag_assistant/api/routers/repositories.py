from fastapi import (APIRouter, HTTPException, status)

from rag_assistant.api.schemas import (RepositoryCreateRequest, RepositoryResponse, RepositoryListResponse)
from rag_assistant.api.services.repository_service import (register_repository, list_repositories)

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