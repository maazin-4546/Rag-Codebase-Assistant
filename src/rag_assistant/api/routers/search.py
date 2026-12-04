import logging

from fastapi import (APIRouter, HTTPException, status)

from rag_assistant.api.schemas import (SearchRequest, SearchResponse, SearchResultItem)
from rag_assistant.api.services.search_service import (search_code)

logger = logging.getLogger(__name__)

router = APIRouter()

@router.post("/search", response_model=SearchResponse)
def search_repository(
    request: SearchRequest,
):

    try:        
        results = search_code(
            repository_id=request.repository_id,
            query=request.query,
            top_k=request.top_k,
        )

        formatted_results = [
            SearchResultItem(
                chunk_id=result.chunk_id,
                file_path=result.file_path,
                language=result.language,
                chunk_type=result.chunk_type,
                symbol_name=result.symbol_name,
                start_line=result.start_line,
                end_line=result.end_line,
                commit_sha=result.commit_sha,
                content=result.content,
                score=result.score,
                matched_by=result.matched_by,
                repository_id=result.repository_id,
            )
            for result in results
        ]

        return SearchResponse(
            query=request.query,
            total_results=len(formatted_results),
            results=formatted_results,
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

    except Exception as error:

        logger.exception("Code search failed.")

        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Code search failed. Check backend logs.",
        ) from error