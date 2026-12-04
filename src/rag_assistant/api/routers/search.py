from fastapi import (APIRouter, HTTPException)

from rag_assistant.api.schemas import (SearchRequest, SearchResponse, SearchResultItem)
from rag_assistant.api.services.search_service import (search_code)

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
            )
            for result in results
        ]

        return SearchResponse(
            query=request.query,
            total_results=len(formatted_results),
            results=formatted_results,
        )

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail="Code search failed. Check backend logs.",
        ) from error