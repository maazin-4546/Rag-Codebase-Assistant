import logging

from fastapi import (APIRouter, HTTPException, status)

from rag_assistant.api.schemas import (AskRequest, AskResponse, AnswerSource)
from rag_assistant.api.services.search_service import (ask_codebase)

logger = logging.getLogger(__name__)

router = APIRouter()

@router.post("/ask", response_model=AskResponse)
def ask_repository(
    request: AskRequest,
):

    try:
        result = ask_codebase(
            repository_id=request.repository_id,
            question=request.question,
            top_k=request.top_k,
        )

        sources = [
            AnswerSource(
                source_id=source["source_id"],
                file_path=source["file_path"],
                start_line=source["start_line"],
                end_line=source["end_line"],
                commit_sha=source["commit_sha"],
                symbol_name=source["symbol_name"],
            )
            for source in result.sources
        ]

        if result.validation is None:
            validation_status = "not_performed"

        elif result.validation.is_valid:
            validation_status = "passed"

        else:
            validation_status = "failed"

        return AskResponse(
            repository_id=request.repository_id,
            question=result.question,
            answer=result.answer,
            sources=sources,
            citation_validation=validation_status,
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

        logger.exception("Ask codebase failed.")

        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Unable to generate an answer. Check backend logs.",
        ) from error