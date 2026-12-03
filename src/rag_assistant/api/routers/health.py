from fastapi import APIRouter
from rag_assistant.api.schemas import (HealthResponse)

router = APIRouter()

@router.get("/health", response_model=HealthResponse)

def health_check():

    return HealthResponse(
        status="healthy",
        message="Codebase Onboarding Assistant API is running.",
    )