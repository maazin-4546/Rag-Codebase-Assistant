from fastapi import FastAPI

from rag_assistant.api.routers import repositories
from rag_assistant.api.routers import (health, indexing, search, ask)
from rag_assistant.api.routers.github import (router as github_router)

app = FastAPI(
    title="Codebase Onboarding Assistant",
    description=(
        "RAG-powered API for repository indexing, "
        "code search and developer questions."
    ),
    version="1.0.0",
)

API_PREFIX = "/api/v1"

app.include_router(
    health.router,
    prefix=API_PREFIX,
    tags=["Health"],
)

app.include_router(
    indexing.router,
    prefix=API_PREFIX,
    tags=["Indexing"],
)

app.include_router(
    search.router,
    prefix=API_PREFIX,
    tags=["Search"],
)

app.include_router(
    ask.router,
    prefix=API_PREFIX,
    tags=["Ask Codebase"],
)

app.include_router(
    repositories.router,
    prefix=API_PREFIX,
    tags=["Repositories"],
)

app.include_router(
    github_router,
    prefix=API_PREFIX,
)

@app.get("/")
def root():

    return {
        "message": "Codebase Onboarding Assistant API",
        "docs": "/docs",
        "version": "1.0.0",
    }