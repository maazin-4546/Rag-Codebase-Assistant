import os

# Limit native thread pools for Render free-tier CPU/RAM.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from rag_assistant.api.routers import repositories
from rag_assistant.api.routers import (health, indexing, search, ask)

app = FastAPI(
    title="Codebase Onboarding Assistant",
    description=(
        "RAG-powered API for repository indexing, "
        "code search and developer questions."
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "https://rag-codebase-assistant-ui.vercel.app"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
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

@app.get("/")
def root():

    return {
        "message": "Codebase Onboarding Assistant API",
        "docs": "/docs",
        "version": "1.0.0",
    }