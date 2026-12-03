import logging
import os

from datetime import datetime, timezone
from pathlib import Path
from threading import Lock

from dotenv import load_dotenv

from rag_assistant.ingestion.repository_scanner import (scan_repository_safely)
from rag_assistant.ingestion.code_chunker import (chunk_repository_files, get_repository_commit)
from rag_assistant.indexing.symbol_extractor import (extract_symbols)
from rag_assistant.search.hybrid_search import (HybridSearchEngine)
from rag_assistant.database.connection import (get_connection)


load_dotenv()

logger = logging.getLogger(__name__)

_status_lock = Lock()

_index_status = {
    "status": "not_started",
    "started_at": None,
    "completed_at": None,
    "total_discovered_files": 0,
    "total_safe_files": 0,
    "total_excluded_files": 0,
    "total_chunks": 0,
    "total_symbols": 0,
    "error": None,
}


def _update_status(**kwargs):

    with _status_lock:
        _index_status.update(kwargs)


def get_index_status():

    with _status_lock:
        return _index_status.copy()


def request_indexing():

    with _status_lock:

        if _index_status["status"] in {
            "queued",
            "running",
        }:
            return False

        _index_status.update({
            "status": "queued",
            "started_at": None,
            "completed_at": None,
            "total_discovered_files": 0,
            "total_safe_files": 0,
            "total_excluded_files": 0,
            "total_chunks": 0,
            "total_symbols": 0,
            "error": None,
        })

    return True


def run_repository_indexing():

    started_at = datetime.now(timezone.utc).isoformat()
    _update_status(status="running", started_at=started_at)

    try:

        repository_path = os.getenv("REPOSITORY_PATH")        

        if not repository_path:
            raise ValueError("REPOSITORY_PATH is not configured.")

        repository_path = Path(repository_path).resolve()

        if not repository_path.exists():
            raise FileNotFoundError("Configured repository does not exist.")

        if not repository_path.is_dir():
            raise NotADirectoryError("Configured repository path is not a directory.")

        # 1. Run security scan before reading source files.
        scan_result = scan_repository_safely(str(repository_path))

        # 2. Get the current repository commit.
        commit_sha = get_repository_commit(repository_path)
                
        # 3. Generate code-aware chunks.
        chunks = chunk_repository_files(
            repository_path=repository_path,
            safe_files=scan_result.safe_files,
        )
        
        # 4. Extract symbols from approved files.
        all_symbols = []

        for file_record in scan_result.safe_files:

            source_path = Path(file_record.file_path)

            if not source_path.is_absolute():
                source_path = (repository_path / source_path)

            source = source_path.read_bytes()

            symbols, references = extract_symbols(
                source=source,
                file_path=file_record.file_path,
                language=file_record.language,
                commit_sha=commit_sha,
            )

            all_symbols.extend(symbols)

        # 5. Store chunks, embeddings and symbols.        
        engine = HybridSearchEngine(database_url=os.getenv("DATABASE_URL"))

        engine.index_repository(
            chunks=chunks,
            symbols=all_symbols,
            replace_existing=True,
        )
        
        with get_connection() as connection:

            with connection.cursor() as cursor:

                cursor.execute(
                    """
                    UPDATE repositories

                    SET
                        local_path = %s,
                        indexed_commit_sha = %s,
                        last_indexed_at = CURRENT_TIMESTAMP

                    WHERE repository_id = 'default'
                    """,
                    (
                        str(repository_path),
                        commit_sha,
                    ),
                )

            connection.commit()

        # 6. Update indexing status.
        _update_status(
            status="completed",
            completed_at=datetime.now(timezone.utc).isoformat(),
            total_discovered_files=(scan_result.total_discovered_files),
            total_safe_files=len(scan_result.safe_files),
            total_excluded_files=(scan_result.total_excluded_files),
            total_chunks=len(chunks),
            total_symbols=len(all_symbols),
            error=None,
        )

    except Exception:

        logger.exception("Repository indexing failed.")

        _update_status(
            status="failed",
            completed_at=datetime.now(timezone.utc).isoformat(),
            error=(
                "Repository indexing failed. "
                "Check the backend logs for details."
            ),
        )