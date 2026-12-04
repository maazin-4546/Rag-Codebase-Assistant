import logging

from datetime import datetime, timezone
from pathlib import Path
from threading import Lock

from rag_assistant.database.connection import (get_connection)
from rag_assistant.api.services.repository_service import (
    clone_repository,
    get_repository,
)
from rag_assistant.ingestion.repository_scanner import (scan_repository_safely)
from rag_assistant.ingestion.code_chunker import (chunk_repository_files, get_repository_commit)
from rag_assistant.indexing.symbol_extractor import (extract_symbols)
from rag_assistant.search.hybrid_search import (HybridSearchEngine)


logger = logging.getLogger(__name__)

_status_lock = Lock()

_index_status = {}


def _update_status(
    repository_id: str,
    **kwargs,
):

    with _status_lock:

        if repository_id not in _index_status:
            _index_status[repository_id] = {}

        _index_status[repository_id].update(kwargs)


def get_index_status(repository_id: str):

    with _status_lock:

        return _index_status.get(
            repository_id,
            {
                "status": "not_started",
                "started_at": None,
                "completed_at": None,
                "total_discovered_files": 0,
                "total_safe_files": 0,
                "total_excluded_files": 0,
                "total_chunks": 0,
                "total_symbols": 0,
                "error": None,
            },
        ).copy()


def request_indexing(repository_id: str):

    with _status_lock:

        current_status = _index_status.get(
            repository_id,
            {},
        )

        if current_status.get("status") in {
            "queued",
            "running",
        }:
            return False

        _index_status[repository_id] = {
            "status": "queued",
            "started_at": None,
            "completed_at": None,
            "total_discovered_files": 0,
            "total_safe_files": 0,
            "total_excluded_files": 0,
            "total_chunks": 0,
            "total_symbols": 0,
            "error": None,
        }

    return True


def run_repository_indexing(repository_id: str):

    started_at = datetime.now(timezone.utc).isoformat()

    _update_status(
        repository_id,
        status="running",
        started_at=started_at,
    )

    try:
        repository = get_repository(repository_id)

        if not repository:
            raise ValueError("Repository is not registered.")

        repository_path_value = repository.get("local_path")

        if (
            not repository_path_value
            or not Path(repository_path_value).resolve().is_dir()
        ):
            if repository.get("repository_url"):
                repository = clone_repository(repository_id)
                repository_path_value = repository.get("local_path")

        if not repository_path_value:
            raise ValueError(
                "Repository has not been cloned yet. "
                "Complete GitHub onboarding before indexing."
            )

        repository_path = Path(repository_path_value).resolve()

        if not repository_path.is_dir():
            raise FileNotFoundError("Repository directory does not exist.")

        with get_connection() as connection:

            with connection.cursor() as cursor:

                cursor.execute(
                    """
                    UPDATE repositories
                    SET status = 'INDEXING'
                    WHERE repository_id = %s
                    """,
                    (repository_id,),
                )

            connection.commit()

        # 1. Security scan before reading source files.
        scan_result = scan_repository_safely(str(repository_path))

        if not scan_result.safe_files:
            raise ValueError(
                "No safe supported source files were found. "
                "Existing index was not modified."
            )

        # 2. Get repository commit.
        commit_sha = get_repository_commit(repository_path)

        # 3. Generate code chunks.
        chunks = chunk_repository_files(
            repository_path=str(repository_path),
            safe_files=scan_result.safe_files,
        )

        # 4. Extract symbols.
        all_symbols = []

        for file_record in scan_result.safe_files:

            source_path = Path(file_record.file_path)

            if not source_path.is_absolute():
                source_path = (repository_path / source_path)

            source = source_path.read_bytes()

            symbols, _references = extract_symbols(
                source=source,
                file_path=file_record.file_path,
                language=file_record.language,
                commit_sha=commit_sha,
            )

            all_symbols.extend(symbols)

        # 5. Index only this repository.
        engine = HybridSearchEngine()

        engine.index_repository(
            chunks=chunks,
            symbols=all_symbols,
            repository_id=repository_id,
            replace_existing=True,
        )

        # 6. Update repository metadata.
        with get_connection() as connection:

            with connection.cursor() as cursor:

                cursor.execute(
                    """
                    UPDATE repositories

                    SET
                        indexed_commit_sha = %s,
                        last_indexed_at = CURRENT_TIMESTAMP,
                        status = 'INDEXED'

                    WHERE repository_id = %s
                    """,
                    (
                        commit_sha,
                        repository_id,
                    ),
                )

            connection.commit()

        _update_status(
            repository_id,
            status="completed",
            completed_at=datetime.now(
                timezone.utc
            ).isoformat(),
            total_discovered_files=(
                scan_result.total_discovered_files
            ),
            total_safe_files=len(
                scan_result.safe_files
            ),
            total_excluded_files=(
                scan_result.total_excluded_files
            ),
            total_chunks=len(chunks),
            total_symbols=len(all_symbols),
            error=None,
        )

    except Exception:

        logger.exception(
            "Repository indexing failed: %s",
            repository_id,
        )

        with get_connection() as connection:

            with connection.cursor() as cursor:

                cursor.execute(
                    """
                    UPDATE repositories
                    SET status = 'FAILED'
                    WHERE repository_id = %s
                    """,
                    (repository_id,),
                )

            connection.commit()

        _update_status(
            repository_id,
            status="failed",
            completed_at=datetime.now(
                timezone.utc
            ).isoformat(),
            error=(
                "Repository indexing failed. "
                "Check backend logs for details."
            ),
        )