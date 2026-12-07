import asyncio
import logging

from datetime import datetime, timezone
from pathlib import Path
from threading import Lock

from rag_assistant.database.connection import (get_connection)
from rag_assistant.api.services.repository_service import (
    clone_repository,
    get_repository,
)
from rag_assistant.github.github_client import GitHubClient
from rag_assistant.github.github_clone import update_github_repository
from rag_assistant.ingestion.repository_scanner import (scan_repository_safely)
from rag_assistant.ingestion.code_chunker import (chunk_repository_files, get_repository_commit)
from rag_assistant.ingestion.doc_chunker import (chunk_documentation_files)
from rag_assistant.ingestion.secret_scanner import (sanitize_error_message)
from rag_assistant.indexing.symbol_extractor import (extract_symbols)
from rag_assistant.search.hybrid_search import (HybridSearchEngine)


logger = logging.getLogger(__name__)

_status_lock = Lock()
_repo_locks_guard = Lock()
_repo_locks: dict[str, Lock] = {}

_index_status = {}


def _get_repo_lock(repository_id: str) -> Lock:
    with _repo_locks_guard:
        if repository_id not in _repo_locks:
            _repo_locks[repository_id] = Lock()
        return _repo_locks[repository_id]


def _resolve_repo_html_url(repository: dict) -> str | None:
    repo_url = (repository.get("repository_url") or "").strip()
    if repo_url.startswith("https://github.com/"):
        return repo_url[:-4] if repo_url.endswith(".git") else repo_url
    return None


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
                "total_doc_chunks": 0,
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
            "total_doc_chunks": 0,
            "error": None,
        }

    return True


def run_repository_indexing(
    repository_id: str,
    mark_as_latest: bool = False,
):

    started_at = datetime.now(timezone.utc).isoformat()

    _update_status(
        repository_id,
        status="running",
        started_at=started_at,
    )

    try:
        with _get_repo_lock(repository_id):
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

            # 3. Generate code chunks and documentation chunks.
            chunks = chunk_repository_files(
                repository_path=str(repository_path),
                safe_files=scan_result.safe_files,
            )

            doc_chunks = chunk_documentation_files(
                repository_path=str(repository_path),
                safe_files=scan_result.safe_files,
                commit_sha=commit_sha,
            )

            if not chunks and not doc_chunks:
                raise ValueError(
                    "No indexable code or documentation chunks were found. "
                    "Existing index was not modified."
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

            # 5. Index code and documentation only for this repository.
            engine = HybridSearchEngine()

            if chunks:
                engine.index_repository(
                    chunks=chunks,
                    symbols=all_symbols,
                    repository_id=repository_id,
                    replace_existing=True,
                )

            repo_html_url = _resolve_repo_html_url(repository)
            engine.index_documentation(
                doc_chunks=doc_chunks,
                repository_id=repository_id,
                repo_html_url=repo_html_url,
                replace_existing=True,
            )

            # 6. Update repository metadata.
            with get_connection() as connection:

                with connection.cursor() as cursor:
                    if mark_as_latest:
                        cursor.execute(
                            """
                            UPDATE repositories
                            SET
                                indexed_commit_sha = %s,
                                latest_default_branch_commit_sha = %s,
                                last_indexed_at = CURRENT_TIMESTAMP,
                                status = 'INDEXED',
                                last_sync_error = NULL
                            WHERE repository_id = %s
                            """,
                            (
                                commit_sha,
                                commit_sha,
                                repository_id,
                            ),
                        )
                    else:
                        cursor.execute(
                            """
                            UPDATE repositories
                            SET
                                indexed_commit_sha = %s,
                                latest_default_branch_commit_sha = COALESCE(
                                    latest_default_branch_commit_sha,
                                    %s
                                ),
                                last_indexed_at = CURRENT_TIMESTAMP,
                                status = 'INDEXED',
                                last_sync_error = NULL
                            WHERE repository_id = %s
                            """,
                            (
                                commit_sha,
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
                total_doc_chunks=len(doc_chunks),
                error=None,
            )

    except Exception as exc:

        safe_error = sanitize_error_message(exc)
        logger.exception(
            "Repository indexing failed: %s",
            repository_id,
        )

        with get_connection() as connection:

            with connection.cursor() as cursor:

                cursor.execute(
                    """
                    UPDATE repositories
                    SET
                        status = 'FAILED',
                        last_sync_error = %s
                    WHERE repository_id = %s
                    """,
                    (safe_error, repository_id),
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


def run_incremental_repository_indexing(
    repository_id: str,
    changed_files: list[str],
    removed_files: list[str],
    mark_as_latest: bool = True,
):
    """
    Incrementally re-index only changed/removed files in an already indexed repository.
    """
    started_at = datetime.now(timezone.utc).isoformat()
    _update_status(
        repository_id,
        status="running",
        started_at=started_at,
    )

    try:
        with _get_repo_lock(repository_id):
            repository = get_repository(repository_id)
            if not repository:
                raise ValueError("Repository is not registered.")

            repository_path_value = repository.get("local_path")
            if not repository_path_value:
                raise ValueError("Repository local path is missing.")

            repository_path = Path(repository_path_value).resolve()
            if not repository_path.is_dir():
                raise FileNotFoundError("Repository directory does not exist.")

            with get_connection() as connection:
                with connection.cursor() as cursor:
                    cursor.execute(
                        "UPDATE repositories SET status = 'INDEXING' WHERE repository_id = %s",
                        (repository_id,),
                    )
                connection.commit()

            scan_result = scan_repository_safely(str(repository_path))
            commit_sha = get_repository_commit(repository_path)

            changed_set = {path.replace("\\", "/") for path in changed_files}
            removed_set = {path.replace("\\", "/") for path in removed_files}
            affected_paths = sorted(changed_set | removed_set)

            safe_changed_files = [
                file_record
                for file_record in scan_result.safe_files
                if file_record.file_path.replace("\\", "/") in changed_set
            ]

            chunks = chunk_repository_files(
                repository_path=str(repository_path),
                safe_files=safe_changed_files,
            ) if safe_changed_files else []

            doc_chunks = chunk_documentation_files(
                repository_path=str(repository_path),
                safe_files=safe_changed_files,
                commit_sha=commit_sha,
            ) if safe_changed_files else []

            all_symbols = []
            for file_record in safe_changed_files:
                source_path = repository_path / file_record.file_path
                if not source_path.is_file():
                    continue
                symbols, _ = extract_symbols(
                    source=source_path.read_bytes(),
                    file_path=file_record.file_path,
                    language=file_record.language,
                    commit_sha=commit_sha,
                )
                all_symbols.extend(symbols)

            engine = HybridSearchEngine()
            engine.index_incremental_files(
                chunks=chunks,
                symbols=all_symbols,
                doc_chunks=doc_chunks,
                repository_id=repository_id,
                affected_file_paths=affected_paths,
                repo_html_url=_resolve_repo_html_url(repository),
            )

            with get_connection() as connection:
                with connection.cursor() as cursor:
                    if mark_as_latest:
                        cursor.execute(
                            """
                            UPDATE repositories
                            SET
                                indexed_commit_sha = %s,
                                latest_default_branch_commit_sha = %s,
                                last_indexed_at = CURRENT_TIMESTAMP,
                                status = 'INDEXED',
                                last_sync_error = NULL
                            WHERE repository_id = %s
                            """,
                            (commit_sha, commit_sha, repository_id),
                        )
                    else:
                        cursor.execute(
                            """
                            UPDATE repositories
                            SET
                                indexed_commit_sha = %s,
                                last_indexed_at = CURRENT_TIMESTAMP,
                                status = 'INDEXED',
                                last_sync_error = NULL
                            WHERE repository_id = %s
                            """,
                            (commit_sha, repository_id),
                        )
                connection.commit()

            _update_status(
                repository_id,
                status="completed",
                completed_at=datetime.now(timezone.utc).isoformat(),
                total_discovered_files=scan_result.total_discovered_files,
                total_safe_files=len(scan_result.safe_files),
                total_excluded_files=scan_result.total_excluded_files,
                total_chunks=len(chunks),
                total_symbols=len(all_symbols),
                total_doc_chunks=len(doc_chunks),
                error=None,
            )

    except Exception as exc:
        safe_error = sanitize_error_message(exc)
        logger.exception("Incremental repository indexing failed: %s", repository_id)
        with get_connection() as connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    """
                    UPDATE repositories
                    SET status = 'FAILED',
                        last_sync_error = %s
                    WHERE repository_id = %s
                    """,
                    (safe_error, repository_id),
                )
            connection.commit()
        _update_status(
            repository_id,
            status="failed",
            completed_at=datetime.now(timezone.utc).isoformat(),
            error="Incremental repository indexing failed. Check backend logs for details.",
        )


def sync_repository_after_push(
    repository_id: str,
    github_client: GitHubClient | None = None,
):
    """
    Pull latest default branch changes for a GitHub-connected repository and
    run incremental or full indexing as appropriate.
    """
    try:
        repository = get_repository(repository_id)
        if not repository:
            raise ValueError("Repository is not registered.")

        github_repo_id = repository.get("github_repo_id")
        installation_id = repository.get("installation_id")
        clone_url = repository.get("repository_url")
        local_path = repository.get("local_path")
        branch = repository.get("default_branch") or "main"

        if not github_repo_id or not installation_id or not clone_url:
            raise ValueError("Repository is not configured for GitHub synchronization.")

        client = github_client or GitHubClient(require_oauth=False)
        token = asyncio.run(
            client.create_installation_token(
                installation_id=int(installation_id),
                repository_id=int(github_repo_id),
                permissions={"contents": "read", "metadata": "read"},
            )
        )

        if not local_path:
            from os import getenv
            storage_root = Path(
                getenv("REPOSITORY_STORAGE_PATH", "data/repositories")
            ).resolve()
            local_path = str(storage_root / str(github_repo_id))

        update_result = update_github_repository(
            clone_url=clone_url,
            local_path=local_path,
            installation_token=token,
            branch=branch,
        )

        with get_connection() as connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    """
                    UPDATE repositories
                    SET
                        local_path = %s,
                        latest_default_branch_commit_sha = COALESCE(%s, latest_default_branch_commit_sha),
                        last_freshness_checked_at = CURRENT_TIMESTAMP
                    WHERE repository_id = %s
                    """,
                    (update_result.local_path, update_result.after_sha or None, repository_id),
                )
            connection.commit()

        has_existing_index = bool(repository.get("indexed_commit_sha"))
        total_affected = len(update_result.changed_files) + len(update_result.removed_files)

        if (
            has_existing_index
            and update_result.diff_available
            and 0 < total_affected <= 50
        ):
            run_incremental_repository_indexing(
                repository_id=repository_id,
                changed_files=update_result.changed_files,
                removed_files=update_result.removed_files,
                mark_as_latest=True,
            )
        elif has_existing_index and update_result.diff_available and total_affected == 0:
            # No code/doc changes; ensure indexed_commit_sha & status reflect current HEAD.
            if update_result.after_sha:
                with get_connection() as connection:
                    with connection.cursor() as cursor:
                        cursor.execute(
                            """
                            UPDATE repositories
                            SET
                                indexed_commit_sha = %s,
                                latest_default_branch_commit_sha = %s,
                                last_indexed_at = CURRENT_TIMESTAMP,
                                status = 'INDEXED',
                                last_sync_error = NULL
                            WHERE repository_id = %s
                            """,
                            (update_result.after_sha, update_result.after_sha, repository_id),
                        )
                    connection.commit()
        else:
            run_repository_indexing(
                repository_id=repository_id,
                mark_as_latest=True,
            )

    except Exception as exc:
        safe_error = sanitize_error_message(exc)
        logger.exception("Post-push repository sync failed: %s", repository_id)
        with get_connection() as connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    """
                    UPDATE repositories
                    SET
                        status = 'FAILED',
                        last_sync_error = %s
                    WHERE repository_id = %s
                    """,
                    (safe_error, repository_id),
                )
            connection.commit()
