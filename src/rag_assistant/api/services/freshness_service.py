import asyncio
import logging
from typing import Any

from rag_assistant.database.connection import get_connection
from rag_assistant.github.github_client import GitHubClient
from rag_assistant.ingestion.secret_scanner import sanitize_error_message

logger = logging.getLogger(__name__)


def _to_iso(value: Any) -> str | None:
    if value is None:
        return None
    if hasattr(value, "isoformat"):
        return value.isoformat()
    return str(value)


def compute_freshness_state(
    repo_row: dict[str, Any],
    in_memory_index_status: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Compute deterministic repository index and history freshness status.
    """
    repo_status = (repo_row.get("status") or "PENDING_CLONE").upper()
    sync_status = (repo_row.get("sync_status") or "IDLE").upper()
    indexed_sha = repo_row.get("indexed_commit_sha")
    latest_sha = repo_row.get("latest_default_branch_commit_sha")
    last_indexed_at = _to_iso(repo_row.get("last_indexed_at"))
    last_history_synced_at = _to_iso(repo_row.get("last_history_synced_at"))
    last_sync_error = repo_row.get("last_sync_error")

    mem_status = (in_memory_index_status or {}).get("status")
    is_currently_indexing = (
        repo_status == "INDEXING"
        or sync_status == "SYNCING"
        or mem_status in {"queued", "running"}
    )

    if is_currently_indexing:
        freshness_status = "INDEXING"
        is_stale = bool(indexed_sha and latest_sha and indexed_sha != latest_sha) or not indexed_sha
        stale_reason = "Repository indexing or synchronization is currently in progress."
    elif repo_status == "FAILED" or sync_status == "FAILED":
        freshness_status = "FAILED"
        is_stale = True
        stale_reason = (
            f"Last synchronization failed: {last_sync_error}"
            if last_sync_error
            else "Last indexing or synchronization failed."
        )
    elif not indexed_sha:
        freshness_status = "NOT_INDEXED"
        is_stale = True
        stale_reason = "Repository has not been indexed yet."
    elif latest_sha and indexed_sha != latest_sha:
        freshness_status = "BEHIND"
        is_stale = True
        stale_reason = (
            f"Index is behind default branch "
            f"(indexed {indexed_sha[:7]}, latest {latest_sha[:7]})."
        )
    else:
        freshness_status = "UP_TO_DATE"
        is_stale = False
        stale_reason = None

    return {
        "repository_id": repo_row["repository_id"],
        "default_branch": repo_row.get("default_branch") or "main",
        "status": repo_status,
        "indexed_commit_sha": indexed_sha,
        "latest_default_branch_commit_sha": latest_sha,
        "last_indexed_at": last_indexed_at,
        "last_history_synced_at": last_history_synced_at,
        "sync_status": sync_status,
        "last_sync_error": last_sync_error,
        "freshness_status": freshness_status,
        "is_stale": is_stale,
        "stale_reason": stale_reason,
    }


def _fetch_latest_default_branch_sha(
    installation_id: int,
    github_repo_id: int,
    owner: str,
    repo_name: str,
    branch: str,
) -> str | None:
    async def _query() -> str | None:
        client = GitHubClient(require_oauth=False)
        token = await client.create_installation_token(
            installation_id=installation_id,
            repository_id=github_repo_id,
            permissions={"contents": "read", "metadata": "read"},
        )
        return await client.get_branch_head_sha(
            token=token,
            owner=owner,
            repo=repo_name,
            branch=branch,
        )

    return asyncio.run(_query())


def refresh_default_branch_commit(repository_id: str) -> str | None:
    """
    Query GitHub for the latest commit SHA on the repository's default branch
    and update freshness metadata in PostgreSQL.
    """
    with get_connection(register_vector_type=False) as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                """
                SELECT
                    r.repository_id,
                    r.default_branch,
                    r.github_repo_id,
                    r.installation_id,
                    g.owner,
                    g.name,
                    g.default_branch AS github_default_branch
                FROM repositories r
                LEFT JOIN github_accessible_repositories g
                    ON g.github_repo_id = r.github_repo_id
                WHERE r.repository_id = %s
                """,
                (repository_id,),
            )
            row = cursor.fetchone()

    if not row:
        raise ValueError("Repository is not registered.")

    github_repo_id = row.get("github_repo_id")
    installation_id = row.get("installation_id")
    owner = row.get("owner")
    repo_name = row.get("name")
    branch = row.get("default_branch") or row.get("github_default_branch") or "main"

    if not github_repo_id or not installation_id or not owner or not repo_name:
        return None

    try:
        latest_sha = _fetch_latest_default_branch_sha(
            installation_id=int(installation_id),
            github_repo_id=int(github_repo_id),
            owner=owner,
            repo_name=repo_name,
            branch=branch,
        )
        with get_connection(register_vector_type=False) as connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    """
                    UPDATE repositories
                    SET
                        latest_default_branch_commit_sha = COALESCE(%s, latest_default_branch_commit_sha),
                        last_freshness_checked_at = CURRENT_TIMESTAMP
                    WHERE repository_id = %s
                    """,
                    (latest_sha, repository_id),
                )
            connection.commit()
        return latest_sha
    except Exception as exc:
        logger.warning(
            "Unable to refresh default branch commit for repository_id=%s: %s",
            repository_id,
            sanitize_error_message(exc),
        )
        with get_connection(register_vector_type=False) as connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    """
                    UPDATE repositories
                    SET
                        last_sync_error = %s,
                        last_freshness_checked_at = CURRENT_TIMESTAMP
                    WHERE repository_id = %s
                    """,
                    (sanitize_error_message(exc), repository_id),
                )
            connection.commit()
        return None


def get_repository_freshness(
    repository_id: str,
    refresh_from_github: bool = False,
    in_memory_index_status: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Return repository freshness state, optionally refreshing from GitHub first.
    """
    if refresh_from_github:
        refresh_default_branch_commit(repository_id)

    with get_connection(register_vector_type=False) as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                """
                SELECT
                    repository_id,
                    repository_url,
                    default_branch,
                    status,
                    indexed_commit_sha,
                    latest_default_branch_commit_sha,
                    last_indexed_at,
                    last_history_synced_at,
                    sync_status,
                    last_sync_error,
                    last_freshness_checked_at
                FROM repositories
                WHERE repository_id = %s
                """,
                (repository_id,),
            )
            row = cursor.fetchone()

    if not row:
        raise ValueError("Repository is not registered.")

    return compute_freshness_state(row, in_memory_index_status=in_memory_index_status)
