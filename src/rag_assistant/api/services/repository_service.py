import os
import shutil
import subprocess
import uuid

from pathlib import Path
from threading import Lock
from urllib.parse import urlparse
from rag_assistant.database.connection import (get_connection)
from rag_assistant.api.services.freshness_service import (compute_freshness_state)


_clone_locks_guard = Lock()
_clone_locks: dict[str, Lock] = {}


def _get_clone_lock(repository_id: str) -> Lock:

    with _clone_locks_guard:

        if repository_id not in _clone_locks:
            _clone_locks[repository_id] = Lock()

        return _clone_locks[repository_id]


def _get_repositories_dir() -> Path:

    configured_dir = os.getenv("REPOSITORIES_DIR")

    if configured_dir:
        return Path(configured_dir).resolve()

    project_root = Path(__file__).resolve().parents[4]

    return (project_root / "data" / "repositories").resolve()


def _serialize_repository(repository: dict | None):

    if not repository:
        return repository

    serialized = dict(repository)
    freshness = compute_freshness_state(serialized)

    last_indexed_at = serialized.get("last_indexed_at")
    if last_indexed_at is not None and hasattr(last_indexed_at, "isoformat"):
        serialized["last_indexed_at"] = last_indexed_at.isoformat()

    last_history_synced_at = serialized.get("last_history_synced_at")
    if last_history_synced_at is not None and hasattr(last_history_synced_at, "isoformat"):
        serialized["last_history_synced_at"] = last_history_synced_at.isoformat()

    serialized["latest_default_branch_commit_sha"] = freshness["latest_default_branch_commit_sha"]
    serialized["last_history_synced_at"] = freshness["last_history_synced_at"]
    serialized["sync_status"] = freshness["sync_status"]
    serialized["last_sync_error"] = freshness["last_sync_error"]
    serialized["freshness_status"] = freshness["freshness_status"]
    serialized["is_stale"] = freshness["is_stale"]
    serialized["stale_reason"] = freshness["stale_reason"]

    return serialized


def _validate_branch_name(branch_name: str) -> str:

    cleaned = (branch_name or "main").strip()

    if (
        not cleaned
        or cleaned.startswith("-")
        or ".." in cleaned
        or any(char.isspace() for char in cleaned)
    ):
        raise ValueError("Invalid default branch name.")

    return cleaned


def validate_github_url(repository_url: str):

    parsed = urlparse(repository_url.strip())

    if (
        parsed.scheme != "https"
        or parsed.hostname != "github.com"
        or parsed.username
        or parsed.password
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError("Only HTTPS GitHub repository URLs are supported.")

    parts = [
        part
        for part in parsed.path.strip("/").split("/")
        if part
    ]

    if (
        len(parts) != 2
        or parts[0] in {".", ".."}
        or parts[1] in {".", ".."}
    ):
        raise ValueError("Invalid GitHub repository URL.")

    repository_name = parts[1]

    if repository_name.endswith(".git"):
        repository_name = repository_name[:-4]

    if not repository_name:
        raise ValueError("Invalid GitHub repository name.")

    return (
        f"https://github.com/{parts[0]}/"
        f"{repository_name}.git"
    )


def register_repository(
    repository_url: str,
    default_branch: str = "main",
):

    normalized_url = validate_github_url(repository_url)

    repository_id = str(uuid.uuid4())

    with get_connection() as connection:

        with connection.cursor() as cursor:

            cursor.execute(
                """
                INSERT INTO repositories (
                    repository_id,
                    repository_url,
                    default_branch,
                    status
                )
                VALUES (%s, %s, %s, 'PENDING_CLONE')
                RETURNING
                    repository_id,
                    repository_url,
                    default_branch,
                    status,
                    indexed_commit_sha,
                    last_indexed_at,
                    latest_default_branch_commit_sha,
                    last_history_synced_at,
                    sync_status,
                    last_sync_error
                """,
                (
                    repository_id,
                    normalized_url,
                    default_branch.strip(),
                ),
            )

            repository = cursor.fetchone()

        connection.commit()

    return _serialize_repository(repository)


def list_repositories():

    with get_connection() as connection:

        with connection.cursor() as cursor:

            cursor.execute(
                """
                SELECT
                    repository_id,
                    repository_url,
                    default_branch,
                    status,
                    indexed_commit_sha,
                    last_indexed_at,
                    latest_default_branch_commit_sha,
                    last_history_synced_at,
                    sync_status,
                    last_sync_error

                FROM repositories

                ORDER BY created_at DESC
                """
            )

            return [
                _serialize_repository(row)
                for row in cursor.fetchall()
            ]


def get_repository(repository_id: str):

    with get_connection() as connection:

        with connection.cursor() as cursor:

            cursor.execute(
                """
                SELECT *
                FROM repositories
                WHERE repository_id = %s
                """,
                (repository_id,),
            )

            return cursor.fetchone()


def _run_git_clone(
    repository_url: str,
    target_path: Path,
    branch: str,
    timeout_seconds: int = 300,
) -> str:
    """
    Clone a validated HTTPS GitHub repository into target_path.
    """

    env = os.environ.copy()
    env["GIT_TERMINAL_PROMPT"] = "0"

    command = [
        "git",
        "clone",
        "--branch",
        branch,
        "--",
        repository_url,
        str(target_path),
    ]

    try:
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            env=env,
            timeout=timeout_seconds,
            check=False,
        )

        # Fallback to remote HEAD if the default 'main' branch does not exist.
        if (
            result.returncode != 0
            and branch == "main"
            and "not found in upstream origin" in (result.stderr or "").lower()
        ):
            if target_path.exists():
                shutil.rmtree(target_path, ignore_errors=True)

            result = subprocess.run(
                [
                    "git",
                    "clone",
                    "--",
                    repository_url,
                    str(target_path),
                ],
                capture_output=True,
                text=True,
                env=env,
                timeout=timeout_seconds,
                check=False,
            )

    except subprocess.TimeoutExpired as error:
        if target_path.exists():
            shutil.rmtree(target_path, ignore_errors=True)

        raise RuntimeError("Repository clone timed out.") from error

    if result.returncode != 0:
        if target_path.exists():
            shutil.rmtree(target_path, ignore_errors=True)

        stderr = (result.stderr or "").strip()
        raise RuntimeError(
            f"Failed to clone repository: {stderr or 'git clone exited with an error.'}"
        )

    branch_result = subprocess.run(
        [
            "git",
            "-C",
            str(target_path),
            "rev-parse",
            "--abbrev-ref",
            "HEAD",
        ],
        capture_output=True,
        text=True,
        check=False,
    )

    if branch_result.returncode == 0 and branch_result.stdout.strip():
        return branch_result.stdout.strip()

    return branch


def clone_repository(repository_id: str):
    """
    Clone a registered GitHub repository locally and mark it READY.
    """

    with _get_clone_lock(repository_id):

        repository = get_repository(repository_id)

        if not repository:
            raise ValueError("Repository is not registered.")

        repository_url = repository.get("repository_url")
        existing_local_path = repository.get("local_path")

        if not repository_url:
            if existing_local_path and Path(existing_local_path).is_dir():
                return _serialize_repository(repository)

            raise ValueError(
                "Repository URL is missing. "
                "Unable to clone repository."
            )

        normalized_url = validate_github_url(repository_url)
        branch = _validate_branch_name(repository.get("default_branch") or "main")

        if existing_local_path:
            target_path = Path(existing_local_path).resolve()
        else:
            target_path = (_get_repositories_dir() / repository_id).resolve()

        target_path.parent.mkdir(parents=True, exist_ok=True)

        if (target_path / ".git").is_dir():
            cloned_branch = branch
        else:
            if target_path.exists():
                shutil.rmtree(target_path)

            cloned_branch = _run_git_clone(
                repository_url=normalized_url,
                target_path=target_path,
                branch=branch,
            )

        with get_connection() as connection:

            with connection.cursor() as cursor:

                cursor.execute(
                    """
                    UPDATE repositories
                    SET
                        local_path = %s,
                        default_branch = %s,
                        status = CASE
                            WHEN status IN ('PENDING_CLONE', 'FAILED') THEN 'READY'
                            ELSE status
                        END
                    WHERE repository_id = %s
                    RETURNING
                        repository_id,
                        repository_url,
                        default_branch,
                        status,
                        indexed_commit_sha,
                        last_indexed_at,
                        latest_default_branch_commit_sha,
                        last_history_synced_at,
                        sync_status,
                        last_sync_error
                    """,
                    (
                        str(target_path),
                        cloned_branch,
                        repository_id,
                    ),
                )

                updated = cursor.fetchone()

            connection.commit()

        return _serialize_repository(updated)