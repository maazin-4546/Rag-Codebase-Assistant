import hashlib
import hmac
import logging
import os
import secrets
import time
import uuid
from pathlib import Path
from urllib.parse import urlencode

import psycopg
from dotenv import load_dotenv
from fastapi import APIRouter, HTTPException, Request, Response
from fastapi.responses import RedirectResponse
from psycopg.rows import dict_row

from rag_assistant.github.github_client import GitHubClient
from rag_assistant.github.github_clone import (clone_github_repository)

load_dotenv()

logger = logging.getLogger(__name__)

router = APIRouter(tags=["GitHub"])


def get_db_connection():
    database_url = os.getenv("DATABASE_URL")

    if not database_url:
        raise RuntimeError("DATABASE_URL is missing.")

    return psycopg.connect(
        database_url,
        row_factory=dict_row,
    )


def get_github_client():
    return GitHubClient()


STATE_TTL_SECONDS = 600


def _create_oauth_state() -> str:
    state_secret = (os.getenv("GITHUB_OAUTH_STATE_SECRET") or "").strip()
    nonce = secrets.token_urlsafe(24)

    if not state_secret:
        return nonce

    timestamp = str(int(time.time()))
    payload = f"{timestamp}.{nonce}"
    signature = hmac.new(
        state_secret.encode("utf-8"),
        payload.encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()

    return f"{payload}.{signature}"


def _verify_oauth_state(state: str, saved_state: str | None) -> bool:
    state_secret = (os.getenv("GITHUB_OAUTH_STATE_SECRET") or "").strip()

    if state_secret:
        parts = state.split(".")

        if len(parts) != 3:
            return False

        timestamp_str, nonce, signature = parts

        if not timestamp_str.isdigit() or not nonce or not signature:
            return False

        age = int(time.time()) - int(timestamp_str)

        if age < 0 or age > STATE_TTL_SECONDS:
            return False

        payload = f"{timestamp_str}.{nonce}"
        expected_signature = hmac.new(
            state_secret.encode("utf-8"),
            payload.encode("utf-8"),
            hashlib.sha256,
        ).hexdigest()

        return hmac.compare_digest(signature, expected_signature)

    return bool(saved_state and secrets.compare_digest(saved_state, state))


@router.get("/github/connect")
async def connect_github():
    """
    Start GitHub App user authorization.
    """

    client_id = (os.getenv("GITHUB_CLIENT_ID") or "").strip()
    callback_url = (os.getenv("GITHUB_CALLBACK_URL") or "").strip()

    if not client_id or not callback_url:
        raise HTTPException(
            status_code=500,
            detail="GitHub OAuth configuration is incomplete.",
        )

    state = _create_oauth_state()

    params = {
        "client_id": client_id,
        "redirect_uri": callback_url,
        "state": state,
    }

    authorization_url = ("https://github.com/login/oauth/authorize?" + urlencode(params))

    response = RedirectResponse(
        url=authorization_url,
        status_code=302,
    )

    response.set_cookie(
        key="github_oauth_state",
        value=state,
        httponly=True,
        secure=callback_url.startswith("https://"),
        samesite="lax",
        max_age=600,
    )

    return response


@router.get("/github/callback")
async def github_callback(
    request: Request,
    response: Response,
    code: str | None = None,
    state: str | None = None,
    error: str | None = None,
):
    """
    Handle GitHub OAuth callback and discover accessible repositories.
    """

    if error:
        logger.warning("GitHub authorization returned error: %s", error)
        raise HTTPException(
            status_code=400,
            detail=f"GitHub authorization failed: {error}",
        )

    if not code or not state:
        logger.warning("GitHub callback missing code or state.")
        raise HTTPException(
            status_code=400,
            detail="GitHub authorization code or state is missing.",
        )

    saved_state = request.cookies.get("github_oauth_state")

    if not _verify_oauth_state(state, saved_state):
        logger.warning("GitHub callback failed OAuth state validation.")
        raise HTTPException(
            status_code=400,
            detail="Invalid GitHub OAuth state.",
        )

    client = get_github_client()
    callback_url = (os.getenv("GITHUB_CALLBACK_URL") or "").strip() or None

    try:
        token_data = await client.exchange_code(
            code,
            redirect_uri=callback_url,
        )
        user_token = token_data["access_token"]

        github_user = await client.get_authenticated_user(user_token)
        installations = await client.get_user_installations(user_token)

        if not installations:
            logger.warning(
                "No accessible GitHub App installation found for user %s.",
                github_user.get("login"),
            )
            raise HTTPException(
                status_code=400,
                detail=(
                    "No accessible GitHub App installation found. "
                    "Install the GitHub App on your account first."
                ),
            )

        total_repositories = 0

        with get_db_connection() as connection:
            with connection.cursor() as cursor:

                for installation in installations:
                    installation_id = installation["id"]

                    repositories = (
                        await client.get_installation_repositories(
                            user_token,
                            installation_id,
                        )
                    )

                    total_repositories += len(repositories)

                    account = installation.get("account") or {}

                    cursor.execute(
                        """
                        INSERT INTO github_connections (
                            installation_id,
                            github_user_id,
                            github_login,
                            account_login,
                            account_type,
                            connected_at
                        )
                        VALUES (%s, %s, %s, %s, %s, CURRENT_TIMESTAMP)
                        ON CONFLICT (installation_id)
                        DO UPDATE SET
                            github_user_id = EXCLUDED.github_user_id,
                            github_login = EXCLUDED.github_login,
                            account_login = EXCLUDED.account_login,
                            account_type = EXCLUDED.account_type,
                            connected_at = CURRENT_TIMESTAMP
                        """,
                        (
                            installation_id,
                            github_user["id"],
                            github_user["login"],
                            account.get("login"),
                            account.get("type"),
                        ),
                    )

                    cursor.execute(
                        """
                        DELETE FROM github_accessible_repositories
                        WHERE installation_id = %s
                        """,
                        (installation_id,),
                    )

                    for repo in repositories:
                        owner = repo.get("owner") or {}

                        cursor.execute(
                            """
                            INSERT INTO github_accessible_repositories (
                                github_repo_id,
                                installation_id,
                                owner,
                                name,
                                full_name,
                                clone_url,
                                default_branch,
                                is_private,
                                html_url,
                                updated_at
                            )
                            VALUES (
                                %s, %s, %s, %s, %s,
                                %s, %s, %s, %s,
                                CURRENT_TIMESTAMP
                            )
                            ON CONFLICT (github_repo_id)
                            DO UPDATE SET
                                installation_id = EXCLUDED.installation_id,
                                owner = EXCLUDED.owner,
                                name = EXCLUDED.name,
                                full_name = EXCLUDED.full_name,
                                clone_url = EXCLUDED.clone_url,
                                default_branch = EXCLUDED.default_branch,
                                is_private = EXCLUDED.is_private,
                                html_url = EXCLUDED.html_url,
                                updated_at = CURRENT_TIMESTAMP
                            """,
                            (
                                repo["id"],
                                installation_id,
                                owner.get("login", ""),
                                repo["name"],
                                repo["full_name"],
                                repo["clone_url"],
                                repo.get("default_branch"),
                                repo.get("private", False),
                                repo.get("html_url"),
                            ),
                        )

        response.delete_cookie("github_oauth_state")

        return {
            "message": "GitHub connected successfully.",
            "github_user": github_user["login"],
            "installations_connected": len(installations),
            "repositories_discovered": total_repositories,
        }

    except HTTPException:
        raise

    except Exception as exc:
        logger.exception("Unable to complete GitHub connection.")

        raise HTTPException(
            status_code=500,
            detail="Unable to complete GitHub connection.",
        ) from exc


@router.get("/github/repositories")
def list_github_repositories():
    """
    List repositories discovered during GitHub authorization.
    """

    with get_db_connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                """
                SELECT
                    github_repo_id,
                    installation_id,
                    owner,
                    name,
                    full_name,
                    default_branch,
                    is_private,
                    html_url
                FROM github_accessible_repositories
                ORDER BY full_name
                """
            )

            repositories = cursor.fetchall()

    return {
        "total": len(repositories),
        "repositories": repositories,
    }


@router.post("/github/repositories/{github_repo_id}/onboard")
def onboard_github_repository(github_repo_id: int):
    """
    Register and clone a repository discovered through GitHub OAuth.
    """

    with get_db_connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                """
                SELECT *
                FROM github_accessible_repositories
                WHERE github_repo_id = %s
                """,
                (github_repo_id,),
            )

            github_repo = cursor.fetchone()

            if not github_repo:
                raise HTTPException(
                    status_code=404,
                    detail=(
                        "Repository is not in the authorized "
                        "GitHub repository list."
                    ),
                )

            cursor.execute(
                """
                INSERT INTO repositories (
                    repository_id,
                    repository_url,
                    local_path,
                    default_branch,
                    status,
                    github_repo_id,
                    installation_id
                )
                VALUES (
                    %s, %s, NULL, %s,
                    'PENDING_CLONE', %s, %s
                )
                ON CONFLICT (github_repo_id)
                DO UPDATE SET
                    repository_url = EXCLUDED.repository_url,
                    default_branch = EXCLUDED.default_branch,
                    installation_id = EXCLUDED.installation_id
                RETURNING repository_id
                """,
                (
                    str(uuid.uuid4()),
                    github_repo["clone_url"],
                    github_repo["default_branch"],
                    github_repo_id,
                    github_repo["installation_id"],
                ),
            )

            repository = cursor.fetchone()
            repository_id = str(repository["repository_id"])

    try:
        client = get_github_client()

        installation_token = _run_async_token_creation(
            client,
            github_repo["installation_id"],
            github_repo_id,
        )

        storage_root = Path(
            os.getenv(
                "REPOSITORY_STORAGE_PATH",
                "data/repositories",
            )
        ).resolve()

        destination = storage_root / str(github_repo_id)

        local_path = clone_github_repository(
            clone_url=github_repo["clone_url"],
            destination=str(destination),
            installation_token=installation_token,
            branch=github_repo["default_branch"],
        )

        with get_db_connection() as connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    """
                    UPDATE repositories
                    SET local_path = %s,
                        status = 'READY'
                    WHERE repository_id = %s
                    """,
                    (
                        local_path,
                        repository_id,
                    ),
                )

        return {
            "message": "GitHub repository cloned successfully.",
            "repository_id": repository_id,
            "github_repo": github_repo["full_name"],
            "local_path": local_path,
            "status": "READY",
        }

    except Exception as exc:
        logger.exception("Repository cloning failed for repository_id=%s.", repository_id)

        with get_db_connection() as connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    """
                    UPDATE repositories
                    SET status = 'FAILED'
                    WHERE repository_id = %s
                    """,
                    (repository_id,),
                )

        raise HTTPException(
            status_code=500,
            detail="Repository cloning failed. Check server logs.",
        ) from exc


def _run_async_token_creation(
    client: GitHubClient,
    installation_id: int,
    github_repo_id: int,
) -> str:
    """
    Bridge async GitHub API calls from this synchronous route.
    """

    import asyncio

    return asyncio.run(
        client.create_installation_token(
            installation_id,
            github_repo_id,
        )
    )