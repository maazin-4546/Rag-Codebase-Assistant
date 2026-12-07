import hashlib
import hmac
import json
import logging
import os
import secrets
import time
import uuid
from pathlib import Path
from urllib.parse import urlencode

import psycopg
from dotenv import load_dotenv
from fastapi import APIRouter, BackgroundTasks, HTTPException, Request, Response, status
from fastapi.responses import RedirectResponse
from psycopg.rows import dict_row

from rag_assistant.api.services.history_service import (
    sync_webhook_issue,
    sync_webhook_issue_comment,
    sync_webhook_pr_review,
    sync_webhook_pr_review_comment,
    sync_webhook_pull_request,
)
from rag_assistant.api.services.indexing_service import (sync_repository_after_push)
from rag_assistant.github.github_client import GitHubClient
from rag_assistant.github.github_clone import (clone_github_repository)
from rag_assistant.ingestion.secret_scanner import (sanitize_error_message)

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


_SUPPORTED_WEBHOOK_EVENTS = {
    "ping",
    "push",
    "pull_request",
    "issues",
    "issue_comment",
    "pull_request_review",
    "pull_request_review_comment",
}


def verify_webhook_signature(
    payload_body: bytes,
    signature_header: str | None,
    webhook_secret: str,
) -> bool:
    if not signature_header or not signature_header.startswith("sha256="):
        return False

    received_digest = signature_header[len("sha256="):].strip()
    if not received_digest:
        return False

    expected_digest = hmac.new(
        webhook_secret.encode("utf-8"),
        payload_body,
        hashlib.sha256,
    ).hexdigest()

    return hmac.compare_digest(expected_digest, received_digest)


def _mark_webhook_delivery_status(delivery_id: str, delivery_status: str) -> None:
    try:
        with get_db_connection() as connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    """
                    UPDATE github_webhook_deliveries
                    SET status = %s,
                        processed_at = CURRENT_TIMESTAMP
                    WHERE delivery_id = %s
                    """,
                    (delivery_status, delivery_id),
                )
            connection.commit()
    except Exception:
        logger.warning("Unable to update webhook delivery status for delivery_id=%s", delivery_id)


def _process_webhook_event(
    delivery_id: str,
    event_type: str,
    repository_id: str,
    default_branch: str,
    payload: dict,
) -> None:
    try:
        action = payload.get("action")

        if event_type == "push":
            sync_repository_after_push(repository_id=repository_id)

        elif event_type == "pull_request":
            pr_payload = payload.get("pull_request") or {}
            sync_webhook_pull_request(
                repository_id=repository_id,
                pr_payload=pr_payload,
            )
            base_ref = (pr_payload.get("base") or {}).get("ref")
            if (
                action == "closed"
                and pr_payload.get("merged") is True
                and base_ref == default_branch
            ):
                sync_repository_after_push(repository_id=repository_id)

        elif event_type == "pull_request_review":
            sync_webhook_pr_review(
                repository_id=repository_id,
                pr_payload=payload.get("pull_request") or {},
                review_payload=payload.get("review") or {},
                action=action,
            )

        elif event_type == "pull_request_review_comment":
            sync_webhook_pr_review_comment(
                repository_id=repository_id,
                pr_payload=payload.get("pull_request") or {},
                comment_payload=payload.get("comment") or {},
                action=action,
            )

        elif event_type == "issues":
            sync_webhook_issue(
                repository_id=repository_id,
                issue_payload=payload.get("issue") or {},
                action=action,
            )

        elif event_type == "issue_comment":
            sync_webhook_issue_comment(
                repository_id=repository_id,
                issue_payload=payload.get("issue") or {},
                comment_payload=payload.get("comment") or {},
                action=action,
            )

        _mark_webhook_delivery_status(delivery_id, "PROCESSED")

    except Exception as exc:
        logger.warning(
            "Background webhook processing failed for delivery_id=%s event=%s: %s",
            delivery_id,
            event_type,
            sanitize_error_message(exc),
        )
        _mark_webhook_delivery_status(delivery_id, "FAILED")


@router.post("/github/webhooks", status_code=status.HTTP_202_ACCEPTED)
async def handle_github_webhook(
    request: Request,
    background_tasks: BackgroundTasks,
):
    """
    Receive and verify GitHub webhook events and schedule background updates.
    """
    webhook_secret = (os.getenv("GITHUB_WEBHOOK_SECRET") or "").strip()
    if not webhook_secret:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="GitHub webhook secret is not configured.",
        )

    raw_body = await request.body()
    signature_header = request.headers.get("X-Hub-Signature-256")

    if not verify_webhook_signature(raw_body, signature_header, webhook_secret):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid GitHub webhook signature.",
        )

    event_type = (request.headers.get("X-GitHub-Event") or "").strip()
    if not event_type:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Missing X-GitHub-Event header.",
        )

    try:
        payload = json.loads(raw_body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid JSON webhook payload.",
        ) from exc

    if not isinstance(payload, dict):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Webhook payload must be a JSON object.",
        )

    payload_hash = hashlib.sha256(raw_body).hexdigest()
    delivery_id = (
        request.headers.get("X-GitHub-Delivery") or ""
    ).strip() or f"{event_type}:{payload_hash}"

    if event_type == "ping":
        return {"status": "ok", "event": "ping", "delivery_id": delivery_id}

    if event_type not in _SUPPORTED_WEBHOOK_EVENTS:
        return {
            "status": "ignored",
            "event": event_type,
            "reason": "Unsupported webhook event.",
        }

    repo_payload = payload.get("repository") or {}
    github_repo_id = repo_payload.get("id")
    if not github_repo_id:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Webhook payload is missing repository.id.",
        )

    action = payload.get("action")

    with get_db_connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                """
                SELECT repository_id, default_branch
                FROM repositories
                WHERE github_repo_id = %s
                """,
                (int(github_repo_id),),
            )
            repo_row = cursor.fetchone()

            if not repo_row:
                return {
                    "status": "ignored",
                    "event": event_type,
                    "github_repo_id": github_repo_id,
                    "reason": "Repository is not onboarded.",
                }

            repository_id = str(repo_row["repository_id"])
            default_branch = repo_row.get("default_branch") or "main"

            # Check branch relevance for push events before scheduling work.
            if event_type == "push":
                ref = payload.get("ref") or ""
                if payload.get("deleted") is True or ref != f"refs/heads/{default_branch}":
                    return {
                        "status": "ignored",
                        "event": event_type,
                        "repository_id": repository_id,
                        "reason": f"Push is not for default branch '{default_branch}'.",
                    }

            cursor.execute(
                """
                INSERT INTO github_webhook_deliveries (
                    delivery_id,
                    github_repo_id,
                    event_type,
                    action,
                    payload_hash,
                    status
                )
                VALUES (%s, %s, %s, %s, %s, 'RECEIVED')
                ON CONFLICT (delivery_id) DO NOTHING
                RETURNING delivery_id
                """,
                (
                    delivery_id,
                    int(github_repo_id),
                    event_type,
                    action,
                    payload_hash,
                ),
            )
            inserted = cursor.fetchone()
            if not inserted:
                connection.commit()
                return {
                    "status": "duplicate",
                    "event": event_type,
                    "delivery_id": delivery_id,
                    "repository_id": repository_id,
                }

            # Immediately update latest default branch commit SHA so freshness
            # reflects that the index is behind until background sync finishes.
            if event_type == "push" and payload.get("after"):
                cursor.execute(
                    """
                    UPDATE repositories
                    SET
                        latest_default_branch_commit_sha = %s,
                        last_freshness_checked_at = CURRENT_TIMESTAMP
                    WHERE repository_id = %s
                    """,
                    (payload["after"], repository_id),
                )
            elif event_type == "pull_request":
                pr_payload = payload.get("pull_request") or {}
                base_ref = (pr_payload.get("base") or {}).get("ref")
                merge_sha = pr_payload.get("merge_commit_sha")
                if (
                    action == "closed"
                    and pr_payload.get("merged") is True
                    and base_ref == default_branch
                    and merge_sha
                ):
                    cursor.execute(
                        """
                        UPDATE repositories
                        SET
                            latest_default_branch_commit_sha = %s,
                            last_freshness_checked_at = CURRENT_TIMESTAMP
                        WHERE repository_id = %s
                        """,
                        (merge_sha, repository_id),
                    )

        connection.commit()

    background_tasks.add_task(
        _process_webhook_event,
        delivery_id,
        event_type,
        repository_id,
        default_branch,
        payload,
    )

    return {
        "status": "accepted",
        "event": event_type,
        "delivery_id": delivery_id,
        "repository_id": repository_id,
    }