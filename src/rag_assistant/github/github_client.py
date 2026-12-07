import asyncio
import os
import re
import time
from typing import Any

import httpx
from dotenv import load_dotenv

from rag_assistant.github.github_auth import generate_github_app_jwt

load_dotenv()

_NEXT_LINK_PATTERN = re.compile(r'<([^>]+)>;\s*rel="next"')


class GitHubAPIError(RuntimeError):
    """Sanitized GitHub API error that never exposes credentials."""

    def __init__(self, message: str, status_code: int | None = None):
        super().__init__(message)
        self.status_code = status_code


class GitHubRateLimitError(GitHubAPIError):
    """Raised when GitHub API rate limiting exhausts retries."""

    def __init__(self, message: str, reset_at: int | None = None):
        super().__init__(message, status_code=429)
        self.reset_at = reset_at


class GitHubClient:
    def __init__(
        self,
        require_oauth: bool = True,
        max_retries: int = 3,
        max_retry_wait_seconds: float = 5.0,
    ):
        self.client_id = os.getenv("GITHUB_CLIENT_ID")
        self.client_secret = os.getenv("GITHUB_CLIENT_SECRET")
        self.api_url = (os.getenv("GITHUB_API_URL") or "https://api.github.com").rstrip("/")
        self.api_version = os.getenv("GITHUB_API_VERSION", "2026-03-10")
        self.max_retries = max_retries
        self.max_retry_wait_seconds = max_retry_wait_seconds

        if require_oauth and (not self.client_id or not self.client_secret):
            raise RuntimeError("GitHub OAuth credentials are missing.")

    def _headers(self, token: str) -> dict[str, str]:
        return {
            "Accept": "application/vnd.github+json",
            "Authorization": f"Bearer {token}",
            "X-GitHub-Api-Version": self.api_version,
        }

    @staticmethod
    def _parse_next_link(link_header: str | None) -> str | None:
        if not link_header:
            return None
        match = _NEXT_LINK_PATTERN.search(link_header)
        return match.group(1) if match else None

    @staticmethod
    def _is_rate_limited(response: httpx.Response) -> bool:
        if response.status_code == 429:
            return True
        if response.status_code == 403:
            remaining = response.headers.get("X-RateLimit-Remaining")
            if remaining == "0":
                return True
            if "Retry-After" in response.headers:
                return True
            try:
                body_text = (response.text or "").lower()
                if "rate limit" in body_text:
                    return True
            except Exception:
                pass
        return False

    def _compute_retry_delay(self, response: httpx.Response, attempt: int) -> float:
        retry_after = response.headers.get("Retry-After")
        if retry_after:
            try:
                return min(float(retry_after), self.max_retry_wait_seconds)
            except ValueError:
                pass

        reset_header = response.headers.get("X-RateLimit-Reset")
        if reset_header:
            try:
                wait = max(0.0, float(reset_header) - time.time())
                return min(wait, self.max_retry_wait_seconds)
            except ValueError:
                pass

        return min(0.5 * (2**attempt), self.max_retry_wait_seconds)

    async def _request(
        self,
        client: httpx.AsyncClient,
        method: str,
        url: str,
        token: str,
        params: dict[str, Any] | None = None,
        json_body: dict[str, Any] | None = None,
    ) -> httpx.Response:
        for attempt in range(self.max_retries + 1):
            response = await client.request(
                method=method,
                url=url,
                headers=self._headers(token),
                params=params,
                json=json_body,
            )

            if self._is_rate_limited(response):
                if attempt < self.max_retries:
                    delay = self._compute_retry_delay(response, attempt)
                    if delay > 0:
                        await asyncio.sleep(delay)
                    continue
                reset_at = None
                try:
                    reset_header = response.headers.get("X-RateLimit-Reset")
                    reset_at = int(reset_header) if reset_header else None
                except ValueError:
                    reset_at = None
                raise GitHubRateLimitError(
                    "GitHub API rate limit exceeded.",
                    reset_at=reset_at,
                )

            if response.status_code in {500, 502, 503, 504} and attempt < self.max_retries:
                delay = min(0.5 * (2**attempt), self.max_retry_wait_seconds)
                if delay > 0:
                    await asyncio.sleep(delay)
                continue

            if response.status_code >= 400:
                detail = ""
                try:
                    payload = response.json()
                    if isinstance(payload, dict):
                        detail = str(payload.get("message") or "")
                except Exception:
                    detail = ""
                message = f"GitHub API request failed with status {response.status_code}"
                if detail:
                    message = f"{message}: {detail}"
                raise GitHubAPIError(message, status_code=response.status_code)

            return response

        raise GitHubAPIError("GitHub API request failed after retries.")

    async def _paginate(
        self,
        token: str,
        url: str,
        params: dict[str, Any] | None = None,
        per_page: int = 100,
        max_pages: int = 100,
    ) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        next_url: str | None = url
        next_params: dict[str, Any] | None = dict(params or {})
        next_params.setdefault("per_page", per_page)
        next_params.setdefault("page", 1)
        seen_urls: set[str] = set()

        async with httpx.AsyncClient(timeout=30) as client:
            for _ in range(max_pages):
                if not next_url:
                    break

                response = await self._request(
                    client=client,
                    method="GET",
                    url=next_url,
                    token=token,
                    params=next_params,
                )
                batch = response.json()
                if not isinstance(batch, list):
                    break

                results.extend(batch)

                link_next = self._parse_next_link(response.headers.get("Link"))
                if link_next:
                    if link_next in seen_urls:
                        break
                    seen_urls.add(link_next)
                    next_url = link_next
                    next_params = None
                else:
                    if len(batch) < per_page:
                        break
                    current_page = int((next_params or {}).get("page", 1))
                    next_params = dict(next_params or {})
                    next_params["page"] = current_page + 1

        return results

    async def exchange_code(
        self,
        code: str,
        redirect_uri: str | None = None,
    ) -> dict:
        if not self.client_id or not self.client_secret:
            raise RuntimeError("GitHub OAuth credentials are missing.")

        payload = {
            "client_id": self.client_id,
            "client_secret": self.client_secret,
            "code": code,
        }

        if redirect_uri:
            payload["redirect_uri"] = redirect_uri

        async with httpx.AsyncClient(timeout=30) as client:
            response = await client.post(
                "https://github.com/login/oauth/access_token",
                data=payload,
                headers={
                    "Accept": "application/json",
                },
            )

            response.raise_for_status()
            data = response.json()

        if "access_token" not in data:
            raise RuntimeError(data.get("error_description", "GitHub authorization failed."))

        return data

    async def get_authenticated_user(self, user_token: str) -> dict:
        async with httpx.AsyncClient(timeout=30) as client:
            response = await self._request(
                client=client,
                method="GET",
                url=f"{self.api_url}/user",
                token=user_token,
            )
            return response.json()

    async def get_user_installations(self, user_token: str) -> list[dict]:
        installations = []
        page = 1

        async with httpx.AsyncClient(timeout=30) as client:
            while True:
                response = await self._request(
                    client=client,
                    method="GET",
                    url=f"{self.api_url}/user/installations",
                    token=user_token,
                    params={
                        "per_page": 100,
                        "page": page,
                    },
                )

                batch = response.json().get("installations", [])
                installations.extend(batch)

                if len(batch) < 100:
                    break

                page += 1

        return installations

    async def get_installation_repositories(
        self,
        user_token: str,
        installation_id: int,
    ) -> list[dict]:
        repositories = []
        page = 1

        async with httpx.AsyncClient(timeout=30) as client:
            while True:
                response = await self._request(
                    client=client,
                    method="GET",
                    url=(
                        f"{self.api_url}/user/installations/"
                        f"{installation_id}/repositories"
                    ),
                    token=user_token,
                    params={
                        "per_page": 100,
                        "page": page,
                    },
                )

                batch = response.json().get("repositories", [])
                repositories.extend(batch)

                if len(batch) < 100:
                    break

                page += 1

        return repositories

    async def create_installation_token(
        self,
        installation_id: int,
        repository_id: int,
        permissions: dict[str, str] | None = None,
    ) -> str:
        requested_permissions = permissions or {
            "contents": "read",
            "metadata": "read",
        }

        for scope, level in requested_permissions.items():
            if level != "read":
                raise ValueError(
                    f"Write permission is forbidden for GitHub App tokens (requested {scope}:{level})."
                )

        app_jwt = generate_github_app_jwt()

        async with httpx.AsyncClient(timeout=30) as client:
            response = await self._request(
                client=client,
                method="POST",
                url=(
                    f"{self.api_url}/app/installations/"
                    f"{installation_id}/access_tokens"
                ),
                token=app_jwt,
                json_body={
                    "repository_ids": [repository_id],
                    "permissions": requested_permissions,
                },
            )

            return response.json()["token"]

    async def get_repository(
        self,
        token: str,
        owner: str,
        repo: str,
    ) -> dict[str, Any]:
        async with httpx.AsyncClient(timeout=30) as client:
            response = await self._request(
                client=client,
                method="GET",
                url=f"{self.api_url}/repos/{owner}/{repo}",
                token=token,
            )
            return response.json()

    async def get_branch_head_sha(
        self,
        token: str,
        owner: str,
        repo: str,
        branch: str,
    ) -> str | None:
        async with httpx.AsyncClient(timeout=30) as client:
            response = await self._request(
                client=client,
                method="GET",
                url=f"{self.api_url}/repos/{owner}/{repo}/branches/{branch}",
                token=token,
            )
            data = response.json()
            commit = data.get("commit") or {}
            return commit.get("sha")

    async def list_pull_requests(
        self,
        token: str,
        owner: str,
        repo: str,
        state: str = "all",
        since: str | None = None,
        per_page: int = 100,
        max_pages: int = 50,
    ) -> list[dict[str, Any]]:
        pull_requests: list[dict[str, Any]] = []
        next_url: str | None = f"{self.api_url}/repos/{owner}/{repo}/pulls"
        next_params: dict[str, Any] | None = {
            "state": state,
            "sort": "updated",
            "direction": "desc",
            "per_page": per_page,
            "page": 1,
        }
        seen_urls: set[str] = set()

        async with httpx.AsyncClient(timeout=30) as client:
            for _ in range(max_pages):
                if not next_url:
                    break

                response = await self._request(
                    client=client,
                    method="GET",
                    url=next_url,
                    token=token,
                    params=next_params,
                )
                batch = response.json()
                if not isinstance(batch, list) or not batch:
                    break

                reached_cursor = False
                for pr in batch:
                    updated_at = pr.get("updated_at") or ""
                    if since and updated_at and updated_at < since:
                        reached_cursor = True
                        break
                    pull_requests.append(pr)

                if reached_cursor:
                    break

                link_next = self._parse_next_link(response.headers.get("Link"))
                if link_next:
                    if link_next in seen_urls:
                        break
                    seen_urls.add(link_next)
                    next_url = link_next
                    next_params = None
                else:
                    if len(batch) < per_page:
                        break
                    current_page = int((next_params or {}).get("page", 1))
                    next_params = dict(next_params or {})
                    next_params["page"] = current_page + 1

        return pull_requests

    async def get_pull_request(
        self,
        token: str,
        owner: str,
        repo: str,
        pull_number: int,
    ) -> dict[str, Any]:
        async with httpx.AsyncClient(timeout=30) as client:
            response = await self._request(
                client=client,
                method="GET",
                url=f"{self.api_url}/repos/{owner}/{repo}/pulls/{pull_number}",
                token=token,
            )
            return response.json()

    async def list_pull_request_reviews(
        self,
        token: str,
        owner: str,
        repo: str,
        pull_number: int,
    ) -> list[dict[str, Any]]:
        return await self._paginate(
            token=token,
            url=f"{self.api_url}/repos/{owner}/{repo}/pulls/{pull_number}/reviews",
        )

    async def list_pull_request_review_comments(
        self,
        token: str,
        owner: str,
        repo: str,
        pull_number: int,
    ) -> list[dict[str, Any]]:
        return await self._paginate(
            token=token,
            url=f"{self.api_url}/repos/{owner}/{repo}/pulls/{pull_number}/comments",
        )

    async def list_pull_request_files(
        self,
        token: str,
        owner: str,
        repo: str,
        pull_number: int,
    ) -> list[dict[str, Any]]:
        return await self._paginate(
            token=token,
            url=f"{self.api_url}/repos/{owner}/{repo}/pulls/{pull_number}/files",
        )

    async def list_issues(
        self,
        token: str,
        owner: str,
        repo: str,
        state: str = "all",
        since: str | None = None,
    ) -> list[dict[str, Any]]:
        params: dict[str, Any] = {
            "state": state,
            "sort": "updated",
            "direction": "desc",
        }
        if since:
            params["since"] = since

        items = await self._paginate(
            token=token,
            url=f"{self.api_url}/repos/{owner}/{repo}/issues",
            params=params,
        )
        # GitHub's /issues endpoint includes pull requests; filter them out.
        return [item for item in items if "pull_request" not in item]

    async def list_issue_comments(
        self,
        token: str,
        owner: str,
        repo: str,
        issue_number: int | None = None,
        since: str | None = None,
    ) -> list[dict[str, Any]]:
        if issue_number is not None:
            url = f"{self.api_url}/repos/{owner}/{repo}/issues/{issue_number}/comments"
        else:
            url = f"{self.api_url}/repos/{owner}/{repo}/issues/comments"

        params: dict[str, Any] = {}
        if since:
            params["since"] = since

        return await self._paginate(
            token=token,
            url=url,
            params=params,
        )

    async def list_issue_timeline(
        self,
        token: str,
        owner: str,
        repo: str,
        issue_number: int,
    ) -> list[dict[str, Any]]:
        try:
            return await self._paginate(
                token=token,
                url=f"{self.api_url}/repos/{owner}/{repo}/issues/{issue_number}/timeline",
            )
        except GitHubAPIError as exc:
            if exc.status_code in {403, 404, 410}:
                return []
            raise
