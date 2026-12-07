import os

import httpx
from dotenv import load_dotenv

from rag_assistant.github.github_auth import (generate_github_app_jwt)

load_dotenv()


class GitHubClient:
    def __init__(self):
        self.client_id = os.getenv("GITHUB_CLIENT_ID")
        self.client_secret = os.getenv("GITHUB_CLIENT_SECRET")
        self.api_url = os.getenv("GITHUB_API_URL", "https://api.github.com")
        self.api_version = os.getenv("GITHUB_API_VERSION", "2026-03-10")

        if not self.client_id or not self.client_secret:
            raise RuntimeError("GitHub OAuth credentials are missing.")

    def _headers(self, token: str) -> dict:
        return {
            "Accept": "application/vnd.github+json",
            "Authorization": f"Bearer {token}",
            "X-GitHub-Api-Version": self.api_version,
        }

    async def exchange_code(
        self,
        code: str,
        redirect_uri: str | None = None,
    ) -> dict:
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
            response = await client.get(
                f"{self.api_url}/user",
                headers=self._headers(user_token),
            )

            response.raise_for_status()
            return response.json()

    async def get_user_installations(self, user_token: str) -> list[dict]:
        installations = []
        page = 1

        async with httpx.AsyncClient(timeout=30) as client:
            while True:
                response = await client.get(
                    f"{self.api_url}/user/installations",
                    params={
                        "per_page": 100,
                        "page": page,
                    },
                    headers=self._headers(user_token),
                )

                response.raise_for_status()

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
                response = await client.get(
                    f"{self.api_url}/user/installations/"
                    f"{installation_id}/repositories",
                    params={
                        "per_page": 100,
                        "page": page,
                    },
                    headers=self._headers(user_token),
                )

                response.raise_for_status()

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
    ) -> str:
        app_jwt = generate_github_app_jwt()

        async with httpx.AsyncClient(timeout=30) as client:
            response = await client.post(
                f"{self.api_url}/app/installations/"
                f"{installation_id}/access_tokens",
                headers=self._headers(app_jwt),
                json={
                    "repository_ids": [repository_id],
                    "permissions": {
                        "contents": "read",
                        "metadata": "read",
                    },
                },
            )

            response.raise_for_status()

            return response.json()["token"]