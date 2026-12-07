import hashlib
import hmac
import json
import os
import subprocess
import tempfile
import unittest
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch

import httpx
import numpy as np
from fastapi.testclient import TestClient

from rag_assistant.api.main import app
from rag_assistant.api.services.freshness_service import (
    compute_freshness_state,
    get_repository_freshness,
)
from rag_assistant.api.services.history_service import (
    extract_issue_pr_links,
    sync_repository_history,
    sync_webhook_issue_comment,
    sync_webhook_pr_review_comment,
)
from rag_assistant.api.services.indexing_service import (
    run_incremental_repository_indexing,
    sync_repository_after_push,
)
from rag_assistant.github.github_client import (
    GitHubAPIError,
    GitHubClient,
    GitHubRateLimitError,
)
from rag_assistant.ingestion.doc_chunker import (
    chunk_documentation_files,
    classify_documentation_file,
)
from rag_assistant.ingestion.file_scanner import FileRecord
from rag_assistant.ingestion.repository_scanner import scan_repository_safely
from rag_assistant.ingestion.secret_scanner import (
    contains_secret,
    redact_secrets,
    sanitize_error_message,
)
from rag_assistant.llm.answer_generator import GeneratedAnswer, RAGAnswerGenerator
from rag_assistant.llm.answer_validator import AnswerValidationResult
from rag_assistant.search.hybrid_search import HybridSearchEngine, SearchResult


def _sign_webhook(body: bytes, secret: str) -> str:
    digest = hmac.new(secret.encode("utf-8"), body, hashlib.sha256).hexdigest()
    return f"sha256={digest}"


def _make_fake_connection(cursor_mock):
    conn = MagicMock()
    conn.__enter__ = MagicMock(return_value=conn)
    conn.__exit__ = MagicMock(return_value=False)
    cursor_cm = MagicMock()
    cursor_cm.__enter__ = MagicMock(return_value=cursor_mock)
    cursor_cm.__exit__ = MagicMock(return_value=False)
    conn.cursor.return_value = cursor_cm
    return conn


class TestDocumentationAndSecretExclusion(unittest.TestCase):
    def test_classify_documentation_files(self):
        self.assertEqual(classify_documentation_file("README.md"), "README")
        self.assertEqual(classify_documentation_file("packages/api/readme.rst"), "README")
        self.assertEqual(classify_documentation_file("docs/adr/0001-postgres.md"), "ADR")
        self.assertEqual(classify_documentation_file("architecture/decisions/002.md"), "ADR")
        self.assertEqual(classify_documentation_file("docs/ADR-04-auth.md"), "ADR")
        self.assertEqual(classify_documentation_file("docs/onboarding.md"), "DOCUMENT")
        self.assertIsNone(classify_documentation_file("src/main.py"))

    def test_doc_chunking_excludes_secrets_and_preserves_line_ranges(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            repo_root = Path(tmpdir)
            subprocess.run(["git", "init"], cwd=repo_root, check=True, capture_output=True)
            subprocess.run(
                ["git", "config", "user.email", "test@example.com"],
                cwd=repo_root,
                check=True,
                capture_output=True,
            )
            subprocess.run(
                ["git", "config", "user.name", "Test User"],
                cwd=repo_root,
                check=True,
                capture_output=True,
            )

            (repo_root / "README.md").write_text(
                "# Project Overview\n\nIntro text.\n\n## Setup\n\nRun uvicorn.\n",
                encoding="utf-8",
            )
            (repo_root / "docs" / "adr").mkdir(parents=True)
            (repo_root / "docs" / "adr" / "0001-db.md").write_text(
                "# ADR 0001: Use PostgreSQL\n\nWe use pgvector for hybrid search.\n",
                encoding="utf-8",
            )
            fake_gh_token = "ghp_" + ("A1b2C3d4E5" * 4)
            (repo_root / "docs" / "leaked.md").write_text(
                f"# Secrets\n\ntoken = {fake_gh_token}\n",
                encoding="utf-8",
            )
            (repo_root / ".env").write_text("GEMINI_API_KEY=secret123\n", encoding="utf-8")

            subprocess.run(["git", "add", "."], cwd=repo_root, check=True, capture_output=True)
            subprocess.run(
                ["git", "commit", "-m", "initial commit"],
                cwd=repo_root,
                check=True,
                capture_output=True,
            )

            scan_result = scan_repository_safely(str(repo_root))
            safe_paths = {f.file_path for f in scan_result.safe_files}
            self.assertIn("README.md", safe_paths)
            self.assertIn("docs/adr/0001-db.md", safe_paths)
            self.assertNotIn("docs/leaked.md", safe_paths)
            self.assertNotIn(".env", safe_paths)

            doc_chunks = chunk_documentation_files(str(repo_root), scan_result.safe_files)
            source_types = {c.file_path: c.source_type for c in doc_chunks}
            self.assertEqual(source_types["README.md"], "README")
            self.assertEqual(source_types["docs/adr/0001-db.md"], "ADR")
            self.assertNotIn("docs/leaked.md", source_types)
            for chunk in doc_chunks:
                self.assertGreaterEqual(chunk.start_line, 1)
                self.assertGreaterEqual(chunk.end_line, chunk.start_line)
                self.assertEqual(len(chunk.commit_sha), 40)

    def test_defense_in_depth_doc_chunker_skips_secret_file(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            repo_root = Path(tmpdir)
            fake_key = "AKIA" + "IOSFODNN7EXAMPLE"
            (repo_root / "NOTES.md").write_text(
                f"# Notes\naws_key = {fake_key}\n", encoding="utf-8"
            )
            safe_files = [
                FileRecord(file_path="NOTES.md", extension=".md", language="Markdown", size_bytes=40)
            ]
            chunks = chunk_documentation_files(
                str(repo_root), safe_files, commit_sha="abc1234"
            )
            self.assertEqual(chunks, [])

    def test_history_secret_redaction_and_error_sanitization(self):
        fake_token = "ghp_" + ("X9y8Z7w6V5" * 4)
        fake_url = "https://x-access-token:supersecret@github.com/org/repo.git"
        text = f"Used token {fake_token} and cloned {fake_url}"
        self.assertTrue(contains_secret(text))
        redacted = redact_secrets(text)
        self.assertNotIn(fake_token, redacted)
        self.assertNotIn("supersecret", redacted)
        self.assertIn("[REDACTED_SECRET]", redacted)

        err = sanitize_error_message(RuntimeError(f"Failed for {fake_url} with {fake_token}"))
        self.assertNotIn("supersecret", err)
        self.assertNotIn(fake_token, err)


class TestGitHubClientPaginationAndRateLimits(unittest.IsolatedAsyncioTestCase):
    async def test_pagination_incremental_and_rate_limit_retry(self):
        attempts = {"prs_page1": 0}
        base_url = "https://api.github.com"

        def handler(request: httpx.Request) -> httpx.Response:
            path = request.url.path
            page = request.url.params.get("page", "1")

            if path == "/repos/acme/app/pulls":
                if page == "1":
                    attempts["prs_page1"] += 1
                    if attempts["prs_page1"] == 1:
                        return httpx.Response(
                            429,
                            headers={"Retry-After": "0"},
                            json={"message": "rate limit exceeded"},
                        )
                    return httpx.Response(
                        200,
                        headers={
                            "Link": f'<{base_url}/repos/acme/app/pulls?page=2>; rel="next"'
                        },
                        json=[
                            {
                                "id": 101,
                                "number": 10,
                                "title": "Add hybrid search",
                                "updated_at": "2026-12-05T10:00:00Z",
                            }
                        ],
                    )
                if page == "2":
                    return httpx.Response(
                        200,
                        json=[
                            {
                                "id": 100,
                                "number": 9,
                                "title": "Old PR",
                                "updated_at": "2026-11-01T10:00:00Z",
                            }
                        ],
                    )

            if path == "/repos/acme/app/issues":
                return httpx.Response(
                    200,
                    json=[
                        {"id": 201, "number": 5, "title": "Real issue"},
                        {
                            "id": 101,
                            "number": 10,
                            "title": "PR returned in issues endpoint",
                            "pull_request": {"url": "..."},
                        },
                    ],
                )

            if path == "/repos/acme/app/always-limited":
                return httpx.Response(
                    403,
                    headers={"X-RateLimit-Remaining": "0"},
                    json={"message": "API rate limit exceeded"},
                )

            return httpx.Response(404, json={"message": "Not Found"})

        transport = httpx.MockTransport(handler)
        real_async_client = httpx.AsyncClient

        def mocked_client(*args, **kwargs):
            kwargs["transport"] = transport
            return real_async_client(*args, **kwargs)

        client = GitHubClient(require_oauth=False, max_retries=2, max_retry_wait_seconds=0.0)
        with patch("rag_assistant.github.github_client.httpx.AsyncClient", side_effect=mocked_client):
            prs = await client.list_pull_requests(
                token="fake-token",
                owner="acme",
                repo="app",
                since="2026-12-01T00:00:00Z",
            )
            self.assertEqual(len(prs), 1)
            self.assertEqual(prs[0]["number"], 10)
            self.assertEqual(attempts["prs_page1"], 2)

            issues = await client.list_issues(token="fake-token", owner="acme", repo="app")
            self.assertEqual(len(issues), 1)
            self.assertEqual(issues[0]["number"], 5)

            with self.assertRaises(GitHubRateLimitError):
                await client._paginate(
                    token="fake-token",
                    url=f"{base_url}/repos/acme/app/always-limited",
                )

            with self.assertRaises(GitHubAPIError) as ctx:
                await client.get_repository(token="fake-token", owner="acme", repo="missing")
            self.assertEqual(ctx.exception.status_code, 404)

    async def test_read_only_permission_enforcement(self):
        client = GitHubClient(require_oauth=False)
        with self.assertRaises(ValueError):
            await client.create_installation_token(
                installation_id=1,
                repository_id=2,
                permissions={"contents": "write"},
            )


class TestHistorySyncAndDeduplication(unittest.TestCase):
    def test_extract_issue_pr_links(self):
        links = extract_issue_pr_links("Closes #12, fixes acme/app#15, relates to #20 and #10", 10)
        self.assertEqual(links, [(12, "CLOSES"), (15, "FIXES"), (20, "MENTIONS")])

    def test_sync_repository_history_upserts_and_redacts_secrets(self):
        fake_secret = "ghp_" + ("S3cr3tVal" * 4)
        mock_cursor = MagicMock()
        mock_cursor.fetchone.return_value = {
            "repository_id": "repo-1",
            "default_branch": "main",
            "github_repo_id": 999,
            "installation_id": 888,
            "history_sync_cursor": datetime(2026, 12, 1, tzinfo=timezone.utc),
            "owner": "acme",
            "name": "app",
            "full_name": "acme/app",
            "github_default_branch": "main",
        }
        mock_conn = _make_fake_connection(mock_cursor)

        mock_client = MagicMock(spec=GitHubClient)

        async def _token(**kwargs):
            self.assertEqual(
                kwargs["permissions"],
                {"contents": "read", "metadata": "read", "pull_requests": "read", "issues": "read"},
            )
            return "inst-token"

        async def _branch_sha(**kwargs):
            return "deadbeef" * 5

        async def _prs(**kwargs):
            self.assertIsNotNone(kwargs["since"])
            return [
                {
                    "id": 501,
                    "number": 12,
                    "title": "Fix auth flow",
                    "body": f"Closes #7. Never expose {fake_secret}",
                    "state": "closed",
                    "merged": True,
                    "merged_at": "2026-12-06T12:00:00Z",
                    "closed_at": "2026-12-06T12:00:00Z",
                    "created_at": "2026-12-05T10:00:00Z",
                    "updated_at": "2026-12-06T12:00:00Z",
                    "html_url": "https://github.com/acme/app/pull/12",
                    "merge_commit_sha": "abc1234",
                    "user": {"login": "alice"},
                    "head": {"ref": "feat/auth", "sha": "head123"},
                    "base": {"ref": "main"},
                    "labels": [{"name": "security"}],
                }
            ]

        async def _pr_files(*args):
            return [{"filename": "src/auth.py"}]

        async def _pr_reviews(*args):
            return [
                {
                    "id": 601,
                    "state": "APPROVED",
                    "body": "Looks solid!",
                    "submitted_at": "2026-12-06T11:00:00Z",
                    "html_url": "https://github.com/acme/app/pull/12#pullrequestreview-601",
                    "commit_id": "head123",
                    "user": {"login": "bob"},
                }
            ]

        async def _pr_review_comments(*args):
            return [
                {
                    "id": 701,
                    "path": "src/auth.py",
                    "line": 42,
                    "original_line": 42,
                    "start_line": 40,
                    "side": "RIGHT",
                    "body": "Check null token handling",
                    "created_at": "2026-12-06T10:30:00Z",
                    "updated_at": "2026-12-06T10:30:00Z",
                    "html_url": "https://github.com/acme/app/pull/12#discussion_r701",
                    "commit_id": "head123",
                    "pull_request_review_id": 601,
                    "user": {"login": "bob"},
                }
            ]

        async def _issues(**kwargs):
            return [
                {
                    "id": 801,
                    "number": 7,
                    "title": "Auth token bug",
                    "body": "Token refresh fails",
                    "state": "closed",
                    "labels": [{"name": "bug"}],
                    "user": {"login": "carol"},
                    "created_at": "2026-12-04T09:00:00Z",
                    "updated_at": "2026-12-06T12:00:00Z",
                    "closed_at": "2026-12-06T12:00:00Z",
                    "html_url": "https://github.com/acme/app/issues/7",
                }
            ]

        async def _issue_comments(*args, **kwargs):
            return []

        async def _timeline(*args, **kwargs):
            return [{"event": "cross-referenced", "source": {"issue": {"number": 12}}}]

        mock_client.create_installation_token.side_effect = _token
        mock_client.get_branch_head_sha.side_effect = _branch_sha
        mock_client.list_pull_requests.side_effect = _prs
        mock_client.list_pull_request_files.side_effect = _pr_files
        mock_client.list_pull_request_reviews.side_effect = _pr_reviews
        mock_client.list_pull_request_review_comments.side_effect = _pr_review_comments
        mock_client.list_issues.side_effect = _issues
        mock_client.list_issue_comments.side_effect = _issue_comments
        mock_client.list_issue_timeline.side_effect = _timeline

        with patch("rag_assistant.api.services.history_service.initialize_database"), \
             patch("rag_assistant.api.services.history_service.get_connection", return_value=mock_conn), \
             patch(
                 "rag_assistant.api.services.history_service.generate_embeddings",
                 side_effect=lambda texts: np.ones((len(texts), 384), dtype=np.float32),
             ):
            result = sync_repository_history("repo-1", full_sync=False, github_client=mock_client)

        self.assertEqual(result["sync_status"], "SYNCED")
        self.assertTrue(result["incremental"])
        self.assertEqual(result["counts"]["pull_requests"], 1)
        self.assertEqual(result["counts"]["pr_reviews"], 1)
        self.assertEqual(result["counts"]["review_comments"], 1)
        self.assertEqual(result["counts"]["issues"], 1)
        self.assertEqual(result["total_upserted"], 4)

        # Verify ON CONFLICT upsert SQL was executed and no secret leaked into rows
        upsert_calls = [
            call for call in mock_cursor.executemany.call_args_list
            if "INSERT INTO history_items" in call.args[0]
        ]
        self.assertEqual(len(upsert_calls), 1)
        self.assertIn("ON CONFLICT (repository_id, source_type, external_id)", upsert_calls[0].args[0])
        inserted_rows = upsert_calls[0].args[1]
        for row in inserted_rows:
            serialized_row = " ".join(str(x) for x in row if isinstance(x, str))
            self.assertNotIn(fake_secret, serialized_row)


class TestRepositoryScopedHybridSearch(unittest.TestCase):
    def test_search_includes_history_and_isolates_repository(self):
        mock_cursor = MagicMock()
        mock_cursor.fetchone.return_value = {"?column?": 1}

        def execute_side_effect(sql, params=()):
            if "FROM repositories" in sql:
                mock_cursor.fetchall.return_value = []
            elif "FROM symbols s" in sql:
                mock_cursor.fetchall.return_value = []
            elif "FROM code_chunks" in sql:
                mock_cursor.fetchall.return_value = [
                    {
                        "chunk_id": "repo-a:c1",
                        "repository_id": "repo-a",
                        "file_path": "src/auth.py",
                        "language": "Python",
                        "chunk_type": "function",
                        "symbol_name": "verify_token",
                        "start_line": 10,
                        "end_line": 25,
                        "commit_sha": "aaa111",
                        "content": "def verify_token(): pass",
                    }
                ]
            elif "FROM history_items" in sql:
                # Confirm repository_id parameter is strictly 'repo-a'
                self.assertIn("repo-a", params)
                self.assertNotIn("repo-b", params)
                mock_cursor.fetchall.return_value = [
                    {
                        "history_id": 42,
                        "repository_id": "repo-a",
                        "source_type": "PULL_REQUEST",
                        "external_id": "pr:501",
                        "title": "Fix auth flow",
                        "body": "PR #12 fixed verify_token edge case.",
                        "source_url": "https://github.com/acme/app/pull/12",
                        "commit_sha": "abc1234",
                        "author": "alice",
                        "state": "merged",
                        "item_number": 12,
                        "file_path": None,
                        "start_line": 1,
                        "end_line": 1,
                        "metadata": {"number": 12, "merged": True},
                    }
                ]

        mock_cursor.execute.side_effect = execute_side_effect
        mock_conn = _make_fake_connection(mock_cursor)

        with patch("rag_assistant.search.hybrid_search.initialize_database"), \
             patch("rag_assistant.search.hybrid_search.get_connection", return_value=mock_conn), \
             patch(
                 "rag_assistant.search.hybrid_search.generate_query_embedding",
                 return_value=np.ones(384, dtype=np.float32),
             ):
            engine = HybridSearchEngine(database_url="postgresql://mock")
            results = engine.search(query="verify_token #12", repository_id="repo-a", top_k=5)

        self.assertEqual(len(results), 2)
        for item in results:
            self.assertEqual(item.repository_id, "repo-a")

        history_results = [r for r in results if r.source_type == "PULL_REQUEST"]
        self.assertEqual(len(history_results), 1)
        self.assertEqual(history_results[0].source_url, "https://github.com/acme/app/pull/12")
        self.assertEqual(history_results[0].author, "alice")
        self.assertEqual(history_results[0].title, "Fix auth flow")


class TestFreshnessAndWebhooksAPI(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)

    def test_freshness_state_transitions(self):
        self.assertEqual(
            compute_freshness_state(
                {"repository_id": "r1", "status": "INDEXED", "indexed_commit_sha": "aaa", "latest_default_branch_commit_sha": "aaa"}
            )["freshness_status"],
            "UP_TO_DATE",
        )
        behind = compute_freshness_state(
            {"repository_id": "r1", "status": "INDEXED", "indexed_commit_sha": "aaa1111", "latest_default_branch_commit_sha": "bbb2222"}
        )
        self.assertEqual(behind["freshness_status"], "BEHIND")
        self.assertTrue(behind["is_stale"])
        self.assertIn("aaa1111", behind["stale_reason"])

        self.assertEqual(
            compute_freshness_state(
                {"repository_id": "r1", "status": "INDEXING", "indexed_commit_sha": "aaa"}
            )["freshness_status"],
            "INDEXING",
        )
        self.assertEqual(
            compute_freshness_state(
                {"repository_id": "r1", "status": "INDEXED", "sync_status": "FAILED", "indexed_commit_sha": "aaa", "last_sync_error": "boom"}
            )["freshness_status"],
            "FAILED",
        )

    def test_webhook_signature_validation_and_events(self):
        secret = "test-webhook-secret-123"
        push_payload = {
            "ref": "refs/heads/main",
            "after": "newsha999999",
            "repository": {"id": 12345, "full_name": "acme/app"},
        }
        raw_body = json.dumps(push_payload).encode("utf-8")

        # 1. Invalid signature -> 401
        with patch.dict(os.environ, {"GITHUB_WEBHOOK_SECRET": secret}):
            resp = self.client.post(
                "/api/v1/github/webhooks",
                content=raw_body,
                headers={
                    "X-GitHub-Event": "push",
                    "X-GitHub-Delivery": "deliv-1",
                    "X-Hub-Signature-256": "sha256=invalid",
                },
            )
            self.assertEqual(resp.status_code, 401)

        # 2. Valid signature on onboarded repo -> 202 + background sync scheduled
        mock_cursor = MagicMock()
        mock_cursor.fetchone.side_effect = [
            {"repository_id": "repo-uuid-1", "default_branch": "main"},
            {"delivery_id": "deliv-1"},
        ]
        mock_conn = _make_fake_connection(mock_cursor)

        with patch.dict(os.environ, {"GITHUB_WEBHOOK_SECRET": secret}), \
             patch("rag_assistant.api.routers.github.get_db_connection", return_value=mock_conn), \
             patch("rag_assistant.api.routers.github.sync_repository_after_push") as mock_push_sync, \
             patch("rag_assistant.api.routers.github._mark_webhook_delivery_status"):
            resp = self.client.post(
                "/api/v1/github/webhooks",
                content=raw_body,
                headers={
                    "X-GitHub-Event": "push",
                    "X-GitHub-Delivery": "deliv-1",
                    "X-Hub-Signature-256": _sign_webhook(raw_body, secret),
                },
            )
            self.assertEqual(resp.status_code, 202)
            self.assertEqual(resp.json()["status"], "accepted")
            mock_push_sync.assert_called_once_with(repository_id="repo-uuid-1")

        # 3. Duplicate delivery -> returns duplicate without triggering sync
        dup_cursor = MagicMock()
        dup_cursor.fetchone.side_effect = [
            {"repository_id": "repo-uuid-1", "default_branch": "main"},
            None,
        ]
        dup_conn = _make_fake_connection(dup_cursor)
        with patch.dict(os.environ, {"GITHUB_WEBHOOK_SECRET": secret}), \
             patch("rag_assistant.api.routers.github.get_db_connection", return_value=dup_conn), \
             patch("rag_assistant.api.routers.github.sync_repository_after_push") as mock_push_sync:
            resp = self.client.post(
                "/api/v1/github/webhooks",
                content=raw_body,
                headers={
                    "X-GitHub-Event": "push",
                    "X-GitHub-Delivery": "deliv-1",
                    "X-Hub-Signature-256": _sign_webhook(raw_body, secret),
                },
            )
            self.assertEqual(resp.status_code, 202)
            self.assertEqual(resp.json()["status"], "duplicate")
            mock_push_sync.assert_not_called()

        # 4. Merged PR into default branch triggers PR history sync AND repo sync
        pr_payload = {
            "action": "closed",
            "pull_request": {
                "id": 777,
                "number": 22,
                "merged": True,
                "merge_commit_sha": "mergedsha111",
                "base": {"ref": "main"},
                "head": {"ref": "feat/x"},
            },
            "repository": {"id": 12345},
        }
        pr_body = json.dumps(pr_payload).encode("utf-8")
        pr_cursor = MagicMock()
        pr_cursor.fetchone.side_effect = [
            {"repository_id": "repo-uuid-1", "default_branch": "main"},
            {"delivery_id": "deliv-pr-1"},
        ]
        pr_conn = _make_fake_connection(pr_cursor)
        with patch.dict(os.environ, {"GITHUB_WEBHOOK_SECRET": secret}), \
             patch("rag_assistant.api.routers.github.get_db_connection", return_value=pr_conn), \
             patch("rag_assistant.api.routers.github.sync_webhook_pull_request") as mock_pr_sync, \
             patch("rag_assistant.api.routers.github.sync_repository_after_push") as mock_push_sync, \
             patch("rag_assistant.api.routers.github._mark_webhook_delivery_status"):
            resp = self.client.post(
                "/api/v1/github/webhooks",
                content=pr_body,
                headers={
                    "X-GitHub-Event": "pull_request",
                    "X-GitHub-Delivery": "deliv-pr-1",
                    "X-Hub-Signature-256": _sign_webhook(pr_body, secret),
                },
            )
            self.assertEqual(resp.status_code, 202)
            mock_pr_sync.assert_called_once()
            mock_push_sync.assert_called_once_with(repository_id="repo-uuid-1")

        # 5. Unrelated repository -> ignored
        unrelated_cursor = MagicMock()
        unrelated_cursor.fetchone.return_value = None
        unrelated_conn = _make_fake_connection(unrelated_cursor)
        with patch.dict(os.environ, {"GITHUB_WEBHOOK_SECRET": secret}), \
             patch("rag_assistant.api.routers.github.get_db_connection", return_value=unrelated_conn):
            resp = self.client.post(
                "/api/v1/github/webhooks",
                content=raw_body,
                headers={
                    "X-GitHub-Event": "push",
                    "X-GitHub-Delivery": "deliv-unrelated",
                    "X-Hub-Signature-256": _sign_webhook(raw_body, secret),
                },
            )
            self.assertEqual(resp.status_code, 202)
            self.assertEqual(resp.json()["status"], "ignored")

    def test_search_and_ask_expose_stale_warning_and_history_sources(self):
        search_results = [
            SearchResult(
                chunk_id="history:42",
                repository_id="repo-1",
                file_path="https://github.com/acme/app/pull/12",
                language="GitHub",
                chunk_type="pull_request",
                symbol_name="Fix auth flow",
                start_line=1,
                end_line=1,
                commit_sha="abc1234",
                content="PR #12 fixed auth token check.",
                score=0.03,
                matched_by=["history_keyword"],
                source_type="PULL_REQUEST",
                source_url="https://github.com/acme/app/pull/12",
                title="Fix auth flow",
                author="alice",
            )
        ]
        stale_freshness = {
            "repository_id": "repo-1",
            "default_branch": "main",
            "status": "INDEXED",
            "indexed_commit_sha": "abc1234",
            "latest_default_branch_commit_sha": "def5678",
            "last_indexed_at": "2026-12-06T00:00:00+00:00",
            "last_history_synced_at": "2026-12-06T00:00:00+00:00",
            "sync_status": "SYNCED",
            "last_sync_error": None,
            "freshness_status": "BEHIND",
            "is_stale": True,
            "stale_reason": "Index is behind default branch (indexed abc1234, latest def5678).",
        }

        with patch("rag_assistant.api.routers.search.search_code", return_value=search_results), \
             patch("rag_assistant.api.routers.search.get_repository_freshness", return_value=stale_freshness):
            search_resp = self.client.post(
                "/api/v1/search",
                json={"repository_id": "repo-1", "query": "auth flow", "top_k": 5},
            )
        self.assertEqual(search_resp.status_code, 200)
        s_data = search_resp.json()
        self.assertTrue(s_data["is_stale"])
        self.assertEqual(s_data["freshness_status"], "BEHIND")
        self.assertIn("behind default branch", s_data["stale_warning"])
        self.assertEqual(s_data["results"][0]["source_type"], "PULL_REQUEST")
        self.assertEqual(s_data["results"][0]["source_url"], "https://github.com/acme/app/pull/12")

        generated = GeneratedAnswer(
            question="Why was auth changed?",
            answer="Auth was updated in PR #12 [S1].",
            sources=[
                {
                    "source_id": "S1",
                    "file_path": "https://github.com/acme/app/pull/12",
                    "start_line": 1,
                    "end_line": 1,
                    "commit_sha": "abc1234",
                    "symbol_name": "Fix auth flow",
                    "source_type": "PULL_REQUEST",
                    "source_url": "https://github.com/acme/app/pull/12",
                    "title": "Fix auth flow",
                    "author": "alice",
                }
            ],
            validation=AnswerValidationResult(
                is_valid=True,
                citation_count=1,
                valid_source_ids=["S1"],
                invalid_source_ids=[],
                errors=[],
            ),
        )

        with patch("rag_assistant.api.routers.ask.ask_codebase", return_value=generated), \
             patch("rag_assistant.api.routers.ask.get_repository_freshness", return_value=stale_freshness):
            ask_resp = self.client.post(
                "/api/v1/ask",
                json={"repository_id": "repo-1", "question": "Why was auth changed?", "top_k": 5},
            )
        self.assertEqual(ask_resp.status_code, 200)
        a_data = ask_resp.json()
        self.assertTrue(a_data["is_stale"])
        self.assertEqual(a_data["citation_validation"], "passed")
        self.assertEqual(a_data["sources"][0]["source_type"], "PULL_REQUEST")
        self.assertEqual(a_data["sources"][0]["source_url"], "https://github.com/acme/app/pull/12")

    def test_step14_github_routes_remain_compatible(self):
        with patch.dict(
            os.environ,
            {
                "GITHUB_CLIENT_ID": "test-client-id",
                "GITHUB_CALLBACK_URL": "http://localhost:8000/api/v1/github/callback",
            },
        ):
            connect_resp = self.client.get("/api/v1/github/connect", follow_redirects=False)
            self.assertEqual(connect_resp.status_code, 302)
            self.assertIn("github.com/login/oauth/authorize", connect_resp.headers["location"])

        mock_cursor = MagicMock()
        mock_cursor.fetchall.return_value = [
            {
                "github_repo_id": 123,
                "installation_id": 456,
                "owner": "acme",
                "name": "app",
                "full_name": "acme/app",
                "default_branch": "main",
                "is_private": True,
                "html_url": "https://github.com/acme/app",
            }
        ]
        mock_conn = _make_fake_connection(mock_cursor)
        with patch("rag_assistant.api.routers.github.get_db_connection", return_value=mock_conn):
            list_resp = self.client.get("/api/v1/github/repositories")
        self.assertEqual(list_resp.status_code, 200)
        self.assertEqual(list_resp.json()["total"], 1)

    def test_repository_status_refresh_endpoint(self):
        refreshed = {
            "repository_id": "repo-1",
            "default_branch": "main",
            "status": "INDEXED",
            "indexed_commit_sha": "abc1234",
            "latest_default_branch_commit_sha": "def5678",
            "last_indexed_at": "2026-12-06T00:00:00+00:00",
            "last_history_synced_at": "2026-12-06T00:00:00+00:00",
            "sync_status": "SYNCED",
            "last_sync_error": None,
            "freshness_status": "BEHIND",
            "is_stale": True,
            "stale_reason": "Index is behind default branch (indexed abc1234, latest def5678).",
        }
        with patch("rag_assistant.api.routers.repositories.get_repository_freshness", return_value=refreshed) as mock_fresh:
            resp = self.client.get("/api/v1/repositories/repo-1/status?refresh=true")
        self.assertEqual(resp.status_code, 200)
        mock_fresh.assert_called_once()
        self.assertTrue(resp.json()["is_stale"])
        self.assertEqual(resp.json()["freshness_status"], "BEHIND")


if __name__ == "__main__":
    unittest.main()
