import asyncio
from datetime import datetime, timezone
import json
import logging
import re
from typing import Any

import numpy as np
from pgvector import Vector

from rag_assistant.database.connection import get_connection
from rag_assistant.database.schema import initialize_database
from rag_assistant.github.github_client import GitHubClient
from rag_assistant.ingestion.secret_scanner import (
    redact_secrets,
    sanitize_error_message,
)
from rag_assistant.search.embedding_provider import generate_embeddings

logger = logging.getLogger(__name__)

_CLOSING_LINK_PATTERN = re.compile(
    r"(?i)\b(close[sd]?|fix(?:e[sd])?|resolve[sd]?|refs?|references?)\s+"
    r"(?:[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)?#(\d+)\b"
)
_MENTION_LINK_PATTERN = re.compile(r"(?<![A-Za-z0-9_/])#(\d+)\b")

_READ_ONLY_HISTORY_PERMISSIONS = {
    "contents": "read",
    "metadata": "read",
    "pull_requests": "read",
    "issues": "read",
}


def _normalize_link_type(keyword: str) -> str:
    lowered = keyword.lower()
    if lowered.startswith("close"):
        return "CLOSES"
    if lowered.startswith("fix"):
        return "FIXES"
    if lowered.startswith("resolve"):
        return "RESOLVES"
    return "REFERENCES"


def extract_issue_pr_links(
    text: str | None,
    source_number: int,
) -> list[tuple[int, str]]:
    """
    Extract linked issue/PR numbers and link types from GitHub text.
    """
    if not text:
        return []

    links: dict[int, str] = {}
    for keyword, num_str in _CLOSING_LINK_PATTERN.findall(text):
        target_num = int(num_str)
        if target_num != source_number:
            links[target_num] = _normalize_link_type(keyword)

    for num_str in _MENTION_LINK_PATTERN.findall(text):
        target_num = int(num_str)
        if target_num != source_number and target_num not in links:
            links[target_num] = "MENTIONS"

    return sorted(links.items(), key=lambda pair: pair[0])


def _format_pull_request_item(
    pr: dict[str, Any],
    file_paths: list[str],
    linked_issues: list[dict[str, Any]],
) -> dict[str, Any]:
    number = pr["number"]
    raw_title = pr.get("title") or f"Pull Request #{number}"
    title = redact_secrets(raw_title)
    description = redact_secrets(pr.get("body") or "")
    author = (pr.get("user") or {}).get("login")
    merged = bool(pr.get("merged") or pr.get("merged_at"))
    state = "merged" if merged else (pr.get("state") or "open")
    head_branch = (pr.get("head") or {}).get("ref")
    base_branch = (pr.get("base") or {}).get("ref")
    labels = [
        lbl.get("name")
        for lbl in (pr.get("labels") or [])
        if isinstance(lbl, dict) and lbl.get("name")
    ]
    created_at = pr.get("created_at")
    updated_at = pr.get("updated_at")
    merged_at = pr.get("merged_at")
    closed_at = pr.get("closed_at")

    body_lines = [
        f"Pull Request #{number}: {title}",
        f"State: {state} (merged={merged})",
        f"Author: {author or 'unknown'}",
        f"Branch: {head_branch or 'unknown'} -> {base_branch or 'unknown'}",
        f"Created: {created_at or 'unknown'} | Updated: {updated_at or 'unknown'}",
    ]
    if merged_at:
        body_lines.append(f"Merged at: {merged_at}")
    if labels:
        body_lines.append(f"Labels: {', '.join(labels)}")
    if linked_issues:
        refs = ", ".join(f"#{item['number']} ({item['link_type']})" for item in linked_issues)
        body_lines.append(f"Linked items: {refs}")
    if file_paths:
        body_lines.append(f"Changed files: {', '.join(file_paths[:50])}")
    if description:
        body_lines.append("")
        body_lines.append(description)

    return {
        "source_type": "PULL_REQUEST",
        "external_id": f"pr:{pr['id']}",
        "title": title,
        "body": "\n".join(body_lines),
        "source_url": pr.get("html_url"),
        "commit_sha": pr.get("merge_commit_sha") or (pr.get("head") or {}).get("sha"),
        "author": author,
        "state": state,
        "item_number": number,
        "parent_external_id": None,
        "file_path": None,
        "start_line": 1,
        "end_line": 1,
        "linked_file_paths": file_paths,
        "source_created_at": created_at,
        "source_updated_at": updated_at,
        "metadata": {
            "github_id": pr["id"],
            "number": number,
            "state": pr.get("state"),
            "merged": merged,
            "merged_at": merged_at,
            "closed_at": closed_at,
            "head_branch": head_branch,
            "base_branch": base_branch,
            "labels": labels,
            "linked_items": linked_issues,
        },
    }


def _format_pr_review_item(
    pr: dict[str, Any],
    review: dict[str, Any],
) -> dict[str, Any] | None:
    review_state = review.get("state") or "COMMENTED"
    review_body = redact_secrets(review.get("body") or "").strip()

    if not review_body and review_state == "COMMENTED":
        return None

    number = pr["number"]
    reviewer = (review.get("user") or {}).get("login")
    submitted_at = review.get("submitted_at")
    title = f"Review on PR #{number} ({review_state})"

    lines = [
        f"Pull Request #{number} Review ({review_state})",
        f"Reviewer: {reviewer or 'unknown'}",
        f"Submitted: {submitted_at or 'unknown'}",
    ]
    if review_body:
        lines.append("")
        lines.append(review_body)

    return {
        "source_type": "PR_REVIEW",
        "external_id": f"review:{review['id']}",
        "title": title,
        "body": "\n".join(lines),
        "source_url": review.get("html_url") or pr.get("html_url"),
        "commit_sha": review.get("commit_id"),
        "author": reviewer,
        "state": review_state,
        "item_number": number,
        "parent_external_id": f"pr:{pr['id']}",
        "file_path": None,
        "start_line": 1,
        "end_line": 1,
        "linked_file_paths": [],
        "source_created_at": submitted_at,
        "source_updated_at": submitted_at,
        "metadata": {
            "github_id": review["id"],
            "pr_number": number,
            "review_state": review_state,
            "submitted_at": submitted_at,
        },
    }


def _format_pr_review_comment_item(
    pr: dict[str, Any],
    comment: dict[str, Any],
) -> dict[str, Any]:
    number = pr["number"]
    file_path = comment.get("path")
    line = comment.get("line") or comment.get("original_line")
    start_line = comment.get("start_line") or line or 1
    end_line = line or start_line
    author = (comment.get("user") or {}).get("login")
    comment_body = redact_secrets(comment.get("body") or "")
    title = f"Review comment on PR #{number} ({file_path or 'unknown file'})"

    lines = [
        f"PR #{number} Review Comment on {file_path or 'unknown file'}",
        f"Author: {author or 'unknown'} | Line: {line or 'N/A'}",
        "",
        comment_body,
    ]

    return {
        "source_type": "REVIEW_COMMENT",
        "external_id": f"review_comment:{comment['id']}",
        "title": title,
        "body": "\n".join(lines),
        "source_url": comment.get("html_url") or pr.get("html_url"),
        "commit_sha": comment.get("commit_id"),
        "author": author,
        "state": None,
        "item_number": number,
        "parent_external_id": f"pr:{pr['id']}",
        "file_path": file_path,
        "start_line": start_line,
        "end_line": end_line,
        "linked_file_paths": [file_path] if file_path else [],
        "source_created_at": comment.get("created_at"),
        "source_updated_at": comment.get("updated_at"),
        "metadata": {
            "github_id": comment["id"],
            "pr_number": number,
            "path": file_path,
            "line": comment.get("line"),
            "original_line": comment.get("original_line"),
            "start_line": comment.get("start_line"),
            "side": comment.get("side"),
            "pull_request_review_id": comment.get("pull_request_review_id"),
        },
    }


def _format_issue_item(
    issue: dict[str, Any],
    linked_items: list[dict[str, Any]],
) -> dict[str, Any]:
    number = issue["number"]
    title = redact_secrets(issue.get("title") or f"Issue #{number}")
    description = redact_secrets(issue.get("body") or "")
    author = (issue.get("user") or {}).get("login")
    state = issue.get("state") or "open"
    labels = [
        lbl.get("name")
        for lbl in (issue.get("labels") or [])
        if isinstance(lbl, dict) and lbl.get("name")
    ]
    created_at = issue.get("created_at")
    updated_at = issue.get("updated_at")
    closed_at = issue.get("closed_at")

    lines = [
        f"Issue #{number}: {title}",
        f"State: {state}",
        f"Author: {author or 'unknown'}",
        f"Created: {created_at or 'unknown'} | Updated: {updated_at or 'unknown'}",
    ]
    if labels:
        lines.append(f"Labels: {', '.join(labels)}")
    if linked_items:
        refs = ", ".join(f"#{item['number']} ({item['link_type']})" for item in linked_items)
        lines.append(f"Linked items: {refs}")
    if description:
        lines.append("")
        lines.append(description)

    return {
        "source_type": "ISSUE",
        "external_id": f"issue:{issue['id']}",
        "title": title,
        "body": "\n".join(lines),
        "source_url": issue.get("html_url"),
        "commit_sha": None,
        "author": author,
        "state": state,
        "item_number": number,
        "parent_external_id": None,
        "file_path": None,
        "start_line": 1,
        "end_line": 1,
        "linked_file_paths": [],
        "source_created_at": created_at,
        "source_updated_at": updated_at,
        "metadata": {
            "github_id": issue["id"],
            "number": number,
            "state": state,
            "closed_at": closed_at,
            "labels": labels,
            "linked_items": linked_items,
        },
    }


def _format_issue_comment_item(
    issue_or_pr: dict[str, Any],
    comment: dict[str, Any],
    is_pull_request: bool,
) -> dict[str, Any]:
    number = issue_or_pr["number"]
    parent_prefix = "pr" if is_pull_request else "issue"
    author = (comment.get("user") or {}).get("login")
    comment_body = redact_secrets(comment.get("body") or "")
    title = f"Comment on {'PR' if is_pull_request else 'Issue'} #{number}"

    lines = [
        f"{'PR' if is_pull_request else 'Issue'} #{number} Comment",
        f"Author: {author or 'unknown'}",
        "",
        comment_body,
    ]

    return {
        "source_type": "ISSUE_COMMENT",
        "external_id": f"issue_comment:{comment['id']}",
        "title": title,
        "body": "\n".join(lines),
        "source_url": comment.get("html_url") or issue_or_pr.get("html_url"),
        "commit_sha": None,
        "author": author,
        "state": None,
        "item_number": number,
        "parent_external_id": f"{parent_prefix}:{issue_or_pr['id']}",
        "file_path": None,
        "start_line": 1,
        "end_line": 1,
        "linked_file_paths": [],
        "source_created_at": comment.get("created_at"),
        "source_updated_at": comment.get("updated_at"),
        "metadata": {
            "github_id": comment["id"],
            "number": number,
            "is_pull_request": is_pull_request,
        },
    }


def _upsert_history_records(
    repository_id: str,
    records: list[dict[str, Any]],
    links: list[tuple[str, int, str, int, str]],
    database_url: str | None = None,
) -> int:
    if not records and not links:
        return 0

    initialize_database(database_url)

    embeddings: list[Vector] = []
    if records:
        texts = [
            f"{record.get('title') or ''}\n{record.get('body') or ''}".strip() or "GitHub item"
            for record in records
        ]
        vectors = generate_embeddings(texts)
        embeddings = [
            Vector(np.asarray(vec, dtype=np.float32))
            for vec in vectors
        ]

    with get_connection(database_url=database_url) as connection:
        with connection.cursor() as cursor:
            if records:
                rows = [
                    (
                        repository_id,
                        record["source_type"],
                        record["external_id"],
                        record.get("title"),
                        record.get("body"),
                        record.get("source_url"),
                        record.get("commit_sha"),
                        record.get("author"),
                        record.get("state"),
                        record.get("item_number"),
                        record.get("parent_external_id"),
                        record.get("file_path"),
                        record.get("start_line"),
                        record.get("end_line"),
                        json.dumps(record.get("metadata") or {}),
                        record.get("linked_file_paths") or [],
                        embedding,
                        record.get("source_created_at"),
                        record.get("source_updated_at"),
                    )
                    for record, embedding in zip(records, embeddings)
                ]

                cursor.executemany(
                    """
                    INSERT INTO history_items (
                        repository_id,
                        source_type,
                        external_id,
                        title,
                        body,
                        source_url,
                        commit_sha,
                        author,
                        state,
                        item_number,
                        parent_external_id,
                        file_path,
                        start_line,
                        end_line,
                        metadata,
                        linked_file_paths,
                        embedding,
                        source_created_at,
                        source_updated_at,
                        updated_at
                    )
                    VALUES (
                        %s, %s, %s, %s, %s, %s, %s, %s, %s, %s,
                        %s, %s, %s, %s, %s::jsonb, %s, %s, %s, %s,
                        CURRENT_TIMESTAMP
                    )
                    ON CONFLICT (repository_id, source_type, external_id)
                    WHERE external_id IS NOT NULL
                    DO UPDATE SET
                        title = EXCLUDED.title,
                        body = EXCLUDED.body,
                        source_url = EXCLUDED.source_url,
                        commit_sha = EXCLUDED.commit_sha,
                        author = EXCLUDED.author,
                        state = EXCLUDED.state,
                        item_number = EXCLUDED.item_number,
                        parent_external_id = EXCLUDED.parent_external_id,
                        file_path = EXCLUDED.file_path,
                        start_line = EXCLUDED.start_line,
                        end_line = EXCLUDED.end_line,
                        metadata = EXCLUDED.metadata,
                        linked_file_paths = EXCLUDED.linked_file_paths,
                        embedding = EXCLUDED.embedding,
                        source_created_at = EXCLUDED.source_created_at,
                        source_updated_at = EXCLUDED.source_updated_at,
                        updated_at = CURRENT_TIMESTAMP
                    """,
                    rows,
                )

            if links:
                link_rows = [
                    (
                        repository_id,
                        source_type,
                        source_num,
                        target_type,
                        target_num,
                        link_type,
                    )
                    for source_type, source_num, target_type, target_num, link_type in links
                ]
                cursor.executemany(
                    """
                    INSERT INTO github_item_links (
                        repository_id,
                        source_type,
                        source_number,
                        target_type,
                        target_number,
                        link_type
                    )
                    VALUES (%s, %s, %s, %s, %s, %s)
                    ON CONFLICT (
                        repository_id,
                        source_type,
                        source_number,
                        target_type,
                        target_number,
                        link_type
                    )
                    DO NOTHING
                    """,
                    link_rows,
                )

        connection.commit()

    return len(records)


def delete_history_item(
    repository_id: str,
    source_type: str,
    external_id: str,
    database_url: str | None = None,
) -> int:
    """
    Delete a repository-scoped history item when deleted on GitHub.
    """
    with get_connection(database_url=database_url, register_vector_type=False) as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                """
                DELETE FROM history_items
                WHERE repository_id = %s
                  AND source_type = %s
                  AND external_id = %s
                """,
                (repository_id, source_type, external_id),
            )
            deleted = cursor.rowcount
        connection.commit()
    return deleted


def _load_github_repo_context(
    repository_id: str,
    database_url: str | None = None,
) -> dict[str, Any]:
    with get_connection(database_url=database_url, register_vector_type=False) as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                """
                SELECT
                    r.repository_id,
                    r.default_branch,
                    r.github_repo_id,
                    r.installation_id,
                    r.history_sync_cursor,
                    g.owner,
                    g.name,
                    g.full_name,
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

    if not row.get("github_repo_id") or not row.get("installation_id"):
        raise ValueError("Repository is not linked to a GitHub App installation.")

    if not row.get("owner") or not row.get("name"):
        raise ValueError(
            "Repository is not present in the GitHub App accessible repositories list."
        )

    return row


async def _fetch_pr_bundle(
    client: GitHubClient,
    token: str,
    owner: str,
    repo_name: str,
    pr: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[tuple[str, int, str, int, str]]]:
    pr_number = pr["number"]
    files_data = await client.list_pull_request_files(token, owner, repo_name, pr_number)
    file_paths = [
        item["filename"].replace("\\", "/")
        for item in files_data
        if isinstance(item, dict) and item.get("filename")
    ]

    reviews = await client.list_pull_request_reviews(token, owner, repo_name, pr_number)
    review_comments = await client.list_pull_request_review_comments(
        token, owner, repo_name, pr_number
    )
    issue_comments = await client.list_issue_comments(
        token, owner, repo_name, issue_number=pr_number
    )

    combined_link_text = "\n".join(
        [pr.get("title") or "", pr.get("body") or ""]
        + [c.get("body") or "" for c in issue_comments]
    )
    extracted = extract_issue_pr_links(combined_link_text, pr_number)
    linked_metadata = [{"number": num, "link_type": ltype} for num, ltype in extracted]
    links = [
        ("PULL_REQUEST", pr_number, "ISSUE", num, ltype)
        for num, ltype in extracted
    ]

    records: list[dict[str, Any]] = [
        _format_pull_request_item(pr, file_paths, linked_metadata)
    ]

    for review in reviews:
        formatted_review = _format_pr_review_item(pr, review)
        if formatted_review:
            records.append(formatted_review)

    for comment in review_comments:
        records.append(_format_pr_review_comment_item(pr, comment))

    for comment in issue_comments:
        records.append(
            _format_issue_comment_item(pr, comment, is_pull_request=True)
        )

    return records, links


def sync_repository_history(
    repository_id: str,
    full_sync: bool = False,
    github_client: GitHubClient | None = None,
    database_url: str | None = None,
) -> dict[str, Any]:
    """
    Synchronize GitHub pull requests, reviews, review comments, issues,
    and linked relationships for a single onboarded repository.
    """
    initialize_database(database_url)
    context = _load_github_repo_context(repository_id, database_url=database_url)

    owner = context["owner"]
    repo_name = context["name"]
    github_repo_id = int(context["github_repo_id"])
    installation_id = int(context["installation_id"])
    default_branch = (
        context.get("default_branch")
        or context.get("github_default_branch")
        or "main"
    )
    cursor_dt = None if full_sync else context.get("history_sync_cursor")
    since_iso = cursor_dt.isoformat() if hasattr(cursor_dt, "isoformat") else cursor_dt

    with get_connection(database_url=database_url, register_vector_type=False) as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                """
                UPDATE repositories
                SET sync_status = 'SYNCING',
                    last_sync_error = NULL
                WHERE repository_id = %s
                """,
                (repository_id,),
            )
        connection.commit()

    client = github_client or GitHubClient(require_oauth=False)

    try:
        async def _collect() -> tuple[
            str | None,
            list[dict[str, Any]],
            list[tuple[str, int, str, int, str]],
            dict[str, int],
        ]:
            token = await client.create_installation_token(
                installation_id=installation_id,
                repository_id=github_repo_id,
                permissions=_READ_ONLY_HISTORY_PERMISSIONS,
            )

            latest_sha = await client.get_branch_head_sha(
                token=token,
                owner=owner,
                repo=repo_name,
                branch=default_branch,
            )

            prs = await client.list_pull_requests(
                token=token,
                owner=owner,
                repo=repo_name,
                state="all",
                since=since_iso,
            )
            issues = await client.list_issues(
                token=token,
                owner=owner,
                repo=repo_name,
                state="all",
                since=since_iso,
            )

            all_records: list[dict[str, Any]] = []
            all_links: list[tuple[str, int, str, int, str]] = []
            counts = {
                "pull_requests": 0,
                "pr_reviews": 0,
                "review_comments": 0,
                "issues": 0,
                "issue_comments": 0,
            }

            for pr in prs:
                pr_records, pr_links = await _fetch_pr_bundle(
                    client, token, owner, repo_name, pr
                )
                all_records.extend(pr_records)
                all_links.extend(pr_links)
                for rec in pr_records:
                    if rec["source_type"] == "PULL_REQUEST":
                        counts["pull_requests"] += 1
                    elif rec["source_type"] == "PR_REVIEW":
                        counts["pr_reviews"] += 1
                    elif rec["source_type"] == "REVIEW_COMMENT":
                        counts["review_comments"] += 1
                    elif rec["source_type"] == "ISSUE_COMMENT":
                        counts["issue_comments"] += 1

            for issue in issues:
                issue_number = issue["number"]
                issue_comments = await client.list_issue_comments(
                    token, owner, repo_name, issue_number=issue_number
                )
                timeline = await client.list_issue_timeline(
                    token, owner, repo_name, issue_number=issue_number
                )

                combined_text = "\n".join(
                    [issue.get("title") or "", issue.get("body") or ""]
                    + [c.get("body") or "" for c in issue_comments]
                )
                extracted = extract_issue_pr_links(combined_text, issue_number)
                linked_map: dict[int, str] = dict(extracted)

                for event in timeline:
                    if event.get("event") == "cross-referenced":
                        src_issue = (event.get("source") or {}).get("issue") or {}
                        src_num = src_issue.get("number")
                        if src_num and src_num != issue_number:
                            linked_map.setdefault(int(src_num), "CROSS_REFERENCED")

                linked_metadata = [
                    {"number": num, "link_type": ltype}
                    for num, ltype in sorted(linked_map.items())
                ]
                for num, ltype in linked_map.items():
                    all_links.append(("ISSUE", issue_number, "PULL_REQUEST", num, ltype))

                all_records.append(_format_issue_item(issue, linked_metadata))
                counts["issues"] += 1

                for comment in issue_comments:
                    all_records.append(
                        _format_issue_comment_item(issue, comment, is_pull_request=False)
                    )
                    counts["issue_comments"] += 1

            return latest_sha, all_records, all_links, counts

        sync_started_at = datetime.now(timezone.utc)
        latest_sha, records, links, counts = asyncio.run(_collect())

        upserted_count = _upsert_history_records(
            repository_id=repository_id,
            records=records,
            links=links,
            database_url=database_url,
        )

        with get_connection(database_url=database_url, register_vector_type=False) as connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    """
                    UPDATE repositories
                    SET
                        latest_default_branch_commit_sha = COALESCE(%s, latest_default_branch_commit_sha),
                        last_history_synced_at = CURRENT_TIMESTAMP,
                        history_sync_cursor = %s,
                        sync_status = 'SYNCED',
                        last_sync_error = NULL,
                        last_freshness_checked_at = CURRENT_TIMESTAMP
                    WHERE repository_id = %s
                    """,
                    (latest_sha, sync_started_at, repository_id),
                )
            connection.commit()

        return {
            "repository_id": repository_id,
            "sync_status": "SYNCED",
            "latest_default_branch_commit_sha": latest_sha,
            "total_upserted": upserted_count,
            "counts": counts,
            "incremental": not full_sync and since_iso is not None,
        }

    except Exception as exc:
        safe_error = sanitize_error_message(exc)
        logger.warning(
            "GitHub history sync failed for repository_id=%s: %s",
            repository_id,
            safe_error,
        )
        with get_connection(database_url=database_url, register_vector_type=False) as connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    """
                    UPDATE repositories
                    SET
                        sync_status = 'FAILED',
                        last_sync_error = %s
                    WHERE repository_id = %s
                    """,
                    (safe_error, repository_id),
                )
            connection.commit()
        raise


def sync_webhook_pull_request(
    repository_id: str,
    pr_payload: dict[str, Any],
    github_client: GitHubClient | None = None,
    database_url: str | None = None,
) -> int:
    """Upsert a PR and its reviews/comments from a webhook event without re-indexing code."""
    context = _load_github_repo_context(repository_id, database_url=database_url)
    owner = context["owner"]
    repo_name = context["name"]
    github_repo_id = int(context["github_repo_id"])
    installation_id = int(context["installation_id"])
    client = github_client or GitHubClient(require_oauth=False)

    async def _fetch():
        token = await client.create_installation_token(
            installation_id=installation_id,
            repository_id=github_repo_id,
            permissions=_READ_ONLY_HISTORY_PERMISSIONS,
        )
        return await _fetch_pr_bundle(client, token, owner, repo_name, pr_payload)

    records, links = asyncio.run(_fetch())
    return _upsert_history_records(repository_id, records, links, database_url=database_url)


def sync_webhook_pr_review(
    repository_id: str,
    pr_payload: dict[str, Any],
    review_payload: dict[str, Any],
    action: str | None = None,
    database_url: str | None = None,
) -> int:
    if action == "deleted":
        return delete_history_item(
            repository_id,
            "PR_REVIEW",
            f"review:{review_payload['id']}",
            database_url=database_url,
        )
    formatted = _format_pr_review_item(pr_payload, review_payload)
    if not formatted:
        return 0
    return _upsert_history_records(repository_id, [formatted], [], database_url=database_url)


def sync_webhook_pr_review_comment(
    repository_id: str,
    pr_payload: dict[str, Any],
    comment_payload: dict[str, Any],
    action: str | None = None,
    database_url: str | None = None,
) -> int:
    if action == "deleted":
        return delete_history_item(
            repository_id,
            "REVIEW_COMMENT",
            f"review_comment:{comment_payload['id']}",
            database_url=database_url,
        )
    formatted = _format_pr_review_comment_item(pr_payload, comment_payload)
    return _upsert_history_records(repository_id, [formatted], [], database_url=database_url)


def sync_webhook_issue(
    repository_id: str,
    issue_payload: dict[str, Any],
    action: str | None = None,
    database_url: str | None = None,
) -> int:
    if action == "deleted":
        return delete_history_item(
            repository_id,
            "ISSUE",
            f"issue:{issue_payload['id']}",
            database_url=database_url,
        )
    issue_number = issue_payload["number"]
    combined_text = f"{issue_payload.get('title') or ''}\n{issue_payload.get('body') or ''}"
    extracted = extract_issue_pr_links(combined_text, issue_number)
    linked_metadata = [{"number": num, "link_type": ltype} for num, ltype in extracted]
    links = [
        ("ISSUE", issue_number, "PULL_REQUEST", num, ltype)
        for num, ltype in extracted
    ]
    formatted = _format_issue_item(issue_payload, linked_metadata)
    return _upsert_history_records(repository_id, [formatted], links, database_url=database_url)


def sync_webhook_issue_comment(
    repository_id: str,
    issue_payload: dict[str, Any],
    comment_payload: dict[str, Any],
    action: str | None = None,
    database_url: str | None = None,
) -> int:
    if action == "deleted":
        return delete_history_item(
            repository_id,
            "ISSUE_COMMENT",
            f"issue_comment:{comment_payload['id']}",
            database_url=database_url,
        )
    is_pr = "pull_request" in issue_payload
    formatted = _format_issue_comment_item(issue_payload, comment_payload, is_pull_request=is_pr)
    return _upsert_history_records(repository_id, [formatted], [], database_url=database_url)
