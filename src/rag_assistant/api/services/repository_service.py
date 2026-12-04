import uuid

from urllib.parse import urlparse
from rag_assistant.database.connection import (get_connection)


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
                    last_indexed_at
                """,
                (
                    repository_id,
                    normalized_url,
                    default_branch.strip(),
                ),
            )

            repository = cursor.fetchone()

        connection.commit()

    return repository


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
                    last_indexed_at

                FROM repositories

                ORDER BY created_at DESC
                """
            )

            return cursor.fetchall()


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