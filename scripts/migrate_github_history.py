import os

import psycopg
from dotenv import load_dotenv

from rag_assistant.database.schema import CREATE_SCHEMA_SQL

load_dotenv()

MIGRATION_SQL = """
CREATE TABLE IF NOT EXISTS github_connections (
    installation_id BIGINT PRIMARY KEY,
    github_user_id BIGINT NOT NULL,
    github_login VARCHAR(255) NOT NULL,
    account_login VARCHAR(255),
    account_type VARCHAR(50),
    connected_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS github_accessible_repositories (
    github_repo_id BIGINT PRIMARY KEY,
    installation_id BIGINT NOT NULL
        REFERENCES github_connections(installation_id)
        ON DELETE CASCADE,
    owner VARCHAR(255) NOT NULL,
    name VARCHAR(255) NOT NULL,
    full_name VARCHAR(512) NOT NULL,
    clone_url TEXT NOT NULL,
    default_branch VARCHAR(255),
    is_private BOOLEAN DEFAULT FALSE,
    html_url TEXT,
    updated_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_github_accessible_repositories_installation
ON github_accessible_repositories(installation_id);
"""


def run_migration(database_url: str | None = None):
    connection_string = database_url or os.getenv("DATABASE_URL")
    if not connection_string:
        raise RuntimeError("DATABASE_URL is missing from .env")

    with psycopg.connect(connection_string) as connection:
        with connection.cursor() as cursor:
            cursor.execute(CREATE_SCHEMA_SQL)
            cursor.execute(MIGRATION_SQL)
        connection.commit()

    print("GitHub history & repository freshness database migration completed.")


if __name__ == "__main__":
    run_migration()
