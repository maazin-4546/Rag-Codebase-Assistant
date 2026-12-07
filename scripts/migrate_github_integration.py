import os

import psycopg
from dotenv import load_dotenv

load_dotenv()

DATABASE_URL = os.getenv("DATABASE_URL")

if not DATABASE_URL:
    raise RuntimeError("DATABASE_URL is missing from .env")


MIGRATION_SQL = """
ALTER TABLE repositories
ADD COLUMN IF NOT EXISTS github_repo_id BIGINT;

ALTER TABLE repositories
ADD COLUMN IF NOT EXISTS installation_id BIGINT;

CREATE UNIQUE INDEX IF NOT EXISTS
idx_repositories_github_repo_id
ON repositories(github_repo_id);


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

CREATE INDEX IF NOT EXISTS
idx_github_accessible_repositories_installation
ON github_accessible_repositories(installation_id);
"""


def run_migration():
    with psycopg.connect(DATABASE_URL) as connection:
        with connection.cursor() as cursor:
            cursor.execute(MIGRATION_SQL)

    print("GitHub integration database migration completed.")


if __name__ == "__main__":
    run_migration()