from rag_assistant.database.connection import (get_connection)

CREATE_SCHEMA_SQL = """

CREATE EXTENSION IF NOT EXISTS vector;


-- Repository information
CREATE TABLE IF NOT EXISTS repositories (

    repository_id TEXT PRIMARY KEY,

    repository_url TEXT,

    local_path TEXT,

    default_branch TEXT DEFAULT 'main',

    indexed_commit_sha TEXT,

    status TEXT NOT NULL DEFAULT 'PENDING_CLONE'
        CHECK (
            status IN (
                'PENDING_CLONE',
                'READY',
                'INDEXING',
                'INDEXED',
                'FAILED'
            )
        ),

    last_indexed_at TIMESTAMPTZ,

    github_repo_id BIGINT,

    installation_id BIGINT,

    latest_default_branch_commit_sha TEXT,

    last_history_synced_at TIMESTAMPTZ,

    history_sync_cursor TIMESTAMPTZ,

    sync_status TEXT NOT NULL DEFAULT 'IDLE'
        CHECK (
            sync_status IN (
                'IDLE',
                'SYNCING',
                'SYNCED',
                'FAILED'
            )
        ),

    last_sync_error TEXT,

    last_freshness_checked_at TIMESTAMPTZ,

    created_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP
);


-- Indexing execution history
CREATE TABLE IF NOT EXISTS indexing_runs (

    run_id BIGSERIAL PRIMARY KEY,

    repository_id TEXT NOT NULL
        REFERENCES repositories(repository_id)
        ON DELETE CASCADE,

    commit_sha TEXT,

    status TEXT NOT NULL,

    total_files INTEGER DEFAULT 0,

    total_chunks INTEGER DEFAULT 0,

    total_symbols INTEGER DEFAULT 0,

    total_excluded_files INTEGER DEFAULT 0,

    started_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP,

    completed_at TIMESTAMPTZ,

    error_message TEXT
);


-- Indexed repository files
CREATE TABLE IF NOT EXISTS code_files (

    repository_id TEXT NOT NULL
        REFERENCES repositories(repository_id)
        ON DELETE CASCADE,

    file_path TEXT NOT NULL,

    language TEXT,

    commit_sha TEXT NOT NULL,

    file_hash TEXT,

    total_lines INTEGER DEFAULT 0,

    PRIMARY KEY (repository_id, file_path)
);


-- Code chunks and embeddings
CREATE TABLE IF NOT EXISTS code_chunks (

    chunk_id TEXT PRIMARY KEY,

    repository_id TEXT NOT NULL DEFAULT 'default'
        REFERENCES repositories(repository_id)
        ON DELETE CASCADE,

    file_path TEXT NOT NULL,

    language TEXT NOT NULL,

    chunk_type TEXT NOT NULL,

    symbol_name TEXT,

    start_line INTEGER NOT NULL,

    end_line INTEGER NOT NULL,

    commit_sha TEXT NOT NULL,

    content TEXT NOT NULL,

    embedding VECTOR(384) NOT NULL,

    created_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP
);


-- Function, class and route symbol definitions
CREATE TABLE IF NOT EXISTS symbols (

    symbol_id TEXT PRIMARY KEY,

    repository_id TEXT NOT NULL DEFAULT 'default'
        REFERENCES repositories(repository_id)
        ON DELETE CASCADE,

    name TEXT NOT NULL,

    qualified_name TEXT NOT NULL,

    symbol_type TEXT NOT NULL,

    file_path TEXT NOT NULL,

    language TEXT NOT NULL,

    start_line INTEGER NOT NULL,

    end_line INTEGER NOT NULL,

    commit_sha TEXT NOT NULL
);


-- Symbol references
CREATE TABLE IF NOT EXISTS symbol_references (

    reference_id TEXT PRIMARY KEY,

    repository_id TEXT NOT NULL DEFAULT 'default'
        REFERENCES repositories(repository_id)
        ON DELETE CASCADE,

    symbol_name TEXT NOT NULL,

    reference_type TEXT NOT NULL,

    file_path TEXT NOT NULL,

    language TEXT NOT NULL,

    line_number INTEGER NOT NULL,

    commit_sha TEXT NOT NULL,

    resolved_symbol_id TEXT REFERENCES symbols(symbol_id)
        ON DELETE SET NULL
);


-- Module and function dependencies
CREATE TABLE IF NOT EXISTS dependency_edges (

    dependency_id BIGSERIAL PRIMARY KEY,

    repository_id TEXT NOT NULL DEFAULT 'default'
        REFERENCES repositories(repository_id)
        ON DELETE CASCADE,

    source_file TEXT NOT NULL,

    target TEXT NOT NULL,

    target_file TEXT,

    relation_type TEXT NOT NULL,

    line_number INTEGER NOT NULL,

    commit_sha TEXT NOT NULL,

    resolved BOOLEAN DEFAULT FALSE
);


-- Pull requests, issues and design documentation
CREATE TABLE IF NOT EXISTS history_items (

    history_id BIGSERIAL PRIMARY KEY,

    repository_id TEXT NOT NULL
        REFERENCES repositories(repository_id)
        ON DELETE CASCADE,

    source_type TEXT NOT NULL
        CHECK (
            source_type IN (
                'PULL_REQUEST',
                'PR_REVIEW',
                'REVIEW_COMMENT',
                'ISSUE',
                'ISSUE_COMMENT',
                'README',
                'ADR',
                'DOCUMENT'
            )
        ),

    external_id TEXT,

    title TEXT,

    body TEXT,

    source_url TEXT,

    commit_sha TEXT,

    author TEXT,

    state TEXT,

    item_number INTEGER,

    parent_external_id TEXT,

    file_path TEXT,

    start_line INTEGER,

    end_line INTEGER,

    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,

    linked_file_paths TEXT[] DEFAULT '{}',

    embedding VECTOR(384),

    source_created_at TIMESTAMPTZ,

    source_updated_at TIMESTAMPTZ,

    created_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP,

    updated_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP
);


-- Linked issues and pull requests
CREATE TABLE IF NOT EXISTS github_item_links (

    link_id BIGSERIAL PRIMARY KEY,

    repository_id TEXT NOT NULL
        REFERENCES repositories(repository_id)
        ON DELETE CASCADE,

    source_type TEXT NOT NULL,

    source_number INTEGER NOT NULL,

    target_type TEXT NOT NULL,

    target_number INTEGER NOT NULL,

    link_type TEXT NOT NULL DEFAULT 'REFERENCES',

    created_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP,

    UNIQUE (
        repository_id,
        source_type,
        source_number,
        target_type,
        target_number,
        link_type
    )
);


-- GitHub webhook delivery idempotency log
CREATE TABLE IF NOT EXISTS github_webhook_deliveries (

    delivery_id TEXT PRIMARY KEY,

    github_repo_id BIGINT,

    event_type TEXT NOT NULL,

    action TEXT,

    payload_hash TEXT,

    status TEXT NOT NULL DEFAULT 'RECEIVED',

    received_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP,

    processed_at TIMESTAMPTZ
);


-- Search indexes
CREATE INDEX IF NOT EXISTS idx_code_chunks_file
ON code_chunks(repository_id, file_path);


CREATE INDEX IF NOT EXISTS idx_code_chunks_commit
ON code_chunks(commit_sha);


CREATE INDEX IF NOT EXISTS idx_symbols_name
ON symbols(repository_id, name);


CREATE INDEX IF NOT EXISTS idx_symbols_qualified_name
ON symbols(repository_id, qualified_name);


CREATE INDEX IF NOT EXISTS idx_symbol_references_name
ON symbol_references(repository_id, symbol_name);


CREATE INDEX IF NOT EXISTS idx_dependency_source
ON dependency_edges(repository_id, source_file);


CREATE INDEX IF NOT EXISTS idx_history_source_type
ON history_items(repository_id, source_type);


-- Full-text keyword search
CREATE INDEX IF NOT EXISTS idx_code_chunks_fts
ON code_chunks
USING GIN (
    to_tsvector(
        'simple'::regconfig,
        COALESCE(file_path, '') || ' ' ||
        COALESCE(symbol_name, '') || ' ' ||
        COALESCE(content, '')
    )
);


-- Vector similarity search
CREATE INDEX IF NOT EXISTS idx_code_chunks_embedding
ON code_chunks
USING hnsw (embedding vector_cosine_ops);


CREATE INDEX IF NOT EXISTS idx_history_embedding
ON history_items
USING hnsw (embedding vector_cosine_ops)
WHERE embedding IS NOT NULL;


ALTER TABLE repositories
ADD COLUMN IF NOT EXISTS status TEXT
NOT NULL DEFAULT 'READY';

ALTER TABLE repositories
ADD COLUMN IF NOT EXISTS repository_url TEXT;

ALTER TABLE repositories
ADD COLUMN IF NOT EXISTS local_path TEXT;

ALTER TABLE repositories
ADD COLUMN IF NOT EXISTS default_branch TEXT
DEFAULT 'main';

ALTER TABLE repositories
ADD COLUMN IF NOT EXISTS indexed_commit_sha TEXT;

ALTER TABLE repositories
ADD COLUMN IF NOT EXISTS last_indexed_at TIMESTAMPTZ;

ALTER TABLE repositories
ADD COLUMN IF NOT EXISTS github_repo_id BIGINT;

ALTER TABLE repositories
ADD COLUMN IF NOT EXISTS installation_id BIGINT;

ALTER TABLE repositories
ADD COLUMN IF NOT EXISTS latest_default_branch_commit_sha TEXT;

ALTER TABLE repositories
ADD COLUMN IF NOT EXISTS last_history_synced_at TIMESTAMPTZ;

ALTER TABLE repositories
ADD COLUMN IF NOT EXISTS history_sync_cursor TIMESTAMPTZ;

ALTER TABLE repositories
ADD COLUMN IF NOT EXISTS sync_status TEXT NOT NULL DEFAULT 'IDLE';

ALTER TABLE repositories
ADD COLUMN IF NOT EXISTS last_sync_error TEXT;

ALTER TABLE repositories
ADD COLUMN IF NOT EXISTS last_freshness_checked_at TIMESTAMPTZ;

CREATE UNIQUE INDEX IF NOT EXISTS idx_repositories_github_repo_id
ON repositories(github_repo_id);

ALTER TABLE history_items
ADD COLUMN IF NOT EXISTS author TEXT;

ALTER TABLE history_items
ADD COLUMN IF NOT EXISTS state TEXT;

ALTER TABLE history_items
ADD COLUMN IF NOT EXISTS item_number INTEGER;

ALTER TABLE history_items
ADD COLUMN IF NOT EXISTS parent_external_id TEXT;

ALTER TABLE history_items
ADD COLUMN IF NOT EXISTS file_path TEXT;

ALTER TABLE history_items
ADD COLUMN IF NOT EXISTS start_line INTEGER;

ALTER TABLE history_items
ADD COLUMN IF NOT EXISTS end_line INTEGER;

ALTER TABLE history_items
ADD COLUMN IF NOT EXISTS metadata JSONB NOT NULL DEFAULT '{}'::jsonb;

ALTER TABLE history_items
ADD COLUMN IF NOT EXISTS source_created_at TIMESTAMPTZ;

ALTER TABLE history_items
ADD COLUMN IF NOT EXISTS source_updated_at TIMESTAMPTZ;

ALTER TABLE history_items
ADD COLUMN IF NOT EXISTS updated_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP;

DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1
        FROM pg_constraint
        WHERE conrelid = 'history_items'::regclass
          AND conname = 'history_items_source_type_check'
          AND pg_get_constraintdef(oid) LIKE '%PR_REVIEW%'
    ) THEN
        IF EXISTS (
            SELECT 1
            FROM pg_constraint
            WHERE conrelid = 'history_items'::regclass
              AND conname = 'history_items_source_type_check'
        ) THEN
            ALTER TABLE history_items DROP CONSTRAINT history_items_source_type_check;
        END IF;

        ALTER TABLE history_items
        ADD CONSTRAINT history_items_source_type_check
        CHECK (
            source_type IN (
                'PULL_REQUEST',
                'PR_REVIEW',
                'REVIEW_COMMENT',
                'ISSUE',
                'ISSUE_COMMENT',
                'README',
                'ADR',
                'DOCUMENT'
            )
        );
    END IF;
END $$;

DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1
        FROM pg_constraint
        WHERE conrelid = 'repositories'::regclass
          AND conname = 'repositories_sync_status_check'
    ) THEN
        ALTER TABLE repositories
        ADD CONSTRAINT repositories_sync_status_check
        CHECK (
            sync_status IN (
                'IDLE',
                'SYNCING',
                'SYNCED',
                'FAILED'
            )
        );
    END IF;
END $$;

CREATE UNIQUE INDEX IF NOT EXISTS uq_history_items_repo_source_ext
ON history_items(repository_id, source_type, external_id)
WHERE external_id IS NOT NULL;

CREATE INDEX IF NOT EXISTS idx_history_repo_number
ON history_items(repository_id, item_number);

CREATE INDEX IF NOT EXISTS idx_history_repo_parent
ON history_items(repository_id, parent_external_id);

CREATE INDEX IF NOT EXISTS idx_history_repo_filepath
ON history_items(repository_id, file_path);

CREATE INDEX IF NOT EXISTS idx_history_fts
ON history_items
USING GIN (
    to_tsvector(
        'simple'::regconfig,
        COALESCE(title, '') || ' ' ||
        COALESCE(body, '') || ' ' ||
        COALESCE(author, '') || ' ' ||
        COALESCE(file_path, '')
    )
);

CREATE INDEX IF NOT EXISTS idx_github_item_links_source
ON github_item_links(repository_id, source_type, source_number);

CREATE INDEX IF NOT EXISTS idx_github_item_links_target
ON github_item_links(repository_id, target_type, target_number);

CREATE INDEX IF NOT EXISTS idx_github_webhook_deliveries_repo
ON github_webhook_deliveries(github_repo_id, received_at DESC);

"""


def initialize_database(database_url: str | None = None):

    with get_connection(database_url=database_url, register_vector_type=False) as connection:

        with connection.cursor() as cursor:

            cursor.execute(CREATE_SCHEMA_SQL)

            cursor.execute(
                """
                INSERT INTO repositories (
                    repository_id
                )
                VALUES ('default')
                ON CONFLICT (repository_id)
                DO NOTHING
                """
            )                        

        connection.commit()

    print("PostgreSQL database schema initialized successfully.")
