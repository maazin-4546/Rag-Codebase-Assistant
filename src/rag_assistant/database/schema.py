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
                'ISSUE',
                'REVIEW_COMMENT',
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

    linked_file_paths TEXT[] DEFAULT '{}',

    embedding VECTOR(384),

    created_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP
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
