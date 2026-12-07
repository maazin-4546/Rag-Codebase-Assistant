import json
import os
import re
import numpy as np

from dataclasses import dataclass
from collections import defaultdict

from dotenv import load_dotenv
from pgvector import Vector

from rag_assistant.database.connection import (get_connection)
from rag_assistant.database.schema import (initialize_database)
from rag_assistant.search.embedding_provider import (generate_embeddings, generate_query_embedding)

load_dotenv()

_DOC_SOURCE_TYPES = ("README", "ADR", "DOCUMENT")
_HISTORY_NUMBER_PATTERN = re.compile(r"#(\d+)\b")


@dataclass
class SearchResult:

    chunk_id: str
    repository_id: str
    file_path: str
    language: str
    chunk_type: str
    symbol_name: str | None
    start_line: int
    end_line: int
    commit_sha: str
    content: str
    score: float
    matched_by: list[str]
    source_type: str = "CODE"
    source_url: str | None = None
    title: str | None = None
    author: str | None = None
    external_id: str | None = None
    metadata: dict | None = None


class HybridSearchEngine:

    def __init__(
        self,
        database_url: str | None = None,
        model_name: str | None = None,
    ):

        self.database_url = (
            database_url
            or os.getenv("DATABASE_URL")
        )

        self.model_name = (
            model_name
            or os.getenv(
                "EMBEDDING_MODEL",
                "sentence-transformers/all-MiniLM-L6-v2",
            )
        )

        if not self.database_url:
            raise ValueError("DATABASE_URL is not configured.")

        initialize_database(self.database_url)

    @staticmethod
    def _chunk_values(chunk, embedding):

        return (
            chunk.chunk_id,
            chunk.file_path,
            chunk.language,
            chunk.chunk_type,
            chunk.symbol_name,
            chunk.start_line,
            chunk.end_line,
            chunk.commit_sha,
            chunk.content,
            Vector(
                np.asarray(
                    embedding,
                    dtype=np.float32,
                )
            ),
        )
        
    def index_repository(
        self,
        chunks: list,
        symbols: list,
        repository_id: str,
        replace_existing: bool = True,
    ):

        if not repository_id:
            raise ValueError("Repository ID is required.")

        if not chunks:
            raise ValueError("No code chunks were provided for indexing.")

        texts = [
            chunk.content
            for chunk in chunks
        ]

        embeddings = generate_embeddings(texts)

        if len(embeddings) != len(chunks):
            raise ValueError("Embedding count does not match code chunk count.")

        if embeddings.shape[1] != 384:
            raise ValueError("Expected 384-dimensional embeddings.")

        chunk_records = []

        for chunk, embedding in zip(chunks, embeddings):

            database_chunk_id = (f"{repository_id}:{chunk.chunk_id}")

            chunk_records.append(
                (
                    database_chunk_id,
                    repository_id,
                    chunk.file_path,
                    chunk.language,
                    chunk.chunk_type,
                    chunk.symbol_name,
                    chunk.start_line,
                    chunk.end_line,
                    chunk.commit_sha,
                    chunk.content,
                    Vector(
                        np.asarray(
                            embedding,
                            dtype=np.float32,
                        )
                    ),
                )
            )
            

        symbol_records = [
            (
                f"{repository_id}:{symbol.symbol_id}",
                repository_id,
                symbol.name,
                symbol.qualified_name,
                symbol.symbol_type,
                symbol.file_path,
                symbol.language,
                symbol.start_line,
                symbol.end_line,
                symbol.commit_sha,
            )
            for symbol in symbols
        ]
        

        with get_connection(self.database_url) as connection:

            with connection.cursor() as cursor:

                cursor.execute(
                    """
                    SELECT repository_id
                    FROM repositories
                    WHERE repository_id = %s
                    """,
                    (repository_id,),
                )

                if not cursor.fetchone():
                    raise ValueError("Repository is not registered.")

                if replace_existing:

                    for table in [
                        "symbol_references",
                        "dependency_edges",
                        "code_files",
                        "code_chunks",
                        "symbols",
                    ]:

                        cursor.execute(
                            f"""
                            DELETE FROM {table}
                            WHERE repository_id = %s
                            """,
                            (repository_id,),
                        )

                cursor.executemany(
                    """
                    INSERT INTO code_chunks (
                        chunk_id,
                        repository_id,
                        file_path,
                        language,
                        chunk_type,
                        symbol_name,
                        start_line,
                        end_line,
                        commit_sha,
                        content,
                        embedding
                    )
                    VALUES (
                        %s, %s, %s, %s, %s, %s,
                        %s, %s, %s, %s, %s
                    )
                    ON CONFLICT (chunk_id)
                    DO UPDATE SET
                        repository_id = EXCLUDED.repository_id,
                        file_path = EXCLUDED.file_path,
                        language = EXCLUDED.language,
                        chunk_type = EXCLUDED.chunk_type,
                        symbol_name = EXCLUDED.symbol_name,
                        start_line = EXCLUDED.start_line,
                        end_line = EXCLUDED.end_line,
                        commit_sha = EXCLUDED.commit_sha,
                        content = EXCLUDED.content,
                        embedding = EXCLUDED.embedding
                    """,
                    chunk_records,
                )

                if symbol_records:

                    cursor.executemany(
                        """
                        INSERT INTO symbols (
                            symbol_id,
                            repository_id,
                            name,
                            qualified_name,
                            symbol_type,
                            file_path,
                            language,
                            start_line,
                            end_line,
                            commit_sha
                        )
                        VALUES (
                            %s, %s, %s, %s, %s,
                            %s, %s, %s, %s, %s
                        )
                        ON CONFLICT (symbol_id)
                        DO UPDATE SET
                            repository_id = EXCLUDED.repository_id,
                            name = EXCLUDED.name,
                            qualified_name = EXCLUDED.qualified_name,
                            symbol_type = EXCLUDED.symbol_type,
                            file_path = EXCLUDED.file_path,
                            language = EXCLUDED.language,
                            start_line = EXCLUDED.start_line,
                            end_line = EXCLUDED.end_line,
                            commit_sha = EXCLUDED.commit_sha
                        """,
                        symbol_records,
                    )

            connection.commit()

        print(
            f"Repository {repository_id}: "
            f"indexed {len(chunks)} chunks and "
            f"{len(symbols)} symbols."
        )

    def index_documentation(
        self,
        doc_chunks: list,
        repository_id: str,
        repo_html_url: str | None = None,
        replace_existing: bool = True,
        replace_file_paths: list[str] | None = None,
    ) -> int:
        if not repository_id:
            raise ValueError("Repository ID is required.")

        embeddings = []
        if doc_chunks:
            texts = [
                f"{chunk.title}\n{chunk.body}".strip()
                for chunk in doc_chunks
            ]
            vectors = generate_embeddings(texts)
            if len(vectors) != len(doc_chunks):
                raise ValueError("Embedding count does not match documentation chunk count.")
            embeddings = [
                Vector(np.asarray(vec, dtype=np.float32))
                for vec in vectors
            ]

        base_html_url = repo_html_url.rstrip("/") if repo_html_url else None

        with get_connection(self.database_url) as connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    """
                    SELECT repository_id
                    FROM repositories
                    WHERE repository_id = %s
                    """,
                    (repository_id,),
                )
                if not cursor.fetchone():
                    raise ValueError("Repository is not registered.")

                if replace_existing:
                    cursor.execute(
                        """
                        DELETE FROM history_items
                        WHERE repository_id = %s
                          AND source_type IN ('README', 'ADR', 'DOCUMENT')
                        """,
                        (repository_id,),
                    )
                elif replace_file_paths:
                    cursor.execute(
                        """
                        DELETE FROM history_items
                        WHERE repository_id = %s
                          AND source_type IN ('README', 'ADR', 'DOCUMENT')
                          AND file_path = ANY(%s)
                        """,
                        (repository_id, list(replace_file_paths)),
                    )

                if doc_chunks:
                    rows = []
                    for chunk, embedding in zip(doc_chunks, embeddings):
                        source_url = (
                            f"{base_html_url}/blob/{chunk.commit_sha}/{chunk.file_path}"
                            f"#L{chunk.start_line}-L{chunk.end_line}"
                            if base_html_url
                            else chunk.file_path
                        )
                        metadata = {
                            "file_path": chunk.file_path,
                            "start_line": chunk.start_line,
                            "end_line": chunk.end_line,
                            "commit_sha": chunk.commit_sha,
                        }
                        rows.append(
                            (
                                repository_id,
                                chunk.source_type,
                                chunk.external_id,
                                chunk.title,
                                chunk.body,
                                source_url,
                                chunk.commit_sha,
                                chunk.file_path,
                                chunk.start_line,
                                chunk.end_line,
                                json.dumps(metadata),
                                [chunk.file_path],
                                embedding,
                            )
                        )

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
                            file_path,
                            start_line,
                            end_line,
                            metadata,
                            linked_file_paths,
                            embedding,
                            updated_at
                        )
                        VALUES (
                            %s, %s, %s, %s, %s, %s, %s,
                            %s, %s, %s, %s::jsonb, %s, %s,
                            CURRENT_TIMESTAMP
                        )
                        ON CONFLICT (repository_id, source_type, external_id)
                        WHERE external_id IS NOT NULL
                        DO UPDATE SET
                            title = EXCLUDED.title,
                            body = EXCLUDED.body,
                            source_url = EXCLUDED.source_url,
                            commit_sha = EXCLUDED.commit_sha,
                            file_path = EXCLUDED.file_path,
                            start_line = EXCLUDED.start_line,
                            end_line = EXCLUDED.end_line,
                            metadata = EXCLUDED.metadata,
                            linked_file_paths = EXCLUDED.linked_file_paths,
                            embedding = EXCLUDED.embedding,
                            updated_at = CURRENT_TIMESTAMP
                        """,
                        rows,
                    )

            connection.commit()

        return len(doc_chunks)

    def index_incremental_files(
        self,
        chunks: list,
        symbols: list,
        doc_chunks: list,
        repository_id: str,
        affected_file_paths: list[str],
        repo_html_url: str | None = None,
    ) -> None:
        """
        Incrementally replace code chunks, symbols, and documentation items
        only for the specified changed or removed file paths.
        """
        if not repository_id:
            raise ValueError("Repository ID is required.")

        normalized_paths = sorted(
            {path.replace("\\", "/") for path in affected_file_paths if path}
        )

        chunk_records = []
        if chunks:
            texts = [chunk.content for chunk in chunks]
            embeddings = generate_embeddings(texts)
            if len(embeddings) != len(chunks) or embeddings.shape[1] != 384:
                raise ValueError("Invalid code chunk embeddings.")
            for chunk, embedding in zip(chunks, embeddings):
                chunk_records.append(
                    (
                        f"{repository_id}:{chunk.chunk_id}",
                        repository_id,
                        chunk.file_path,
                        chunk.language,
                        chunk.chunk_type,
                        chunk.symbol_name,
                        chunk.start_line,
                        chunk.end_line,
                        chunk.commit_sha,
                        chunk.content,
                        Vector(np.asarray(embedding, dtype=np.float32)),
                    )
                )

        symbol_records = [
            (
                f"{repository_id}:{symbol.symbol_id}",
                repository_id,
                symbol.name,
                symbol.qualified_name,
                symbol.symbol_type,
                symbol.file_path,
                symbol.language,
                symbol.start_line,
                symbol.end_line,
                symbol.commit_sha,
            )
            for symbol in symbols
        ]

        with get_connection(self.database_url) as connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    "SELECT repository_id FROM repositories WHERE repository_id = %s",
                    (repository_id,),
                )
                if not cursor.fetchone():
                    raise ValueError("Repository is not registered.")

                if normalized_paths:
                    for table in ("code_files", "code_chunks", "symbols"):
                        cursor.execute(
                            f"""
                            DELETE FROM {table}
                            WHERE repository_id = %s
                              AND file_path = ANY(%s)
                            """,
                            (repository_id, normalized_paths),
                        )

                if chunk_records:
                    cursor.executemany(
                        """
                        INSERT INTO code_chunks (
                            chunk_id,
                            repository_id,
                            file_path,
                            language,
                            chunk_type,
                            symbol_name,
                            start_line,
                            end_line,
                            commit_sha,
                            content,
                            embedding
                        )
                        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                        ON CONFLICT (chunk_id)
                        DO UPDATE SET
                            repository_id = EXCLUDED.repository_id,
                            file_path = EXCLUDED.file_path,
                            language = EXCLUDED.language,
                            chunk_type = EXCLUDED.chunk_type,
                            symbol_name = EXCLUDED.symbol_name,
                            start_line = EXCLUDED.start_line,
                            end_line = EXCLUDED.end_line,
                            commit_sha = EXCLUDED.commit_sha,
                            content = EXCLUDED.content,
                            embedding = EXCLUDED.embedding
                        """,
                        chunk_records,
                    )

                if symbol_records:
                    cursor.executemany(
                        """
                        INSERT INTO symbols (
                            symbol_id,
                            repository_id,
                            name,
                            qualified_name,
                            symbol_type,
                            file_path,
                            language,
                            start_line,
                            end_line,
                            commit_sha
                        )
                        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                        ON CONFLICT (symbol_id)
                        DO UPDATE SET
                            repository_id = EXCLUDED.repository_id,
                            name = EXCLUDED.name,
                            qualified_name = EXCLUDED.qualified_name,
                            symbol_type = EXCLUDED.symbol_type,
                            file_path = EXCLUDED.file_path,
                            language = EXCLUDED.language,
                            start_line = EXCLUDED.start_line,
                            end_line = EXCLUDED.end_line,
                            commit_sha = EXCLUDED.commit_sha
                        """,
                        symbol_records,
                    )

            connection.commit()

        if normalized_paths or doc_chunks:
            self.index_documentation(
                doc_chunks=doc_chunks,
                repository_id=repository_id,
                repo_html_url=repo_html_url,
                replace_existing=False,
                replace_file_paths=normalized_paths,
            )
    
    
    @staticmethod    
    def _get_result_columns():

        return """
            chunk_id,
            repository_id,
            file_path,
            language,
            chunk_type,
            symbol_name,
            start_line,
            end_line,
            commit_sha,
            content
        """

    def _search_exact_symbols(
        self,
        cursor,
        query: str,
        repository_id: str,
        candidate_limit: int,
    ):

        identifiers = list(
            dict.fromkeys(
                re.findall(
                    r"[A-Za-z_$][A-Za-z0-9_$]*",
                    query,
                )
            )
        )

        results = {}

        for identifier in identifiers:

            cursor.execute(
                """
                SELECT DISTINCT c.*
                FROM symbols s

                JOIN code_chunks c
                    ON c.repository_id = s.repository_id
                    AND c.file_path = s.file_path
                    AND c.commit_sha = s.commit_sha
                    AND (
                        c.symbol_name = s.name
                        OR c.symbol_name = s.qualified_name
                    )

                WHERE s.repository_id = %s
                    AND (
                        LOWER(s.name) = LOWER(%s)
                        OR LOWER(s.qualified_name) = LOWER(%s)
                    )

                ORDER BY c.file_path, c.start_line

                LIMIT %s
                """,
                (
                    repository_id,
                    identifier,
                    identifier,
                    candidate_limit,
                ),
            )

            for row in cursor.fetchall():

                results[row["chunk_id"]] = row

        return list(results.values())[:candidate_limit]


    def _search_keywords(
        self,
        cursor,
        query: str,
        repository_id: str,
        candidate_limit: int,
    ):

        cursor.execute(
            f"""
            SELECT
                {self._get_result_columns()},

                ts_rank_cd(
                    to_tsvector(
                        'simple',
                        concat_ws(
                            ' ',
                            file_path,
                            symbol_name,
                            content
                        )
                    ),
                    plainto_tsquery('simple', %s)
                ) AS keyword_score

            FROM code_chunks

            WHERE repository_id = %s

                AND to_tsvector(
                    'simple',
                    concat_ws(
                        ' ',
                        file_path,
                        symbol_name,
                        content
                    )
                ) @@ plainto_tsquery('simple', %s)

            ORDER BY keyword_score DESC

            LIMIT %s
            """,
            (
                query,
                repository_id,
                query,
                candidate_limit,
            ),
        )

        return cursor.fetchall()


    def _search_vectors(
        self,
        cursor,
        query: str,
        repository_id: str,
        candidate_limit: int,
    ):

        query_embedding = generate_query_embedding(query)

        query_vector = Vector(
            np.asarray(
                query_embedding,
                dtype=np.float32,
            ).reshape(-1)
        )

        cursor.execute(
            f"""
            SELECT
                {self._get_result_columns()},

                1 - (
                    embedding <=> %s
                ) AS vector_score

            FROM code_chunks

            WHERE repository_id = %s

            ORDER BY embedding <=> %s

            LIMIT %s
            """,
            (
                query_vector,
                repository_id,
                query_vector,
                candidate_limit,
            ),
        )

        return cursor.fetchall()

    @staticmethod
    def _format_history_row(row: dict) -> dict:
        source_type = row.get("source_type") or "DOCUMENT"
        file_path = (
            row.get("file_path")
            or row.get("source_url")
            or f"{source_type.lower()}:{row.get('external_id') or row['history_id']}"
        )
        language = "Markdown" if source_type in _DOC_SOURCE_TYPES else "GitHub"
        title = row.get("title")
        body = row.get("body") or ""
        if title and title not in body:
            content = f"{title}\n\n{body}".strip()
        else:
            content = body or title or ""

        metadata = row.get("metadata")
        if isinstance(metadata, str):
            try:
                metadata = json.loads(metadata)
            except Exception:
                metadata = {}

        return {
            "chunk_id": f"history:{row['history_id']}",
            "repository_id": row["repository_id"],
            "file_path": file_path,
            "language": language,
            "chunk_type": source_type.lower(),
            "symbol_name": title,
            "start_line": row.get("start_line") or 1,
            "end_line": row.get("end_line") or 1,
            "commit_sha": row.get("commit_sha") or "github-history",
            "content": content,
            "source_type": source_type,
            "source_url": row.get("source_url"),
            "title": title,
            "author": row.get("author"),
            "external_id": row.get("external_id"),
            "metadata": metadata if isinstance(metadata, dict) else None,
        }

    def _search_history_keywords(
        self,
        cursor,
        query: str,
        repository_id: str,
        candidate_limit: int,
        history_source_types: list[str] | None = None,
    ):
        numbers = [int(n) for n in _HISTORY_NUMBER_PATTERN.findall(query)]
        type_filter_sql = "AND source_type = ANY(%s)" if history_source_types else ""

        params: list = [query, repository_id]
        if history_source_types:
            params.append(history_source_types)

        if numbers:
            number_clause = "OR item_number = ANY(%s)"
            params.extend([query, numbers, candidate_limit])
        else:
            number_clause = ""
            params.extend([query, candidate_limit])

        cursor.execute(
            f"""
            SELECT
                history_id,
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
                file_path,
                start_line,
                end_line,
                metadata,
                ts_rank_cd(
                    to_tsvector(
                        'simple',
                        concat_ws(' ', title, body, author, file_path)
                    ),
                    plainto_tsquery('simple', %s)
                ) AS keyword_score
            FROM history_items
            WHERE repository_id = %s
                {type_filter_sql}
                AND (
                    to_tsvector(
                        'simple',
                        concat_ws(' ', title, body, author, file_path)
                    ) @@ plainto_tsquery('simple', %s)
                    {number_clause}
                )
            ORDER BY keyword_score DESC, updated_at DESC
            LIMIT %s
            """,
            tuple(params),
        )

        return [self._format_history_row(row) for row in cursor.fetchall()]

    def _search_history_vectors(
        self,
        cursor,
        query: str,
        repository_id: str,
        candidate_limit: int,
        history_source_types: list[str] | None = None,
    ):
        query_embedding = generate_query_embedding(query)
        query_vector = Vector(
            np.asarray(query_embedding, dtype=np.float32).reshape(-1)
        )

        type_filter_sql = "AND source_type = ANY(%s)" if history_source_types else ""
        params: list = [query_vector, repository_id]
        if history_source_types:
            params.append(history_source_types)
        params.extend([query_vector, candidate_limit])

        cursor.execute(
            f"""
            SELECT
                history_id,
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
                file_path,
                start_line,
                end_line,
                metadata,
                1 - (embedding <=> %s) AS vector_score
            FROM history_items
            WHERE repository_id = %s
                AND embedding IS NOT NULL
                {type_filter_sql}
            ORDER BY embedding <=> %s
            LIMIT %s
            """,
            tuple(params),
        )

        return [self._format_history_row(row) for row in cursor.fetchall()]

    @staticmethod
    def _fuse_results(
        result_groups: dict,
        top_k: int,
        rrf_k: int = 60,
    ):

        fused = defaultdict(
            lambda: {
                "row": None,
                "score": 0.0,
                "matched_by": [],
            }
        )

        for method, rows in result_groups.items():

            for rank, row in enumerate(
                rows,
                start=1,
            ):

                chunk_id = row["chunk_id"]

                fused[chunk_id]["row"] = row
                fused[chunk_id]["score"] += (1.0 / (rrf_k + rank))
                fused[chunk_id]["matched_by"].append(method)

        ranked_results = sorted(
            fused.values(),
            key=lambda item: item["score"],
            reverse=True,
        )

        final_results = []

        for item in ranked_results[:top_k]:

            row = item["row"]

            final_results.append(
                SearchResult(
                    repository_id=row["repository_id"],
                    chunk_id=row["chunk_id"],
                    file_path=row["file_path"],
                    language=row["language"],
                    chunk_type=row["chunk_type"],
                    symbol_name=row["symbol_name"],
                    start_line=row["start_line"],
                    end_line=row["end_line"],
                    commit_sha=row["commit_sha"],
                    content=row["content"],
                    score=item["score"],
                    matched_by=item["matched_by"],
                    source_type=row.get("source_type") or "CODE",
                    source_url=row.get("source_url"),
                    title=row.get("title"),
                    author=row.get("author"),
                    external_id=row.get("external_id"),
                    metadata=row.get("metadata"),
                )
            )

        return final_results

    def search(
        self,
        query: str,
        repository_id: str,
        top_k: int = 5,
        candidate_limit: int = 20,
        include_history: bool = True,
        source_types: list[str] | None = None,
    ):

        if not repository_id:
            raise ValueError(
                "Repository ID is required for search."
            )

        if not query.strip():
            raise ValueError(
                "Search query cannot be empty."
            )

        if top_k < 1 or candidate_limit < 1:
            raise ValueError(
                "Search limits must be greater than zero."
            )

        normalized_types = [s.upper() for s in source_types] if source_types else None
        search_code = normalized_types is None or "CODE" in normalized_types
        history_types = (
            [s for s in normalized_types if s != "CODE"]
            if normalized_types is not None
            else None
        )
        search_history = include_history and (
            normalized_types is None or bool(history_types)
        )

        symbol_results = []
        keyword_results = []
        vector_results = []
        history_keyword_results = []
        history_vector_results = []

        with get_connection(self.database_url) as connection:

            with connection.cursor() as cursor:

                cursor.execute(
                    """
                    SELECT 1
                    FROM repositories
                    WHERE repository_id = %s
                    """,
                    (repository_id,),
                )

                if not cursor.fetchone():
                    raise ValueError(
                        "Repository is not registered."
                    )

                if search_code:
                    symbol_results = self._search_exact_symbols(
                        cursor,
                        query,
                        repository_id,
                        candidate_limit,
                    )

                    keyword_results = self._search_keywords(
                        cursor,
                        query,
                        repository_id,
                        candidate_limit,
                    )

                    vector_results = self._search_vectors(
                        cursor,
                        query,
                        repository_id,
                        candidate_limit,
                    )

                if search_history:
                    history_keyword_results = self._search_history_keywords(
                        cursor,
                        query,
                        repository_id,
                        candidate_limit,
                        history_source_types=history_types,
                    )

                    history_vector_results = self._search_history_vectors(
                        cursor,
                        query,
                        repository_id,
                        candidate_limit,
                        history_source_types=history_types,
                    )

        result_groups = {}
        if search_code:
            result_groups["symbol"] = symbol_results
            result_groups["keyword"] = keyword_results
            result_groups["vector"] = vector_results
        if search_history:
            result_groups["history_keyword"] = history_keyword_results
            result_groups["history_vector"] = history_vector_results

        return self._fuse_results(
            result_groups=result_groups,
            top_k=top_k,
        )