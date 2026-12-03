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

@dataclass
class SearchResult:

    chunk_id: str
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

        # Create the database schema if it does not exist.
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
        replace_existing: bool = True,
    ):

        if not chunks:
            raise ValueError("No code chunks were provided for indexing.")

        # Generate embeddings before opening the database transaction.
        texts = [
            chunk.content
            for chunk in chunks
        ]

        embeddings = generate_embeddings(texts)

        if len(embeddings) != len(chunks):
            raise ValueError("Embedding count does not match code chunk count.")

        if embeddings.shape[1] != 384:
            raise ValueError(
                "Embedding dimension mismatch. "
                "Expected 384 dimensions for all-MiniLM-L6-v2."
            )

        chunk_records = [
            self._chunk_values(chunk, embedding)
            for chunk, embedding in zip(chunks, embeddings)
        ]

        symbol_records = [
            (
                symbol.symbol_id,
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

                # The current SOW uses one repository.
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

                if replace_existing:

                    cursor.execute(
                        """
                        DELETE FROM symbol_references
                        WHERE repository_id = 'default'
                        """
                    )

                    cursor.execute(
                        """
                        DELETE FROM symbols
                        WHERE repository_id = 'default'
                        """
                    )

                    cursor.execute(
                        """
                        DELETE FROM code_chunks
                        WHERE repository_id = 'default'
                        """
                    )

                cursor.executemany(
                    """
                    INSERT INTO code_chunks (
                        chunk_id,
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
                        %s, %s, %s, %s, %s,
                        %s, %s, %s, %s, %s
                    )
                    ON CONFLICT (chunk_id)
                    DO UPDATE SET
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
                            %s, %s, %s, %s
                        )
                        ON CONFLICT (symbol_id)
                        DO UPDATE SET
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
            f"Indexed {len(chunks)} code chunks "
            f"and {len(symbols)} symbols in PostgreSQL."
        )

    @staticmethod
    def _get_result_columns():

        return """
            chunk_id,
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
                f"""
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

                WHERE s.repository_id = 'default'
                    AND (
                        LOWER(s.name) = LOWER(%s)
                        OR LOWER(s.qualified_name) = LOWER(%s)
                    )

                ORDER BY c.file_path, c.start_line

                LIMIT %s
                """,
                (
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

            WHERE repository_id = 'default'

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
                query,
                candidate_limit,
            ),
        )

        return cursor.fetchall()

    def _search_vectors(
        self,
        cursor,
        query: str,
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

            WHERE repository_id = 'default'

            ORDER BY embedding <=> %s

            LIMIT %s
            """,
            (
                query_vector,
                query_vector,
                candidate_limit,
            ),
        )

        return cursor.fetchall()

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

                fused[chunk_id]["score"] += (
                    1.0 / (rrf_k + rank)
                )

                fused[chunk_id]["matched_by"].append(
                    method
                )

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
                )
            )

        return final_results

    def search(
        self,
        query: str,
        top_k: int = 5,
        candidate_limit: int = 20,
    ):

        if not query.strip():
            raise ValueError(
                "Search query cannot be empty."
            )

        if top_k < 1 or candidate_limit < 1:
            raise ValueError(
                "Search limits must be greater than zero."
            )

        with get_connection(self.database_url) as connection:

            with connection.cursor() as cursor:

                symbol_results = self._search_exact_symbols(
                    cursor,
                    query,
                    candidate_limit,
                )

                keyword_results = self._search_keywords(
                    cursor,
                    query,
                    candidate_limit,
                )

                vector_results = self._search_vectors(
                    cursor,
                    query,
                    candidate_limit,
                )

        return self._fuse_results(
            result_groups={
                "symbol": symbol_results,
                "keyword": keyword_results,
                "vector": vector_results,
            },
            top_k=top_k,
        )