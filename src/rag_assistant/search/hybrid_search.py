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
            Vector(embedding),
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

        batch_size = max(
            1,
            int(os.getenv("EMBEDDING_BATCH_SIZE", "16")),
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

                insert_sql = """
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
                """

                for start in range(0, len(chunks), batch_size):
                    batch_chunks = chunks[start:start + batch_size]
                    texts = [chunk.content for chunk in batch_chunks]

                    embeddings = generate_embeddings(
                        texts,
                        model_name=self.model_name,
                        batch_size=batch_size,
                    )

                    if len(embeddings) != len(batch_chunks):
                        raise ValueError(
                            "Embedding count does not match code chunk count."
                        )

                    if embeddings.shape[1] != 384:
                        raise ValueError(
                            "Expected 384-dimensional embeddings."
                        )

                    chunk_records = [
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
                            Vector(embedding),
                        )
                        for chunk, embedding in zip(
                            batch_chunks,
                            embeddings,
                        )
                    ]

                    cursor.executemany(insert_sql, chunk_records)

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

        query_embedding = generate_query_embedding(
            query,
            model_name=self.model_name,
        )

        query_vector = Vector(
            np.asarray(
                query_embedding,
                dtype=np.float32,
                copy=False,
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
                )
            )

        return final_results

    def search(
        self,
        query: str,
        repository_id: str,
        top_k: int = 5,
        candidate_limit: int = 20,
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

        return self._fuse_results(
            result_groups={
                "symbol": symbol_results,
                "keyword": keyword_results,
                "vector": vector_results,
            },
            top_k=top_k,
        )