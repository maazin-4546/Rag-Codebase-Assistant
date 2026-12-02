import re
import sqlite3

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from rag_assistant.search.embedding_provider import (
    generate_embeddings,
    generate_query_embedding,
)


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
        database_path: str = "data/search_index.db",
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    ):
        self.database_path = Path(database_path)
        self.model_name = model_name

        self.database_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        self._initialize_database()

    def _connect(self):
        connection = sqlite3.connect(self.database_path)
        connection.row_factory = sqlite3.Row

        return connection

    def _initialize_database(self):
        with self._connect() as connection:

            connection.execute("""
                CREATE TABLE IF NOT EXISTS code_chunks (
                    chunk_id TEXT PRIMARY KEY,
                    file_path TEXT NOT NULL,
                    language TEXT NOT NULL,
                    chunk_type TEXT NOT NULL,
                    symbol_name TEXT,
                    start_line INTEGER NOT NULL,
                    end_line INTEGER NOT NULL,
                    commit_sha TEXT NOT NULL,
                    content TEXT NOT NULL,
                    embedding BLOB NOT NULL
                )
            """)

            connection.execute("""
                CREATE INDEX IF NOT EXISTS idx_chunks_file_path
                ON code_chunks(file_path)
            """)

            connection.execute("""
                CREATE TABLE IF NOT EXISTS symbols (
                    symbol_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    qualified_name TEXT NOT NULL,
                    symbol_type TEXT NOT NULL,
                    file_path TEXT NOT NULL,
                    language TEXT NOT NULL,
                    start_line INTEGER NOT NULL,
                    end_line INTEGER NOT NULL,
                    commit_sha TEXT NOT NULL
                )
            """)

            connection.execute("""
                CREATE INDEX IF NOT EXISTS idx_symbols_name
                ON symbols(name)
            """)

            connection.execute("""
                CREATE VIRTUAL TABLE IF NOT EXISTS code_chunks_fts
                USING fts5(
                    chunk_id UNINDEXED,
                    file_path,
                    symbol_name,
                    content,
                    tokenize='unicode61'
                )
            """)

    @staticmethod
    def _get_chunk_value(chunk, field, default=None):
        if isinstance(chunk, dict):
            return chunk.get(field, default)

        return getattr(chunk, field, default)

    @staticmethod
    def _get_symbol_value(symbol, field, default=None):
        if isinstance(symbol, dict):
            return symbol.get(field, default)

        return getattr(symbol, field, default)

    def index_repository(
        self,
        chunks: list,
        symbols: list,
        replace_existing: bool = True,
    ):
        """
        Persist code chunks, symbol definitions and embeddings.

        `chunks` should contain CodeChunk objects from Step 5.
        `symbols` should contain SymbolRecord objects from Step 7.
        """

        if not chunks:
            raise ValueError("No code chunks were provided for indexing.")

        chunk_texts = [
            self._get_chunk_value(chunk, "content", "")
            for chunk in chunks
        ]

        if any(not text.strip() for text in chunk_texts):
            raise ValueError("A code chunk contains empty content.")

        print(f"Generating embeddings for {len(chunks)} code chunks...")

        embeddings = generate_embeddings(
            texts=chunk_texts,
            model_name=self.model_name,
        )

        print("Saving code chunks and embeddings...")

        with self._connect() as connection:

            if replace_existing:
                connection.execute("DELETE FROM code_chunks")
                connection.execute("DELETE FROM symbols")
                connection.execute("DELETE FROM code_chunks_fts")

            for chunk, embedding in zip(chunks, embeddings):

                chunk_id = self._get_chunk_value(chunk, "chunk_id")

                if not chunk_id:
                    raise ValueError("A code chunk is missing chunk_id.")

                file_path = self._get_chunk_value(chunk, "file_path")
                language = self._get_chunk_value(chunk, "language")
                chunk_type = self._get_chunk_value(chunk, "chunk_type")
                symbol_name = self._get_chunk_value(chunk, "symbol_name")
                start_line = self._get_chunk_value(chunk, "start_line")
                end_line = self._get_chunk_value(chunk, "end_line")
                commit_sha = self._get_chunk_value(chunk, "commit_sha")
                content = self._get_chunk_value(chunk, "content")

                connection.execute(
                    """
                    INSERT OR REPLACE INTO code_chunks (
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
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        chunk_id,
                        file_path,
                        language,
                        chunk_type,
                        symbol_name,
                        start_line,
                        end_line,
                        commit_sha,
                        content,
                        embedding.tobytes(),
                    ),
                )

                connection.execute(
                    """
                    INSERT INTO code_chunks_fts (
                        chunk_id,
                        file_path,
                        symbol_name,
                        content
                    )
                    VALUES (?, ?, ?, ?)
                    """,
                    (
                        chunk_id,
                        file_path,
                        symbol_name or "",
                        content,
                    ),
                )

            for symbol in symbols:

                connection.execute(
                    """
                    INSERT OR REPLACE INTO symbols (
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
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        self._get_symbol_value(symbol, "symbol_id"),
                        self._get_symbol_value(symbol, "name"),
                        self._get_symbol_value(symbol, "qualified_name"),
                        self._get_symbol_value(symbol, "symbol_type"),
                        self._get_symbol_value(symbol, "file_path"),
                        self._get_symbol_value(symbol, "language"),
                        self._get_symbol_value(symbol, "start_line"),
                        self._get_symbol_value(symbol, "end_line"),
                        self._get_symbol_value(symbol, "commit_sha"),
                    ),
                )

        return {
            "indexed_chunks": len(chunks),
            "indexed_symbols": len(symbols),
            "embedding_dimensions": int(embeddings.shape[1]),
        }

    @staticmethod
    def _extract_identifiers(query: str) -> list[str]:
        """
        Extract possible function, class and variable identifiers.

        Examples:
            verifyToken
            UserController
            get_user_by_id
        """

        identifiers = re.findall(
            r"\b[A-Za-z_$][A-Za-z0-9_$]*\b",
            query,
        )

        stop_words = {
            "where",
            "what",
            "when",
            "which",
            "does",
            "this",
            "that",
            "with",
            "from",
            "have",
            "function",
            "class",
            "file",
            "show",
            "find",
            "the",
            "and",
            "for",
            "how",
            "is",
            "are",
            "can",
        }

        return [
            item
            for item in identifiers
            if item.lower() not in stop_words
        ]

    def _exact_symbol_search(
        self,
        query: str,
        limit: int,
    ) -> list[str]:

        identifiers = self._extract_identifiers(query)

        if not identifiers:
            return []

        results = []

        with self._connect() as connection:

            for identifier in identifiers:

                rows = connection.execute(
                    """
                    SELECT
                        c.chunk_id
                    FROM symbols s
                    JOIN code_chunks c
                        ON c.file_path = s.file_path
                        AND c.start_line <= s.end_line
                        AND c.end_line >= s.start_line
                    WHERE s.name = ?
                    ORDER BY s.start_line
                    LIMIT ?
                    """,
                    (identifier, limit),
                ).fetchall()

                results.extend(row["chunk_id"] for row in rows)

        return list(dict.fromkeys(results))[:limit]

    def _keyword_search(self, query: str, limit: int) -> list[str]:

        tokens = re.findall(
            r"[A-Za-z0-9_]+",
            query,
        )

        if not tokens:
            return []

        fts_query = " OR ".join(
            f'"{token.replace(chr(34), "")}"'
            for token in tokens
        )

        with self._connect() as connection:

            rows = connection.execute(
                """
                SELECT
                    chunk_id
                FROM code_chunks_fts
                WHERE code_chunks_fts MATCH ?
                ORDER BY bm25(code_chunks_fts)
                LIMIT ?
                """,
                (fts_query, limit),
            ).fetchall()

        return [row["chunk_id"] for row in rows]

    def _semantic_search(self, query: str, limit: int) -> list[str]:

        query_embedding = generate_query_embedding(
            query=query,
            model_name=self.model_name,
        )

        results = []

        with self._connect() as connection:

            rows = connection.execute(
                """
                SELECT
                    chunk_id,
                    embedding
                FROM code_chunks
                """
            ).fetchall()

        for row in rows:

            stored_embedding = np.frombuffer(
                row["embedding"],
                dtype=np.float32,
            )

            if stored_embedding.shape != query_embedding.shape:
                continue

            similarity = float(
                np.dot(query_embedding, stored_embedding)
            )

            results.append(
                (row["chunk_id"], similarity)
            )

        results.sort(
            key=lambda item: item[1],
            reverse=True,
        )

        return [
            chunk_id
            for chunk_id, score in results[:limit]
        ]

    @staticmethod
    def _reciprocal_rank_fusion(
        result_lists: dict[str, list[str]],
        k: int = 60,
    ) -> dict[str, dict]:

        combined = {}

        for search_type, chunk_ids in result_lists.items():

            for rank, chunk_id in enumerate(chunk_ids, start=1):

                if chunk_id not in combined:
                    combined[chunk_id] = {
                        "score": 0.0,
                        "matched_by": [],
                    }

                combined[chunk_id]["score"] += 1 / (k + rank)

                combined[chunk_id]["matched_by"].append(
                    search_type
                )

        return combined

    def search(
        self,
        query: str,
        top_k: int = 5,
        candidate_limit: int = 20,
    ) -> list[SearchResult]:

        if not query.strip():
            raise ValueError("Search query cannot be empty.")

        exact_results = self._exact_symbol_search(
            query,
            candidate_limit,
        )

        keyword_results = self._keyword_search(
            query,
            candidate_limit,
        )

        semantic_results = self._semantic_search(
            query,
            candidate_limit,
        )

        ranked_results = self._reciprocal_rank_fusion({
            "exact_symbol": exact_results,
            "keyword": keyword_results,
            "semantic": semantic_results,
        })

        if not ranked_results:
            return []

        sorted_ids = sorted(
            ranked_results,
            key=lambda chunk_id: ranked_results[chunk_id]["score"],
            reverse=True,
        )[:top_k]

        placeholders = ",".join("?" for _ in sorted_ids)

        with self._connect() as connection:

            rows = connection.execute(
                f"""
                SELECT *
                FROM code_chunks
                WHERE chunk_id IN ({placeholders})
                """,
                sorted_ids,
            ).fetchall()

        chunk_lookup = {
            row["chunk_id"]: row
            for row in rows
        }

        final_results = []

        for chunk_id in sorted_ids:

            row = chunk_lookup.get(chunk_id)

            if row is None:
                continue

            ranking = ranked_results[chunk_id]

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
                    score=ranking["score"],
                    matched_by=ranking["matched_by"],
                )
            )

        return final_results