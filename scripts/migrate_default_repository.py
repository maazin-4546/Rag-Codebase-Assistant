import os
import uuid

from pathlib import Path
from dotenv import load_dotenv

from rag_assistant.database.connection import (get_connection)
from rag_assistant.database.schema import (initialize_database)


load_dotenv()


def migrate_default_repository():

    repository_path = os.getenv("REPOSITORY_PATH")

    if not repository_path:
        raise ValueError("REPOSITORY_PATH is missing from .env.")

    repository_path = Path(repository_path).resolve()

    if not repository_path.is_dir():
        raise NotADirectoryError("Configured repository directory does not exist.")

    initialize_database()

    with get_connection() as connection:

        with connection.cursor() as cursor:

            cursor.execute(
                """
                SELECT repository_id
                FROM repositories
                WHERE repository_id = 'default'
                """
            )

            existing = cursor.fetchone()

            if not existing:

                print(
                    "No default repository found. "
                    "Migration is not required."
                )
                return

            new_repository_id = str(uuid.uuid4())

            cursor.execute(
                """
                INSERT INTO repositories (
                    repository_id,
                    repository_url,
                    local_path,
                    default_branch,
                    status
                )
                VALUES (%s, NULL, %s, 'main', 'READY')
                """,
                (
                    new_repository_id,
                    str(repository_path),
                ),
            )

            tables = [
                "indexing_runs",
                "code_files",
                "code_chunks",
                "symbols",
                "symbol_references",
                "dependency_edges",
                "history_items",
            ]

            for table in tables:

                cursor.execute(
                    f"""
                    UPDATE {table}
                    SET repository_id = %s
                    WHERE repository_id = 'default'
                    """,
                    (new_repository_id,),
                )

            cursor.execute(
                """
                DELETE FROM repositories
                WHERE repository_id = 'default'
                """
            )

        connection.commit()

    print("Default repository migrated successfully.")
    print(f"New repository ID: {new_repository_id}")
    print(f"Repository path: {repository_path}")


if __name__ == "__main__":
    migrate_default_repository()