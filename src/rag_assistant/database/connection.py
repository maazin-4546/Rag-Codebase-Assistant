import os
import psycopg

from dotenv import load_dotenv
from pgvector.psycopg import register_vector
from psycopg.rows import dict_row

load_dotenv()

def get_connection(
    database_url: str | None = None,
    register_vector_type: bool = True,
):

    connection_string = (
        database_url
        or os.getenv("DATABASE_URL")
    )

    if not connection_string:
        raise ValueError(
            "DATABASE_URL is missing. "
            "Configure your Neon PostgreSQL connection "
            "string in the .env file."
        )

    connection = psycopg.connect(
        connection_string,
        row_factory=dict_row,
    )

    if register_vector_type:
        register_vector(connection)

    return connection