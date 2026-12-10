import os
import uuid
from typing import List, Dict

import psycopg
from pgvector.psycopg import register_vector
from psycopg import sql

import embed_anything
from embed_anything import EmbedData, EmbeddingModel, WhichModel
from embed_anything.vectordb import Adapter

# Map the metric names used by the Adapter interface to the pgvector
# operator class and distance operator for each similarity metric.
_METRICS = {
    "cosine": ("vector_cosine_ops", "<=>"),
    "euclidean": ("vector_l2_ops", "<->"),
    "l2": ("vector_l2_ops", "<->"),
    "inner_product": ("vector_ip_ops", "<#>"),
    "ip": ("vector_ip_ops", "<#>"),
}


class FlooPostgresAdapter(Adapter):
    """
    Adapter class for interacting with [Floo](https://getfloo.com/) managed
    Postgres with the pgvector extension enabled.

    Floo runs production web apps with managed Postgres, so the same database
    that backs your app can store and search EmbedAnything embeddings: no
    separate vector database to provision or pay for.
    """

    def __init__(self, conninfo: str):
        """
        Initializes a new instance of the FlooPostgresAdapter class.

        Args:
            conninfo: A Postgres connection string for the Floo database,
                e.g. "postgresql://user:password@host:5432/dbname". Floo apps
                receive this as the DATABASE_URL environment variable.
        """
        self.conninfo = conninfo
        self.conn = psycopg.connect(conninfo, autocommit=True)
        self.conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        register_vector(self.conn)
        self.table_name = None
        self.metric = "cosine"

    def create_index(
        self,
        dimension: int,
        metric: str = "cosine",
        index_name: str = "embed-anything",
        **kwargs,
    ):
        if metric not in _METRICS:
            raise ValueError(
                f"Unsupported metric {metric!r}; expected one of {sorted(_METRICS)}"
            )
        self.table_name = index_name
        self.metric = metric
        ops_class, _ = _METRICS[metric]
        table = sql.Identifier(index_name)
        self.conn.execute(
            sql.SQL(
                "CREATE TABLE IF NOT EXISTS {} ("
                "id uuid PRIMARY KEY, "
                "embedding vector({}), "
                "text text, "
                "file_name text, "
                "modified text, "
                "created text)"
            ).format(table, sql.Literal(dimension))
        )
        self.conn.execute(
            sql.SQL(
                "CREATE INDEX IF NOT EXISTS {} ON {} "
                "USING hnsw (embedding {})"
            ).format(
                sql.Identifier(f"{index_name}_embedding_idx"),
                table,
                sql.Identifier(ops_class),
            )
        )

    def delete_index(self, index_name: str):
        self.conn.execute(
            sql.SQL("DROP TABLE IF EXISTS {}").format(sql.Identifier(index_name))
        )
        if self.table_name == index_name:
            self.table_name = None

    def convert(self, embeddings: List[EmbedData]) -> List[Dict]:
        rows = []
        for embedding in embeddings:
            rows.append(
                {
                    "id": str(uuid.uuid4()),
                    "embedding": embedding.embedding,
                    "text": embedding.text,
                    "file_name": embedding.metadata["file_name"],
                    "modified": embedding.metadata["modified"],
                    "created": embedding.metadata["created"],
                }
            )
        return rows

    def upsert(self, data: List[Dict]):
        rows = self.convert(data)
        with self.conn.cursor() as cur:
            cur.executemany(
                sql.SQL(
                    "INSERT INTO {} (id, embedding, text, file_name, modified, created) "
                    "VALUES (%(id)s, %(embedding)s, %(text)s, %(file_name)s, "
                    "%(modified)s, %(created)s) "
                    "ON CONFLICT (id) DO UPDATE SET "
                    "embedding = EXCLUDED.embedding, text = EXCLUDED.text, "
                    "file_name = EXCLUDED.file_name, modified = EXCLUDED.modified, "
                    "created = EXCLUDED.created"
                ).format(sql.Identifier(self.table_name)),
                rows,
            )

    def query(self, query_vector: List[float], limit: int = 5) -> List[Dict]:
        """Return the rows nearest to query_vector under the index metric."""
        _, operator = _METRICS[self.metric]
        with self.conn.cursor() as cur:
            cur.execute(
                sql.SQL(
                    "SELECT text, file_name, embedding {} %s::vector AS distance "
                    "FROM {} ORDER BY distance LIMIT %s"
                    # operator comes from the fixed _METRICS table above
                ).format(sql.SQL(operator), sql.Identifier(self.table_name)),
                (query_vector, limit),
            )
            return [
                {"text": text, "file_name": file_name, "distance": float(distance)}
                for text, file_name, distance in cur.fetchall()
            ]


def main():
    adapter = FlooPostgresAdapter(os.environ["DATABASE_URL"])
    adapter.create_index(dimension=384)

    model = EmbeddingModel.from_pretrained_hf(
        WhichModel.Bert, model_id="sentence-transformers/all-MiniLM-L12-v2"
    )

    embed_anything.embed_file(
        "test_files/attention.pdf",
        embedder=model,
        adapter=adapter,
    )

    query_vector = embed_anything.embed_query(
        ["What is attention"], embedder=model
    )[0].embedding

    for result in adapter.query(query_vector, limit=2):
        print(result["text"])


if __name__ == "__main__":
    main()
