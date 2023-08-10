-- 001_pgvector_report_embeddings.sql
-- PostgreSQL migration for persistent vector-table representation.
-- Intended for PostgreSQL 14+ with pgvector extension available.

CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS report_embeddings (
    id SERIAL PRIMARY KEY,
    doc_id VARCHAR(256) NOT NULL,
    chunk_id INTEGER NOT NULL,
    embedding_model VARCHAR(128) NOT NULL,
    embedding_dim INTEGER NOT NULL,
    embedding VECTOR(384) NOT NULL,
    source_backend VARCHAR(32) NOT NULL DEFAULT 'faiss',
    chunk_metadata_json JSONB,
    created_at TIMESTAMP WITHOUT TIME ZONE DEFAULT NOW(),
    CONSTRAINT uq_report_embedding_doc_chunk_model
        UNIQUE (doc_id, chunk_id, embedding_model)
);

CREATE INDEX IF NOT EXISTS ix_report_embedding_doc_chunk
    ON report_embeddings (doc_id, chunk_id);

CREATE INDEX IF NOT EXISTS ix_report_embedding_model
    ON report_embeddings (embedding_model);

-- Cosine-optimized ANN index for pgvector.
-- Tune lists based on corpus size and query profile.
CREATE INDEX IF NOT EXISTS ix_report_embeddings_vector_cosine
    ON report_embeddings USING ivfflat (embedding vector_cosine_ops)
    WITH (lists = 100);
