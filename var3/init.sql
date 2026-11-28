CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE documents (
  doc_id text PRIMARY KEY,
  filename text NOT NULL,
  version text NOT NULL,
  fingerprint text NOT NULL,
  access_group text NOT NULL
);

CREATE TABLE chunks (
  doc_id text NOT NULL REFERENCES documents ON DELETE CASCADE,
  chunk_no integer NOT NULL,
  locator text NOT NULL,
  body text NOT NULL,
  embedding vector(384) NOT NULL,
  terms tsvector GENERATED ALWAYS AS (to_tsvector('russian', body)) STORED,
  PRIMARY KEY (doc_id, chunk_no)
);

CREATE INDEX chunks_embedding_hnsw ON chunks USING hnsw (embedding vector_cosine_ops);
CREATE INDEX chunks_terms_gin ON chunks USING gin (terms);
