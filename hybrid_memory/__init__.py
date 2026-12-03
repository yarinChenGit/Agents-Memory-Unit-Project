"""Hybrid memory unit: BM25 + dense + feature-neuron SNN, fused by RRF,
reranked by a cross-encoder, with a SQLite pointer table that maps every
permanent chunk_id back to its source (file, byte range, section, hash, text)."""
