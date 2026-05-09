# Notebook 04 — NLP & Similarity Search
# Builds a FAISS index from research reports and demos semantic queries.

# %% [markdown]
# # 04 — NLP Embedding & Similarity Search
#
# Demonstrates the semantic similarity pipeline used to retrieve
# relevant prior research from 1,500+ agricultural datasets and reports:
#
#   1. Parse raw `.txt` / `.pdf` reports into sliding-window chunks
#   2. Generate `all-MiniLM-L6-v2` (384-dim) embeddings per chunk
#   3. Build a FAISS `IndexFlatIP` index (cosine similarity via L2 norm)
#   4. Run example queries and inspect top-K results

# %% [code]
import json
from pathlib import Path
import pandas as pd

from src.nlp.report_parser import PlainTextReportParser
from src.nlp.embeddings    import EmbeddingGenerator
from src.nlp.similarity_search import FAISSIndexBuilder, SimilaritySearcher

REPORT_DIR = Path("data/external/research_reports")
INDEX_DIR  = Path(str(__import__("config").settings.FAISS_INDEX_PATH))

REPORT_DIR.mkdir(parents=True, exist_ok=True)
INDEX_DIR.mkdir(parents=True, exist_ok=True)

# %% [markdown]
# ## Step 1 — Parse reports into chunks
#
# Each `.txt` file in `data/external/research_reports/` is chunked
# with an 800-character window and 150-character overlap.

# %% [code]
parser = PlainTextReportParser(chunk_size=800, chunk_overlap=150)
chunks = parser.parse_directory(REPORT_DIR)
print(f"Parsed {len(chunks)} chunks from {len(set(c.doc_id for c in chunks))} documents")

# Preview first chunk
if chunks:
    c0 = chunks[0]
    print(f"\nDoc: {c0.doc_id}  Chunk: {c0.chunk_id}")
    print(f"Metadata: {c0.metadata}")
    print(f"Text[:200]: {c0.text[:200]}")

# %% [markdown]
# ## Step 2 — Generate embeddings
#
# Uses `sentence-transformers/all-MiniLM-L6-v2`.  
# Embeddings are L2-normalized so `IndexFlatIP` gives cosine similarity.

# %% [code]
generator = EmbeddingGenerator()
print(f"Embedding model: {generator.model_name}  dim={generator.embedding_dim}")

embeddings = generator.embed_chunks(chunks)
print(f"Embeddings shape: {embeddings.shape}  dtype: {embeddings.dtype}")

# %% [markdown]
# ## Step 3 — Build and save FAISS index

# %% [code]
builder = FAISSIndexBuilder()
index   = builder.build(embeddings, chunks)
builder.save(index, chunks, INDEX_DIR)
print(f"Index saved to {INDEX_DIR}")

# %% [markdown]
# ## Step 4 — Run example queries

# %% [code]
searcher = SimilaritySearcher()
searcher.load(INDEX_DIR)

EXAMPLE_QUERIES = [
    "effect of soil moisture on corn yield in Midwest",
    "machine learning models for crop yield prediction",
    "drought stress impact on soybean growth",
    "nitrogen fertilizer efficiency in wheat cultivation",
    "random forest regression for agricultural forecasting",
]

for query in EXAMPLE_QUERIES:
    print(f"\nQuery: {query!r}")
    results = searcher.search(query, top_k=3)
    for rank, r in enumerate(results, 1):
        print(f"  [{rank}] score={r['score']:.4f}  doc={r['doc_id']}  "
              f"chunk={r['chunk_id']}")
        print(f"       {r['text'][:120].strip()} ...")

# %% [code]
# ---- Distribution of similarity scores -------------------------- #
import matplotlib.pyplot as plt
import numpy as np

query = "crop yield prediction using machine learning"
results_all = searcher.search(query, top_k=50)
scores = [r["score"] for r in results_all]

plt.figure(figsize=(8, 4))
plt.hist(scores, bins=20, color="steelblue", edgecolor="white")
plt.title(f"Similarity Score Distribution\nQuery: {query!r}")
plt.xlabel("Cosine Similarity Score")
plt.ylabel("Count")
plt.tight_layout()
plt.savefig("reports/figures/04_similarity_scores.png", dpi=150)
plt.show()
