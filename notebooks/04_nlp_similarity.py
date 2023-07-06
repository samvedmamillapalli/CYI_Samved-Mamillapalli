# Notebook 04 — NLP Embeddings & Similarity Search

# %% [markdown]
# # 04 — NLP Embedding and Similarity Search (FAISS)
#
# **Purpose**
# - Reproduce the semantic retrieval pipeline used in the research stack.
# - Build/query a FAISS index over research-report text chunks.
#
# **Inputs**
# - Preferred corpus: `data/external/research_reports` (`.txt`/`.md`).
# - Fallback corpus: `docs/` and `reports/paper/` when the preferred corpus is empty.
#
# **Outputs / Artifacts**
# - `data/processed/faiss_index.bin`
# - `data/processed/faiss_index.meta.json`
# - `reports/figures/04_similarity_scores.png`

# %%
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.nlp.report_parser import PlainTextReportParser
from src.nlp.similarity_search import FAISSIndexBuilder, SimilaritySearcher

sns.set_theme(style="whitegrid", palette="muted")
Path("reports/figures").mkdir(parents=True, exist_ok=True)

report_dir = Path("data/external/research_reports")
output_dir = Path("data/processed")
report_dir.mkdir(parents=True, exist_ok=True)
output_dir.mkdir(parents=True, exist_ok=True)

# %%
# Parse corpus with deterministic fallback when external corpus is empty
parser = PlainTextReportParser(chunk_size=800, chunk_overlap=150)
chunks = parser.parse_directory(report_dir)

if not chunks:
    fallback_chunks = []
    for fallback_dir in (Path("docs"), Path("reports/paper")):
        if fallback_dir.exists():
            fallback_chunks.extend(parser.parse_directory(fallback_dir))
    chunks = fallback_chunks

if not chunks:
    raise RuntimeError(
        "No text corpus found for indexing. Add .txt/.md files to data/external/research_reports or docs/reports/paper."
    )

doc_count = len({c.doc_id for c in chunks})
print(f"Parsed {len(chunks)} chunks from {doc_count} documents")
print("First chunk preview:")
print(f"  doc_id={chunks[0].doc_id}  chunk_id={chunks[0].chunk_id}")
print(f"  text[:180]={chunks[0].text[:180]!r}")

# %%
# Build and save FAISS index (uses sentence-transformers or deterministic fallback)
builder = FAISSIndexBuilder()
builder.build(chunks)
builder.save(output_dir)
print(f"Saved FAISS index artifacts to {output_dir}")

# %%
# Load searcher and run representative retrieval queries
searcher = SimilaritySearcher.load(output_dir)

queries = [
    "effect of soil moisture on corn yield in midwestern states",
    "machine learning models for crop yield prediction",
    "drought stress impact on soybean growth",
    "fertilizer efficiency and nitrogen management in wheat",
    "random forest and xgboost for agricultural forecasting",
]

records = []
for query in queries:
    results = searcher.search(query, top_k=5)
    print(f"\nQuery: {query}")
    for rank, r in enumerate(results, start=1):
        print(f"  [{rank}] score={r['score']:.4f} doc={r.get('doc_id')} chunk={r.get('chunk_id')}")
        print(f"      {str(r.get('text', ''))[:120].strip()} ...")
        records.append({"query": query, "rank": rank, **r})

retrieval_df = pd.DataFrame(records)
print("\nRetrieval sample table:")
print(retrieval_df[["query", "rank", "score", "doc_id", "chunk_id"]].head(10).to_string(index=False))

# %%
# Score distribution figure
score_query = "crop yield prediction using machine learning"
score_results = searcher.search(score_query, top_k=50)
scores = [r["score"] for r in score_results]

plt.figure(figsize=(8, 4))
plt.hist(scores, bins=20, color="steelblue", edgecolor="white")
plt.title(f"Similarity Score Distribution\nQuery: {score_query}")
plt.xlabel("Similarity Score (cosine via inner product)")
plt.ylabel("Count")
plt.tight_layout()
plt.savefig("reports/figures/04_similarity_scores.png", dpi=150, bbox_inches="tight")
plt.close()

# %% [markdown]
# ## Reproducibility Notes
# - Retrieval quality metrics requiring labeled relevance sets (e.g., MRR@K/NDCG@K) are not fabricated here; add them only when ground-truth labels are available.
# - This notebook is environment-safe: if sentence-transformers cannot initialize, repository fallback embeddings keep the workflow runnable.
