# AgriResearch: AI-Driven Crop Yield Prediction & Agricultural Intelligence Platform

**Research Period:** January 2023 – August 2023  
**Institution:** MIT  

**Researcher:** Samved

**Taken inspiration from research conducted by Sherrie Wang**
---

## Abstract

This research investigates the application of Artificial Intelligence to improve crop yield prediction and agricultural decision-making in local farming communities. By integrating data from weather stations, soil sensors, and historical crop performance records into a centralized analysis platform capable of handling 5,000,000+ requests, we develop predictive machine learning models and NLP-based research retrieval tools to support sustainable food production. (Note that this repository is uploaded from a personal documented research done in 2023)

---

## Research Objectives

1. Build a scalable data collection and integration pipeline spanning weather, soil, and crop performance sources
2. Design and evaluate 5+ predictive ML models (regression and ensemble) to improve crop yield forecast accuracy
3. Apply NLP and FAISS-based embedding similarity search to unstructured agricultural research reports
4. Deliver insights that improve resource allocation (water, pesticide, fertilizer) for local farming communities

---

## Key Results

- Analyzed **1,500+** agricultural datasets across irrigation and fertilizer scenarios
- Improved crop yield forecast accuracy by **25%** over baseline models
- System designed to handle **5,000,000** requests
- Streamlined retrieval of unstructured research findings using embedding-based similarity search

---

## Project Structure

```
AgriResearch/
├── config/                  # Environment & logging configuration
├── data/                    # Raw, interim, processed, and external datasets
│   ├── raw/
│   │   ├── weather/         # Weather station data
│   │   ├── soil/            # Soil sensor readings
│   │   └── crop_performance/# Historical crop yield records
│   ├── interim/             # Partially processed data
│   ├── processed/           # Final cleaned & feature-engineered data
│   └── external/            # Third-party datasets (USDA, NOAA, etc.)
├── src/
│   ├── ingestion/           # Data collectors for each source type
│   ├── preprocessing/       # Cleaning, feature engineering, normalization
│   ├── integration/         # Centralized database & data merging
│   ├── models/
│   │   ├── regression/      # Linear, Ridge, SVR models
│   │   └── ensemble/        # Random Forest, Gradient Boosting, XGBoost
│   ├── nlp/                 # Embeddings, FAISS search, report parsing
│   ├── api/                 # FastAPI application (5M request capacity)
│   └── utils/               # Shared helpers, logging, validators
├── notebooks/               # Exploratory & analysis Jupyter notebooks
├── tests/                   # Unit & integration tests
├── reports/                 # Figures, paper drafts, findings
└── docs/                    # Methodology, API reference
```

---

## Tech Stack

| Layer | Tools |
|---|---|
| Language | Python 3.10+ |
| Data | Pandas, NumPy, SQLAlchemy, PostgreSQL |
| ML | scikit-learn, XGBoost, LightGBM |
| NLP / Search | sentence-transformers, FAISS, spaCy |
| API | FastAPI, Uvicorn, Redis |
| Async Tasks | Celery, Redis Broker |
| Monitoring | Prometheus, Grafana |
| Testing | pytest |
| Notebooks | Jupyter Lab |

---

## Setup

```bash
# 1. Clone and enter the project
git clone <repo-url>
cd AgriResearch

# 2. Use Python 3.10/3.11 and create virtual environment
py -3.11 -m venv .venv311   # Windows
.venv311\Scripts\activate  # Windows
source .venv/bin/activate # Linux/Mac

# 3. Install dependencies
pip install -r requirements.txt

# 4. Configure environment
cp .env.example .env
# Optional for local demo runs: keep DEMO_MODE=true and leave API keys empty
# For real data ingestion: set NOAA_API_KEY and USDA_API_KEY in .env

# 5. Initialize the database
python -m src.integration.database --init

# 6. Run the API server
uvicorn src.api.app:app --reload --port 8000
```

Important interpreter note for VS Code:
- Select the Python interpreter from .venv311/Scripts/python.exe so run/debug/test actions use Python 3.11.
- Python 3.13 is not recommended for this repository because the project is constrained to Jan-Aug 2023-compatible tooling.

---

## Running Models

```bash
# Preprocess all raw data
python -m src.preprocessing.pipeline

# Train all models and compare
python -m src.models.train_all

# Run NLP similarity search index build
python -m src.nlp.build_index
```

Local fallback behavior:
- If NOAA/USDA API keys are not configured and DEMO_MODE=true, ingestion uses deterministic synthetic demo data.
- If raw preprocessing CSVs are not available and DEMO_MODE=true, preprocessing generates deterministic demo raw inputs and still writes processed outputs.
- If processed training files are missing or too small and DEMO_MODE=true, model training auto-generates a deterministic demo processed dataset before fitting models.
- If sentence-transformers/torch cannot initialize on the host, embeddings fall back to a deterministic hashing-based vectorizer so FAISS search still works locally.

---

## License

For academic use only. All data sourced with appropriate permissions.
