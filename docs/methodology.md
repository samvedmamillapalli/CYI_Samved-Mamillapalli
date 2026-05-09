# Research Methodology

## Project Overview

**Title:** AI-Driven Crop Yield Prediction Using Multi-Source Agricultural Data  
**Institution:** Massachusetts Institute of Technology (MIT)  
**Period:** January 2023 – August 2023  
**Investigators:** TODO: List principal investigators and their roles

---

## 1. Research Questions

1. Can ensemble machine learning models outperform traditional regression baselines for crop yield prediction?
2. How much does multi-source data integration (weather + soil + management) improve prediction accuracy versus single-source models?
3. Can embedding-based semantic search efficiently surface relevant prior agricultural research at scale?

---

## 2. Data Sources

### 2.1 Weather Data
- **Source:** NOAA Climate Data Online (CDO) API  
- **Dataset:** GHCND (Global Historical Climatology Network – Daily)  
- **Stations:** TODO: list station IDs and geographic coverage  
- **Variables:** TMAX, TMIN, PRCP (precipitation), AWND (average wind speed)  
- **Date Range:** 2010-01-01 – 2023-08-31  
- **Processing:** Paginated API ingestion (1,000 records/page), normalization into station × date format

### 2.2 Soil Sensor Data
- **Source:** In-field IoT sensor arrays  
- **Variables:** depth (cm), moisture (%), temperature (°C), pH, nitrogen, phosphorus, potassium (ppm)  
- **Collection Frequency:** TODO (e.g., hourly, daily)  
- **Number of Sensors / Fields:** TODO

### 2.3 Crop Performance Records
- **Source:** USDA NASS QuickStats API + local farm records (CSV)  
- **Variables:** crop type, planting/harvest dates, yield (kg/ha), irrigation method, fertilizer application (kg/ha)  
- **Crops:** Corn, Soybeans, Wheat  
- **States:** Minnesota, Iowa, Illinois (FIPS: TODO)  
- **Seasons:** 2010 – 2022

### 2.4 Research Literature Corpus
- **Sources:** TODO (e.g., AgriXiv, USDA NASS reports, peer-reviewed PDFs)  
- **Volume:** 1,500+ documents  
- **Format:** Plain text and PDF  
- **Processing:** Sliding-window chunking (800 chars, 150 overlap), sentence-transformer embeddings

---

## 3. Data Preprocessing

### 3.1 Cleaning
- **Out-of-range clipping:** Domain-specific bounds applied per variable (see `src/preprocessing/cleaner.py`)
- **Missing value handling:** Linear interpolation for gaps ≤ 3 time steps; rows with >50% nulls dropped
- **Duplicate removal:** Deduplicated on (field_id, timestamp) composite key

### 3.2 Feature Engineering
| Feature | Formula | Source |
|---------|---------|--------|
| Growing Degree Days (GDD) | $\text{GDD} = \max(0,\, \frac{T_{max} + T_{min}}{2} - T_{base})$ where $T_{base}=10°C$, $T_{cap}=30°C$ | Weather |
| Cumulative GDD | Rolling cumsum grouped by (field_id, season) | Derived |
| Rolling 7/14/30-day temperature mean | Window aggregates | Weather |
| Rolling precipitation sum | Window aggregates | Weather |
| Soil Moisture Index (SMI) | $\text{SMI} = \frac{\theta - \theta_{wp}}{\theta_{fc} - \theta_{wp}}$ clamped to [0, 1] | Soil |
| Irrigation flag | Binary: 0 = rainfed, 1 = any irrigation method | Management |
| Fertilizer efficiency | $\eta_{fert} = \frac{Y}{F_{kg/ha}}$ | Management |
| Lag features (1/7/30 days) | Shifted values per group | All |

### 3.3 Normalization
- Numeric features: `StandardScaler` (zero mean, unit variance)
- Categorical features: `OneHotEncoder` (handle_unknown='ignore')
- Pipeline persisted to `models/artifacts/normalizer.pkl`

### 3.4 Train / Test Split
- **Ratio:** 80% train / 20% test  
- **Strategy:** Random split (random_state=42)  
- **TODO:** Consider temporal split to prevent data leakage across seasons

---

## 4. Models

| Model | Key Hyperparameters | Library |
|-------|-------------------|---------|
| OLS Linear Regression | — | scikit-learn |
| Ridge Regression | Alpha via `RidgeCV`, alphas=[0.01, 0.1, 1.0, 10.0, 100.0] | scikit-learn |
| Support Vector Regression | kernel='rbf', C=1.0, epsilon=0.1 | scikit-learn |
| Random Forest | n_estimators=300, max_depth=None, random_state=42 | scikit-learn |
| Histogram Gradient Boosting | max_iter=200, learning_rate=0.05, random_state=42 | scikit-learn |
| XGBoost | n_estimators=300, learning_rate=0.05, early_stopping_rounds=20 | xgboost |

---

## 5. Evaluation

### 5.1 Metrics
$$\text{MAE} = \frac{1}{n}\sum_{i=1}^{n}|y_i - \hat{y}_i|$$

$$\text{RMSE} = \sqrt{\frac{1}{n}\sum_{i=1}^{n}(y_i - \hat{y}_i)^2}$$

$$R^2 = 1 - \frac{\sum(y_i - \hat{y}_i)^2}{\sum(y_i - \bar{y})^2}$$

$$\text{MAPE} = \frac{1}{n}\sum_{i=1}^{n}\left|\frac{y_i - \hat{y}_i}{y_i}\right| \times 100\%$$

### 5.2 Cross-Validation
- 5-fold cross-validation on the training set for all models
- XGBoost additionally uses early stopping on a hold-out validation split (20% of train)

---

## 6. NLP Similarity Search

- **Embedding model:** `sentence-transformers/all-MiniLM-L6-v2` (384 dimensions)
- **Normalization:** L2-normalized embeddings enable cosine similarity via dot product
- **Index:** FAISS `IndexFlatIP` (exact nearest-neighbor, no approximation)
- **Retrieval:** Top-K query results with associated metadata (doc_id, year, DOI, title)
- **Capacity:** Designed for 5,000,000 query requests; see `src/api/middleware/rate_limiter.py`

---

## 7. System Architecture

```
Ingestion Layer  ──►  Preprocessing  ──►  Feature Store (PostgreSQL)
                                                  │
                       ML Models  ◄───────────────┤
                       FAISS Index ◄──────────────┘
                              │
                         FastAPI (4 workers, rate-limited)
                              │
                       External Clients (5M+ requests)
```

---

## 8. Results

TODO: Fill in final results after running notebooks 03 and 05.

| Model | MAE (kg/ha) | RMSE (kg/ha) | R² |
|-------|------------|-------------|-----|
| OLS | TODO | TODO | TODO |
| Ridge | TODO | TODO | TODO |
| SVR | TODO | TODO | TODO |
| Random Forest | TODO | TODO | TODO |
| HGB | TODO | TODO | TODO |
| XGBoost | **TODO** | **TODO** | **TODO** |

**Key finding:** TODO — target ≥25% MAE improvement over OLS baseline.

---

## 9. Limitations & Future Work

- TODO: Address temporal data leakage risk (use chronological split)
- TODO: Expand geographic coverage beyond 3 states
- TODO: Incorporate satellite imagery (NDVI) as additional feature
- TODO: Validate on out-of-sample growing seasons (2023)
- TODO: Investigate model uncertainty quantification for risk assessment

---

## References

TODO: Add citations in required journal format.
