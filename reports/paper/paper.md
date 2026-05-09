# AI-Driven Crop Yield Prediction Using Multi-Source Agricultural Data

**Authors:** TODO: Author 1 (MIT), Author 2 (MIT)  
**Affiliation:** Massachusetts Institute of Technology, Cambridge, MA  
**Date:** August 2023  
**Corresponding Author:** TODO: email

---

## Abstract

TODO: Write 200–250 word abstract summarizing:
- The research problem (crop yield prediction accuracy at scale)
- The dataset (1,500+ agricultural datasets, weather + soil + management)  
- The methods (5+ ML models, NLP similarity search)  
- The key results (target: ≥25% MAE improvement over baseline)  
- The conclusion and impact

---

## 1. Introduction

### 1.1 Motivation

TODO: Describe the agricultural context and why accurate yield prediction matters
(food security, resource allocation, climate adaptation).

### 1.2 Contributions

This paper makes the following contributions:

1. TODO: Contribution 1
2. TODO: Contribution 2
3. TODO: Contribution 3

### 1.3 Paper Organization

The remainder of this paper is organized as follows: Section 2 reviews related work...
TODO: complete section map.

---

## 2. Related Work

### 2.1 Machine Learning for Crop Yield Prediction

TODO: Survey 8–12 relevant papers. Cite works on random forest, gradient boosting,
and deep learning applied to agricultural yield prediction.

Key references:
- TODO: Citation 1
- TODO: Citation 2

### 2.2 Multi-Source Agricultural Data Integration

TODO: Discuss prior work combining weather, soil, and management data.

### 2.3 NLP in Agricultural Research Retrieval

TODO: Prior work on embedding-based similarity search for scientific literature.

---

## 3. Data

See [docs/methodology.md](../../docs/methodology.md) for full preprocessing details.

### 3.1 Dataset Statistics

| Source | Records | Features | Date Range |
|--------|---------|----------|------------|
| Weather (NOAA CDO) | TODO | TODO | 2010–2023 |
| Soil Sensors | TODO | TODO | 2010–2023 |
| Crop Records (USDA NASS) | TODO | TODO | 2010–2022 |
| Research Corpus | 1,500+ docs | — | — |

### 3.2 Geographic Coverage

TODO: Map showing station/field locations across Minnesota, Iowa, Illinois.

---

## 4. Methods

### 4.1 Feature Engineering

TODO: Describe GDD, SMI, rolling aggregates, lag features (reference equations in methodology.md).

### 4.2 Model Architecture

TODO: Describe each model and hyperparameter selection strategy.

### 4.3 Semantic Similarity Search

TODO: Describe MiniLM embedding pipeline and FAISS IndexFlatIP configuration.

---

## 5. Results

### 5.1 Model Comparison

TODO: Insert Table from reports/model_comparison.csv.

| Model | MAE (kg/ha) | RMSE (kg/ha) | R² |
|-------|------------|-------------|-----|
| OLS (Baseline) | TODO | TODO | TODO |
| Ridge | TODO | TODO | TODO |
| SVR | TODO | TODO | TODO |
| Random Forest | TODO | TODO | TODO |
| HGB | TODO | TODO | TODO |
| **XGBoost** | **TODO** | **TODO** | **TODO** |

### 5.2 Accuracy Improvement

TODO: Report percentage improvement. Target claim: ≥25% reduction in MAE vs. OLS baseline.

### 5.3 Feature Importances

TODO: Discuss top features from XGBoost. Reference Figure `05_xgboost_feature_importance.png`.

### 5.4 Scenario Analysis

TODO: Compare rainfed vs. irrigated yield outcomes. Reference Figure `05_yield_by_scenario.png`.

### 5.5 Similarity Search Performance

TODO: Evaluate retrieval quality (MRR@K, NDCG@K if ground-truth relevance labels available).

---

## 6. Discussion

### 6.1 Key Findings

TODO

### 6.2 Limitations

TODO: Address temporal data leakage, geographic scope, sensor data sparsity.

### 6.3 Practical Implications

TODO

---

## 7. Conclusion

TODO: Summarize contributions, results, and future work in 1–2 paragraphs.

---

## References

TODO: Format in required journal citation style (IEEE, APA, etc.)

---

## Appendix

### A. API Specification

See [docs/api.md](../../docs/api.md).

### B. Hyperparameter Search Grids

TODO: Include complete hyperparameter grids for SVR GridSearchCV and XGBoost tuning.

### C. Data Access

Data access agreements: TODO. Code available at: TODO (GitHub / Zenodo DOI).
