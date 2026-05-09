# API Reference

Base URL (development): `http://localhost:8000`  
Base URL (production): `https://TODO_YOUR_DOMAIN`

All endpoints return JSON. Authentication is not yet implemented (single-user research deployment).

---

## Data Endpoints

### `GET /data/summary`
Returns aggregate statistics for all centralized data sources.

**Response:**
```json
{
  "weather_records": 1250000,
  "soil_readings": 380000,
  "crop_records": 42000,
  "report_chunks": 18500
}
```

---

### `GET /data/weather`
Paginated weather record retrieval.

**Query Parameters:**
| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `station_id` | string | — | Filter by NOAA station ID |
| `start_date` | string (YYYY-MM-DD) | — | Start of date range |
| `end_date` | string (YYYY-MM-DD) | — | End of date range |
| `limit` | integer | 100 | Max records returned (1–1000) |
| `offset` | integer | 0 | Pagination offset |

---

### `GET /data/soil`
Paginated soil sensor record retrieval.

**Query Parameters:**
| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `field_id` | string | — | Filter by field ID |
| `sensor_id` | string | — | Filter by sensor ID |
| `limit` | integer | 100 | Max records returned |
| `offset` | integer | 0 | Pagination offset |

---

### `GET /data/crops`
Paginated crop performance record retrieval.

**Query Parameters:**
| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `crop_type` | string | — | e.g., CORN, WHEAT, SOYBEANS |
| `season` | integer | — | Growing season year |
| `limit` | integer | 100 | Max records returned |
| `offset` | integer | 0 | Pagination offset |

---

## Prediction Endpoints

### `POST /predictions/yield`
Predict crop yield using the trained XGBoost model.

**Request Body:**
```json
{
  "crop_type": "CORN",
  "temperature_c_mean": 22.5,
  "precipitation_mm_sum": 450.0,
  "gdd_cumulative": 1850.0,
  "soil_moisture_index": 0.65,
  "is_irrigated": 1,
  "fertilizer_kg_per_ha": 120.0
}
```

**Response:**
```json
{
  "predicted_yield_kg_per_ha": 9250.5,
  "model_version": "xgboost_v1",
  "confidence_interval": null
}
```

**Errors:**
- `422 Unprocessable Entity` — missing or invalid input fields
- `503 Service Unavailable` — model artifact not found

---

## Search Endpoints

### `POST /search/reports`
Semantic similarity search over the research report corpus.

**Request Body:**
```json
{
  "query": "effect of drought stress on corn yield",
  "top_k": 5
}
```

**Constraints:** `top_k` must be between 1 and 20.

**Response:**
```json
{
  "query": "effect of drought stress on corn yield",
  "results": [
    {
      "score": 0.8712,
      "doc_id": "usda_report_2019",
      "chunk_id": 3,
      "text": "Drought stress during the silking stage...",
      "metadata": {
        "title": "USDA Crop Yield Report 2019",
        "year": 2019,
        "doi": "10.1000/xyz.2019"
      }
    }
  ]
}
```

**Errors:**
- `422 Unprocessable Entity` — invalid `top_k` or missing `query`
- `503 Service Unavailable` — FAISS index not loaded

---

## Rate Limiting

Requests are rate-limited per IP address using a sliding window algorithm.

- **Default limit:** Configurable via `API_RATE_LIMIT` environment variable
- **Response on exceed:** `429 Too Many Requests` with `Retry-After` header
- **System capacity:** Designed for 5,000,000 total requests

---

## Running the API

```bash
# Development
uvicorn src.api.app:create_app --factory --host 0.0.0.0 --port 8000 --reload

# Production (4 workers)
uvicorn src.api.app:create_app --factory --host 0.0.0.0 --port 8000 --workers 4
```
