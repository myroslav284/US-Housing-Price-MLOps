# 🏠 US Housing Price Valuation: MLOps, Explainability & GenAI Advisor

[![CI/CD Pipeline](https://github.com/myroslav284/US-Housing-Price-MLOps/actions/workflows/ci.yml/badge.svg)](https://github.com/myroslav284/US-Housing-Price-MLOps/actions/workflows/ci.yml)

* **🌐 Live Interactive App (Streamlit):** https://housing-ui.purpledune-eb1c2648.italynorth.azurecontainerapps.io
* **⚡ Live REST API (Swagger Docs):** https://housing-api.purpledune-eb1c2648.italynorth.azurecontainerapps.io/docs

## 📌 Project Overview
An end-to-end production-grade Machine Learning and MLOps system for forecasting US housing prices (`2012–2023`, 884k+ records across 30 metropolitan areas). It combines strict temporal data splitting (zero future leakage), **MLflow** experiment tracking, **Optuna** hyperparameter optimization, local **SHAP** explainability, a **Groq LLM Real Estate Advisor**, and **Evidently AI** data drift monitoring.

The serving layer is split into two lightweight containers — **FastAPI** (inference + XAI + GenAI) and **Streamlit** (interactive map & dashboard) — tested with `pytest` and built via **GitHub Actions** into **GHCR** for **Azure Container Apps (ACA)**.

---

## 🏗️ Project Architecture & Structure

```text
US-Housing-Price-MLOps/
├── .github/workflows/ci.yml          # CI/CD: pytest -> Docker build (API & UI) -> GHCR
├── data/
│   ├── raw/                          # uscities.csv (HouseTS.csv excluded via .gitignore)
│   └── processed/                    # Parquet splits & engineered features (gitignored)
├── models/
│   ├── champion_model.pkl            # Optuna-tuned LightGBM regressor
│   ├── freq_encoder.pkl              # Train-fitted zipcode frequency mapping
│   └── target_encoder.pkl            # Train-fitted metro target encoder
├── monitoring/
│   └── drift_report.py               # Evidently AI Data & Target Drift HTML generator
├── notebooks/
│   ├── 01_EDA.ipynb                  # Outlier analysis, geo-mapping, census zero audit
│   └── 03_model_arena.ipynb          # 6-model tournament, overfitting & residual diagnostics
├── src/
│   ├── config.py                     # Centralized paths, cutoffs, and outlier thresholds
│   ├── feature_pipeline/             # load.py, preprocess.py, feature_engineering.py
│   ├── training_pipeline/            # model_factory.py, tune.py (Optuna + MLflow)
│   ├── inference_pipeline/           # predict.py (cached artifacts), explain.py (SHAP)
│   └── api/                          # FastAPI app (main.py, schemas.py, llm_agent.py)
├── tests/
│   ├── test_features.py              # 7 unit tests for temporal split, cleaning & leakage
│   └── test_api.py                   # 4 FastAPI integration tests (TestClient)
├── ui/
│   └── app.py                        # Streamlit interactive dashboard & US metro map
├── Dockerfile                        # Lightweight FastAPI container (port 8000)
├── Dockerfile.streamlit              # Lightweight Streamlit UI container (port 8501)
├── requirements.txt                  # Full development & training dependencies
├── requirements-api.txt              # Slim serving dependencies for API container
└── requirements-ui.txt               # Slim frontend dependencies for UI container
```

---

## 🚀 Key Features

* **Zero-Leakage Temporal Pipeline:** Chronological split (`Train: 2012–2019`, `Eval: 2020–2021`, `Holdout: 2022–2023`) stored in **Parquet**, with Frequency & Target Encoders fitted strictly on Train.
* **6-Model Arena & Optuna Tuning:** Benchmarked Ridge, Lasso, Random Forest, XGBoost (`hist`), LightGBM, and CatBoost in **MLflow** (`sqlite:///mlflow.db`), then tuned LightGBM with **Optuna**.
* **Explainable AI (SHAP):** `TreeExplainer` decomposes each valuation into exact dollar contributions vs. the national market baseline (`$340,138`).
* **GenAI Investment Advisor (Groq LLM):** Translates numerical predictions and top-5 positive/negative SHAP drivers into a structured real estate assessment (`en` / `uk`), with resilient deterministic fallback if the API key is absent.
* **Data Drift Monitoring (Evidently AI):** Compares Train (`2012–2019`) against post-pandemic Holdout (`2022–2023`), detecting drift in **24/40 features (60%)** driven by post-2020 housing inflation.
* **Automated Testing & Cloud CI/CD:** 11 `pytest` tests run automatically on every push before building and pushing `api` and `ui` Docker images to **GHCR**.

---

## 📊 Model Performance Highlights

| Model | Eval RMSE ($) | Eval MAE ($) | Eval R² |
| :--- | :---: | :---: | :---: |
| **LightGBM (Optuna Tuned)** | **$67,969** | **$31,674** | **0.9643** |
| LightGBM (Baseline) | $73,968 | $34,886 | 0.9577 |
| CatBoost | $78,309 | $37,302 | 0.9526 |
| XGBoost (`hist`) | $79,163 | $34,486 | 0.9516 |
| Random Forest | $82,841 | $36,973 | 0.9470 |
| Ridge ($L_2$) | $116,730 | $50,006 | 0.8947 |
| Lasso ($L_1$) | $116,786 | $50,174 | 0.8946 |

* **Unbiased Holdout (`2022–2023`):** `RMSE = $119,012`, `MAE = $55,411`, `R² = 0.9223` (under +66% median home price shift).

---

## 🛠️ Technology Stack

* **ML & Data:** LightGBM, XGBoost, CatBoost, Scikit-Learn, Pandas, PyArrow, Category Encoders
* **Tracking, Tuning & Monitoring:** MLflow, Optuna, Evidently AI, pytest
* **Explainability & GenAI:** SHAP (`TreeExplainer`), Groq Cloud API (`openai/gpt-oss-120b`)
* **Serving & UI:** FastAPI, Uvicorn, Pydantic v2, Streamlit, Plotly
* **DevOps & Cloud:** Docker, GitHub Actions, GitHub Container Registry (GHCR), Azure Container Apps, uv

---

## 💻 Setup & Installation (Local Development)

### 1. Clone the repository & configure `.env`:
```bash
git clone https://github.com/myroslav284/US-Housing-Price-MLOps.git
cd US-Housing-Price-MLOps
cp .env.example .env
# Add your GROQ_API_KEY inside .env
```

### 2. Install dependencies:
```bash
uv venv
.venv\Scripts\activate   # Windows (or source .venv/bin/activate on Linux/macOS)
uv pip install -r requirements.txt
```

### 3. Run Tests & Drift Report:
```bash
python -m pytest -v
python -m monitoring.drift_report
```

### 4. Launch FastAPI & Streamlit:
```bash
# Terminal 1: FastAPI backend (Swagger at http://127.0.0.1:8000/docs)
uvicorn src.api.main:app --port 8000

# Terminal 2: Streamlit dashboard (http://localhost:8501)
streamlit run ui/app.py
```

---

## 📡 REST API Usage

### `POST /predict`
**Request:**
```json
{
  "date": "2022-06-30",
  "city_full": "Orlando-Kissimmee-Sanford",
  "zipcode": 32771,
  "median_list_price": 349999.0,
  "median_ppsf": 189.87,
  "median_list_ppsf": 195.53,
  "homes_sold": 282.0,
  "school": 18.0,
  "park": 56.0,
  "Total_Population": 57074.0,
  "Median_Home_Value": 261800.0
}
```

**Response:**
```json
{
  "predicted_price": 370093.06,
  "city_full": "Orlando-Kissimmee-Sanford",
  "zipcode": 32771
}
```

> *Note on Dataset:* Production model and encoders are pre-serialized in `models/`. To retrain from scratch, place `HouseTS.csv` into `data/raw/` (excluded from git due to size) and run `src.feature_pipeline` + `src.training_pipeline.tune`.