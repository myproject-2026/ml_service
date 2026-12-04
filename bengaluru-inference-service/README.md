# bengaluru-inference-service

Standalone Python FastAPI inference service and scikit-learn training CLI for Bengaluru house price prediction (`₹ lakh`), designed for a CPU-only Ubuntu EC2 instance (`t3.micro`).

## Deployment Target

- **EC2 instance**: `ml_service` (`i-008a027790c5a7287`)
- **Region**: `us-east-2` (Ohio)
- **Instance type**: `t3.micro`
- **IAM role**: `house-price-predictor-ec2` (used automatically by `boto3`; no hard-coded AWS credentials)
- **Private API URL**: `http://172.31.5.138:8001`
- **Private S3 bucket**: `bengaluru-house-price-models-433550146246-us-east-2-an`

---

## Project Structure

```text
bengaluru-inference-service/
├── .env.example
├── .gitignore
├── README.md
├── pytest.ini
├── requirements.txt
├── app/
│   ├── __init__.py
│   ├── config.py
│   ├── main.py
│   ├── model_loader.py
│   └── schemas.py
├── training/
│   ├── __init__.py
│   └── train.py
└── tests/
    ├── __init__.py
    ├── conftest.py
    └── test_api.py
```

---

## API Endpoints

1. `GET /health`
   - Returns `200 OK` (`{"status": "ok", "model_version": "v1"}`) when `model.joblib` and `metadata.json` are loaded.
   - Returns `503 Service Unavailable` when prediction is unavailable.
2. `GET /localities`
   - Returns `{"localities": [...], "model_version": "v1"}` read from the loaded model's `metadata.json`.
   - Returns `503 Service Unavailable` if metadata is not loaded.
3. `POST /predict`
   - Request JSON:
     ```json
     {"location": "Whitefield", "area_sqft": 1450, "bhk": 3, "bathrooms": 2}
     ```
   - Response JSON (`200 OK`):
     ```json
     {"price_lakh": 92.45, "model_version": "v1"}
     ```
   - Returns `422 Unprocessable Entity` for invalid inputs (e.g., non-positive area/BHK/bathrooms, non-integer BHK/bathrooms, missing fields) or an unsupported locality.
   - Returns `503 Service Unavailable` when the model is unavailable.

---

## Ubuntu EC2 Setup & Running on Port 8001 (`ml_service`)

Run these commands on `ml_service` inside the `bengaluru-inference-service` directory:

```bash
sudo apt-get update && sudo apt-get install -y python3-venv python3-pip
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt

cp .env.example .env
export MODEL_S3_URI="s3://bengaluru-house-price-models-433550146246-us-east-2-an/models/bengaluru/v1/model.joblib"
export MODEL_VERSION="v1"
export AWS_REGION="us-east-2"

uvicorn app.main:app --host 0.0.0.0 --port 8001 --workers 1
```

> **Note for `t3.micro` (1 GB RAM):** Using `--workers 1` keeps only a single copy of the model and metadata in memory and avoids bucket listing by fetching only the exact `model.joblib` and sibling `metadata.json` S3 object keys.

---

## Testing with `curl`

### From `ml_service` itself (`localhost`)

```bash
curl -i http://127.0.0.1:8001/health

curl -s http://127.0.0.1:8001/localities

curl -s -X POST http://127.0.0.1:8001/predict \
  -H "Content-Type: application/json" \
  -d '{"location":"Whitefield","area_sqft":1450,"bhk":3,"bathrooms":2}'
```

### From the existing web app EC2 instance (private network)

Ensure the `ml_service` security group allows inbound TCP port `8001` from the web app EC2 instance's security group or private IP:

```bash
curl -i http://172.31.5.138:8001/health

curl -s http://172.31.5.138:8001/localities

curl -s -X POST http://172.31.5.138:8001/predict \
  -H "Content-Type: application/json" \
  -d '{"location":"Whitefield","area_sqft":1450,"bhk":3,"bathrooms":2}'
```

---

## Running Automated Tests (Offline / Local Model)

```bash
source .venv/bin/activate
pytest -v
```

To run the API locally against trusted local artifacts without S3:

```bash
LOCAL_MODEL_DIR=./artifacts MODEL_VERSION=v1 uvicorn app.main:app --host 127.0.0.1 --port 8001
```

*(Only load `model.joblib` from trusted local paths or your private S3 bucket, as joblib deserializes Python objects.)*

---

## Training CLI & Future S3 Upload (`module2/v1/`)

### Preprocessing & Evaluation Rules in `training/train.py`

- **Features & target**: Uses `location`, `total_sqft` (`area_sqft`), `size` (`bhk`), and `bath` (`bathrooms`) to predict `price` in `₹ lakh`.
- **Area ranges (`total_sqft`)**: Plain numbers (e.g., `"1056"`) parse to `float`; ranges (e.g., `"2100 - 2850"`) convert to their arithmetic midpoint (`2475.0`); non-sqft unit strings (e.g., `"34.46Sq. Meter"`) become `NaN` and are dropped.
- **Missing values**: Rows missing `location`, `area_sqft`, `bhk`, or `price` (or with non-positive values) are dropped. Missing or non-positive `bath` values are imputed with the **training-split median** via `SimpleImputer(strategy="median")` inside the pipeline.
- **Leakage prevention & evaluation**: Train/test split runs before fitting `SimpleImputer`, `StandardScaler`, and `OneHotEncoder(handle_unknown="ignore")`. Held-out `MAE` in `₹ lakh` (plus RMSE and R²) is printed and saved to `metadata.json`.
- **S3 upload safety**: `model.joblib` and `metadata.json` are always saved locally first (`--output-dir`, default `./artifacts`). If `--output-s3` upload fails, local files remain preserved on disk.

### Train and Upload to `models/bengaluru/module2/v1/`

The initial deployment remains on `models/bengaluru/v1/` until `MODEL_S3_URI` is explicitly changed. To train and upload a future model to the `module2/v1/` prefix:

```bash
source .venv/bin/activate
python -m training.train \
  --dataset /path/to/Bengaluru_House_Data.csv \
  --output-dir ./artifacts_module2_v1 \
  --model-version module2-v1 \
  --aws-region us-east-2 \
  --output-s3 s3://bengaluru-house-price-models-433550146246-us-east-2-an/models/bengaluru/module2/v1/
```

---

## Existing S3 `v1` Artifact Compatibility Checklist

Because this standalone repository was generated without direct read access to your private S3 bucket (`bengaluru-house-price-models-433550146246-us-east-2-an`) or the code that produced `models/bengaluru/v1/`, `app/model_loader.py` includes defensive adapters for common scikit-learn and metadata conventions (`feature_names_in_`, `total_sqft`/`bath` vs `area_sqft`/`bathrooms`, `localities`/`locations`/`data_columns`, direct estimator vs dict wrapper). Before cutting over traffic, verify these details on `ml_service`:

1. **Package version alignment**: `scikit-learn`, `joblib`, `pandas`, and `numpy` versions in `.venv` can unpickle `models/bengaluru/v1/model.joblib` cleanly without breaking internal estimator attributes.
2. **Artifact wrapper shape**: Whether `model.joblib` stores a direct estimator/`Pipeline` or a `dict` (and if a `dict`, whether the model key is `pipeline`, `model`, or `estimator`).
3. **Input feature schema**: Whether the existing `v1` model expects a pandas DataFrame with `total_sqft`/`bath`/`bhk`/`location` (or `area_sqft`/`bathrooms`), or a legacy pre-encoded vector matching `data_columns`.
4. **Metadata keys**: Whether `models/bengaluru/v1/metadata.json` stores the locality list under `"localities"`, `"locations"`, `"supported_localities"`, or `"data_columns"`.
5. **Target scale & preprocessing parity**: Confirm `model.joblib.predict(...)` outputs `₹ lakh` directly (not log-transformed price or rupees).
