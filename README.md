# Twitter Sentiment Analysis (BERT)

End-to-end sentiment analysis pipeline with data preprocessing, BERT fine-tuning, evaluation, a FastAPI inference service, and a Streamlit UI. The system is containerized with Docker Compose for easy deployment.

## Project Structure

```
data/
	raw/
	processed/
model_output/
results/
scripts/
	preprocess.py
	train.py
	batch_predict.py
src/
	api.py
	ui.py
Dockerfile.api
Dockerfile.ui
docker-compose.yml
.env.example
requirements.txt
```

## Setup

1. Create a virtual environment and install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

2. Copy environment variables:

```bash
cp .env.example .env
```

## Step 1: Data Preprocessing

Run the preprocessing script to download IMDB, clean text, and generate CSV files.

```bash
python scripts/preprocess.py
```

Outputs:
- data/processed/train.csv
- data/processed/test.csv

## Step 2: Model Fine-Tuning

Fine-tune BERT and create evaluation metrics and experiment summary.

```bash
python scripts/train.py
```

Outputs:
- model_output/ (model artifacts)
- results/metrics.json
- results/run_summary.json

## Step 3: Run the API Locally

```bash
uvicorn src.api:app --host 0.0.0.0 --port 8000
```

Health check:

```bash
curl http://localhost:8000/health
```

Prediction:

```bash
curl -X POST http://localhost:8000/predict \
	-H "Content-Type: application/json" \
	-d '{"text": "I loved this movie."}'
```

## Step 4: Run the UI Locally

```bash
streamlit run src/ui.py
```

By default, the UI calls `http://localhost:8000`. Configure this with `API_URL` if needed.

## Step 5: Docker Compose

Build and launch both services:

```bash
docker-compose up --build
```

The UI runs on `http://localhost:8501` and the API runs on `http://localhost:8000`.

## Batch Prediction

```bash
python scripts/batch_predict.py \
	--input-file data/unseen/predict_data.csv \
	--output-file results/predictions.csv
```

The output CSV will include `predicted_sentiment` and `confidence` columns.

## Notes

- model_output/ and results/ can be gitignored if desired. Recreate them by running `scripts/train.py`.
- The Docker image for the API copies the model artifacts from model_output/ into the container.
- Default model is `distilbert-base-uncased` for faster local training. Adjust with `--model-name` in `scripts/train.py`.
