import os

import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL_PATH = os.getenv("MODEL_PATH", "model_output")
MAX_LENGTH = int(os.getenv("MAX_LENGTH", "256"))

app = FastAPI(title="Sentiment Analysis API")

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)
model.eval()


class PredictRequest(BaseModel):
	text: str


@app.get("/health")
def health() -> dict:
	return {"status": "ok"}


@app.post("/predict")
def predict(payload: PredictRequest) -> dict:
	text = payload.text.strip()
	if not text:
		raise HTTPException(status_code=400, detail="Text must not be empty")

	inputs = tokenizer(
		text,
		return_tensors="pt",
		truncation=True,
		max_length=MAX_LENGTH,
	)
	with torch.no_grad():
		outputs = model(**inputs)
		scores = torch.softmax(outputs.logits, dim=1).squeeze(0)

	confidence, label_id = torch.max(scores, dim=0)
	sentiment = "positive" if label_id.item() == 1 else "negative"

	return {"sentiment": sentiment, "confidence": float(confidence.item())}
