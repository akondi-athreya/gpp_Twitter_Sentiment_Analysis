import argparse
import os
from pathlib import Path

import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


def parse_args() -> argparse.Namespace:
	parser = argparse.ArgumentParser(description="Batch sentiment prediction")
	parser.add_argument("--input-file", required=True)
	parser.add_argument("--output-file", required=True)
	parser.add_argument("--model-path", default=os.getenv("MODEL_PATH", "model_output"))
	parser.add_argument("--max-length", type=int, default=256)
	return parser.parse_args()


def main() -> None:
	args = parse_args()
	input_path = Path(args.input_file)
	output_path = Path(args.output_file)

	data = pd.read_csv(input_path)
	if "text" not in data.columns:
		raise ValueError("Input CSV must contain a 'text' column")

	tokenizer = AutoTokenizer.from_pretrained(args.model_path)
	model = AutoModelForSequenceClassification.from_pretrained(args.model_path)
	model.eval()

	sentiments = []
	confidences = []

	for text in data["text"].fillna("").astype(str).tolist():
		if not text.strip():
			sentiments.append("invalid")
			confidences.append(0.0)
			continue

		inputs = tokenizer(
			text,
			return_tensors="pt",
			truncation=True,
			max_length=args.max_length,
		)
		with torch.no_grad():
			outputs = model(**inputs)
			scores = torch.softmax(outputs.logits, dim=1).squeeze(0)

		confidence, label_id = torch.max(scores, dim=0)
		sentiment = "positive" if label_id.item() == 1 else "negative"

		sentiments.append(sentiment)
		confidences.append(float(confidence.item()))

	data["predicted_sentiment"] = sentiments
	data["confidence"] = confidences
	output_path.parent.mkdir(parents=True, exist_ok=True)
	data.to_csv(output_path, index=False)


if __name__ == "__main__":
	main()
