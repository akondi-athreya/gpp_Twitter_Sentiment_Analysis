import argparse
import inspect
import json
from pathlib import Path

import numpy as np
from datasets import load_dataset
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from transformers import (
	AutoModelForSequenceClassification,
	AutoTokenizer,
	DataCollatorWithPadding,
	Trainer,
	TrainingArguments,
)


def compute_metrics(eval_pred):
	logits, labels = eval_pred
	predictions = np.argmax(logits, axis=1)
	return {
		"accuracy": accuracy_score(labels, predictions),
		"precision": precision_score(labels, predictions, average="binary"),
		"recall": recall_score(labels, predictions, average="binary"),
		"f1_score": f1_score(labels, predictions, average="binary"),
	}


def parse_args() -> argparse.Namespace:
	parser = argparse.ArgumentParser(description="Fine-tune BERT for sentiment analysis")
	parser.add_argument("--train-file", default="data/processed/train.csv")
	parser.add_argument("--test-file", default="data/processed/test.csv")
	parser.add_argument("--model-name", default="distilbert-base-uncased")
	parser.add_argument("--output-dir", default="model_output")
	parser.add_argument("--results-dir", default="results")
	parser.add_argument("--learning-rate", type=float, default=2e-5)
	parser.add_argument("--batch-size", type=int, default=4)
	parser.add_argument("--num-epochs", type=int, default=1)
	parser.add_argument("--max-length", type=int, default=128)
	parser.add_argument("--device", choices=["cpu", "mps", "cuda"], default="cpu")
	parser.add_argument("--seed", type=int, default=42)
	return parser.parse_args()


def build_training_args(args: argparse.Namespace) -> TrainingArguments:
	base_kwargs = {
		"output_dir": "results/training_runs",
		"learning_rate": args.learning_rate,
		"per_device_train_batch_size": args.batch_size,
		"per_device_eval_batch_size": args.batch_size,
		"num_train_epochs": args.num_epochs,
		"weight_decay": 0.01,
		"seed": args.seed,
		"logging_steps": 50,
	}
	optional_kwargs = {
		"evaluation_strategy": "epoch",
		"save_strategy": "epoch",
		"load_best_model_at_end": True,
		"metric_for_best_model": "f1_score",
		"report_to": [],
		"do_eval": True,
		"evaluate_during_training": True,
	}
	if args.device == "cpu":
		optional_kwargs["no_cuda"] = True
	allowed = set(inspect.signature(TrainingArguments.__init__).parameters.keys())
	filtered = {k: v for k, v in {**base_kwargs, **optional_kwargs}.items() if k in allowed}

	if "evaluation_strategy" not in filtered:
		filtered.pop("load_best_model_at_end", None)
		filtered.pop("metric_for_best_model", None)
	elif "save_strategy" not in filtered:
		filtered.pop("load_best_model_at_end", None)
		filtered.pop("metric_for_best_model", None)
	elif filtered.get("evaluation_strategy") != filtered.get("save_strategy"):
		filtered["save_strategy"] = filtered.get("evaluation_strategy")

	return TrainingArguments(**filtered)


def main() -> None:
	args = parse_args()

	dataset = load_dataset(
		"csv",
		data_files={"train": args.train_file, "test": args.test_file},
	)

	tokenizer = AutoTokenizer.from_pretrained(args.model_name)

	def tokenize(batch):
		return tokenizer(
			batch["text"],
			truncation=True,
			max_length=args.max_length,
		)

	tokenized = dataset.map(tokenize, batched=True, remove_columns=["text"])
	data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

	model = AutoModelForSequenceClassification.from_pretrained(
		args.model_name,
		num_labels=2,
	)

	training_args = build_training_args(args)

	trainer_kwargs = {
		"model": model,
		"args": training_args,
		"train_dataset": tokenized["train"],
		"eval_dataset": tokenized["test"],
		"data_collator": data_collator,
		"compute_metrics": compute_metrics,
	}
	trainer_params = set(inspect.signature(Trainer.__init__).parameters.keys())
	if "tokenizer" in trainer_params:
		trainer_kwargs["tokenizer"] = tokenizer

	trainer = Trainer(**trainer_kwargs)

	trainer.train()
	metrics = trainer.evaluate()

	results_dir = Path(args.results_dir)
	results_dir.mkdir(parents=True, exist_ok=True)
	metrics_path = results_dir / "metrics.json"
	with metrics_path.open("w", encoding="utf-8") as handle:
		json.dump(
			{
				"accuracy": float(metrics["eval_accuracy"]),
				"precision": float(metrics["eval_precision"]),
				"recall": float(metrics["eval_recall"]),
				"f1_score": float(metrics["eval_f1_score"]),
			},
			handle,
			indent=2,
		)

	run_summary_path = results_dir / "run_summary.json"
	with run_summary_path.open("w", encoding="utf-8") as handle:
		json.dump(
			{
				"hyperparameters": {
					"model_name": args.model_name,
					"learning_rate": args.learning_rate,
					"batch_size": args.batch_size,
					"num_epochs": args.num_epochs,
				},
				"final_metrics": {
					"accuracy": float(metrics["eval_accuracy"]),
					"f1_score": float(metrics["eval_f1_score"]),
				},
			},
			handle,
			indent=2,
		)

	output_dir = Path(args.output_dir)
	output_dir.mkdir(parents=True, exist_ok=True)
	trainer.save_model(output_dir)
	# Ensure pytorch_model.bin is saved for compatibility requirements.
	model.save_pretrained(output_dir, safe_serialization=False)
	tokenizer.save_pretrained(output_dir)


if __name__ == "__main__":
	main()
