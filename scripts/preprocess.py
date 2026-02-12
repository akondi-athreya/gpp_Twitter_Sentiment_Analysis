import os
import re
from pathlib import Path

import pandas as pd
from datasets import DatasetDict, concatenate_datasets, load_dataset


def clean_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def main() -> None:
	raw = load_dataset("stanfordnlp/imdb")
	combined = concatenate_datasets([raw["train"], raw["test"]])

	cleaned = combined.map(
		lambda batch: {"text": [clean_text(t) for t in batch["text"]]},
		batched=True,
		desc="Cleaning text",
	)

	split = cleaned.train_test_split(test_size=0.2, seed=42, shuffle=True)
	processed = DatasetDict({"train": split["train"], "test": split["test"]})

	output_dir = Path("data") / "processed"
	output_dir.mkdir(parents=True, exist_ok=True)

	train_df = processed["train"].to_pandas()[["text", "label"]]
	test_df = processed["test"].to_pandas()[["text", "label"]]
	train_df.to_csv(output_dir / "train.csv", index=False)
	test_df.to_csv(output_dir / "test.csv", index=False)

	meta_path = output_dir / "meta.txt"
	meta_path.write_text(
		"train_count="
		+ str(processed["train"].num_rows)
		+ os.linesep
		+ "test_count="
		+ str(processed["test"].num_rows)
		+ os.linesep
	)


if __name__ == "__main__":
	main()


