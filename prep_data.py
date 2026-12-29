"""GSM8K'yı indirir ve data/train.jsonl, data/test.jsonl olarak kaydeder.

Kullanım:
    pip install datasets
    python prep_data.py

Her satır: {"id": "train-0", "question": "...", "solution": "...", "gold": "18"}
  - solution: GSM8K'nın kendi adım adım çözümü (referans, eğitimde şart değil)
  - gold: doğru son sayı ("#### 18" kısmından çıkarılır)
"""
import json
import os

from datasets import load_dataset


def gold_from_solution(solution: str) -> str:
    # GSM8K çözümleri "#### 18" ile biter
    return solution.split("####")[-1].strip().replace(",", "")


def main(out_dir: str = "data") -> None:
    os.makedirs(out_dir, exist_ok=True)
    ds = load_dataset("openai/gsm8k", "main")
    for split in ("train", "test"):
        path = os.path.join(out_dir, f"{split}.jsonl")
        with open(path, "w", encoding="utf-8") as f:
            for i, row in enumerate(ds[split]):
                rec = {
                    "id": f"{split}-{i}",
                    "question": row["question"],
                    "solution": row["answer"],
                    "gold": gold_from_solution(row["answer"]),
                }
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"{split}: {len(ds[split])} soru -> {path}")


if __name__ == "__main__":
    main()
