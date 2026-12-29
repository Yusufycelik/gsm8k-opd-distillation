"""Bir teacher modele GSM8K sorularını sorar, cevapları doğru/yanlış bayrağıyla kaydeder.

OpenAI uyumlu (vLLM, SGLang, llama.cpp server vb.) bir /chat/completions endpoint'i bekler.

Örnek:
    python collect_answers.py \
        --teacher-name qwen27b \
        --base-url http://localhost:8000/v1 \
        --model <endpoint'teki model adı> \
        --split train --limit 3000 --workers 16

Çok cevaplı model için (aynı soruya çok sayıda cevap):
    python collect_answers.py ... --n-samples 3 --temperature 0.8

Script kaldığı yerden devam eder: aynı komutu tekrar çalıştırırsan yapılmış (soru, örnek) çiftlerini atlar.
"""
import argparse
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests

PROMPT = (
    "Solve the following math problem step by step. "
    "At the end, write the final numeric answer on its own line in exactly this form:\n"
    "#### <number>\n\n"
    "Problem: {question}"
)

# Chat şablonu olmayan (base) modeller için düz metin biçimi. Eğitim (train_sft.py) ve
# değerlendirme (--completions) aynı biçimi kullanır.
SUFFIX = "\n\n### Solution\n"

NUM_RE = re.compile(r"-?\d[\d,]*\.?\d*")
ANS_RE = re.compile(r"####\s*-?\d[\d,]*\.?\d*")


def cut_after_answer(text: str) -> str:
    """Base modeller '#### sayı' den sonra konuşmaya devam edebilir; ilk cevap satırında kes."""
    m = ANS_RE.search(text)
    return text[: m.end()] if m else text


def strip_think(text: str) -> str:
    """<think>...</think> bloğunu atar (düşünen modeller için)."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    # Kapanmamış think varsa (kesilmiş cevap) bütün cevabı geçersiz say
    if "<think>" in text:
        return ""
    return text.strip()


def clean_number(s: str) -> str:
    s = s.strip().replace(",", "").replace("$", "").rstrip(".")
    return s


def extract_answer(text: str):
    """Önce '#### sayı' arar, yoksa metindeki son sayıyı alır."""
    if not text:
        return None
    if "####" in text:
        tail = text.split("####")[-1]
        m = NUM_RE.search(tail)
        if m:
            return clean_number(m.group(0))
    nums = NUM_RE.findall(text)
    if nums:
        return clean_number(nums[-1])
    return None


def is_correct(pred, gold: str) -> bool:
    if pred is None:
        return False
    try:
        return abs(float(pred) - float(gold)) < 1e-4
    except ValueError:
        return pred == gold


def call_api(args, question: str, api_key: str) -> str:
    if args.completions:
        url = args.base_url.rstrip("/") + "/completions"
        body = {
            "model": args.model,
            "prompt": PROMPT.format(question=question) + SUFFIX,
            "temperature": args.temperature,
            "max_tokens": args.max_tokens,
        }
        if not args.no_stop:
            body["stop"] = ["\n\n\n", "Problem:"]
    else:
        url = args.base_url.rstrip("/") + "/chat/completions"
        body = {
            "model": args.model,
            "messages": [{"role": "user", "content": PROMPT.format(question=question)}],
            "temperature": args.temperature,
            "max_tokens": args.max_tokens,
        }
    if args.extra_json:
        body.update(json.loads(args.extra_json))
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    last_err = None
    for attempt in range(args.retries):
        try:
            r = requests.post(url, json=body, headers=headers, timeout=args.timeout)
            r.raise_for_status()
            choice = r.json()["choices"][0]
            if args.completions:
                return choice.get("text") or ""
            return choice["message"]["content"] or ""
        except Exception as e:  # noqa: BLE001
            last_err = e
            time.sleep(min(2 ** attempt, 20))
    raise RuntimeError(f"API hatası: {last_err}")


def load_done(path: str):
    done = set()
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                try:
                    r = json.loads(line)
                    done.add((r["id"], r["sample_idx"]))
                except Exception:  # noqa: BLE001
                    pass
    return done


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--teacher-name", required=True, help="Çıktıya yazılacak kısa ad, örn. qwen27b")
    p.add_argument("--base-url", required=True, help="örn. http://localhost:8000/v1")
    p.add_argument("--model", required=True, help="Endpoint'teki model adı")
    p.add_argument("--api-key-env", default="API_KEY", help="API anahtarının okunacağı ortam değişkeni (yoksa boş geçilir)")
    p.add_argument("--data-dir", default="data")
    p.add_argument("--split", default="train", choices=["train", "test"])
    p.add_argument("--limit", type=int, default=0, help="0 = hepsi")
    p.add_argument("--n-samples", type=int, default=1, help="Soru başına cevap sayısı")
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--max-tokens", type=int, default=1024)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--timeout", type=int, default=120)
    p.add_argument("--retries", type=int, default=4)
    p.add_argument("--keep-think", action="store_true", help="<think> bloğunu silme")
    p.add_argument("--no-stop", action="store_true",
                   help="--completions modunda durdurma kurallarını kapat (eğitilmiş modeller kendiliğinden durur)")
    p.add_argument("--completions", action="store_true",
                   help="/completions ile düz metin prompt kullan (base model ve LoRA uzmanları için)")
    p.add_argument("--extra-json", default="", help='İstek gövdesine eklenecek JSON, örn. \'{"chat_template_kwargs": {"enable_thinking": false}}\'')
    p.add_argument("--out", default="")
    args = p.parse_args()

    api_key = os.environ.get(args.api_key_env, "")
    out = args.out or os.path.join("answers", f"{args.teacher_name}_{args.split}.jsonl")
    os.makedirs(os.path.dirname(out), exist_ok=True)

    with open(os.path.join(args.data_dir, f"{args.split}.jsonl"), encoding="utf-8") as f:
        rows = [json.loads(l) for l in f]
    if args.limit:
        rows = rows[: args.limit]

    done = load_done(out)
    jobs = [(r, k) for r in rows for k in range(args.n_samples) if (r["id"], k) not in done]
    print(f"Toplam iş: {len(rows) * args.n_samples}, yapılmış: {len(done)}, kalan: {len(jobs)}")

    def work(job):
        row, k = job
        raw = call_api(args, row["question"], api_key)
        text = raw if args.keep_think else strip_think(raw)
        if args.completions:
            text = cut_after_answer(text).strip()
        pred = extract_answer(text)
        return {
            "id": row["id"],
            "sample_idx": k,
            "teacher": args.teacher_name,
            "question": row["question"],
            "response": text,
            "pred": pred,
            "gold": row["gold"],
            "correct": is_correct(pred, row["gold"]),
        }

    n_ok = n_done = n_err = 0
    t0 = time.time()
    with open(out, "a", encoding="utf-8") as fout, ThreadPoolExecutor(args.workers) as ex:
        futs = [ex.submit(work, j) for j in jobs]
        for fut in as_completed(futs):
            try:
                rec = fut.result()
            except Exception as e:  # noqa: BLE001
                n_err += 1
                print(f"[hata] {e}", file=sys.stderr)
                continue
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fout.flush()
            n_done += 1
            n_ok += rec["correct"]
            if n_done % 50 == 0:
                print(f"{n_done}/{len(jobs)} bitti, doğruluk {n_ok / n_done:.1%}, {time.time() - t0:.0f} sn")

    if n_done:
        print(f"Bitti. Bu çalıştırmada {n_done} cevap, doğruluk {n_ok / n_done:.1%}, hata {n_err}. Dosya: {out}")
    else:
        print(f"Yeni cevap yok. Hata: {n_err}")


if __name__ == "__main__":
    main()
