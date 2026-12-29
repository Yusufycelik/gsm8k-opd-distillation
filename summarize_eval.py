"""Test sorularındaki sonuçları tek tabloda özetler.

Kullanım:
    python summarize_eval.py
Varsayılan olarak answers/eval_*_test.jsonl dosyalarını okur. Belirli dosyalar için:
    python summarize_eval.py answers/eval_cok_cevapli_test.jsonl answers/eval_qwen27b_test.jsonl

Her model için: soru sayısı, doğruluk, %95 güven aralığı (Wilson) ve cevabında '####' satırı
olmayan (biçim hatası) cevapların oranı. Güven aralıkları örtüşen modeller arasındaki farkın
şans eseri olabileceğini unutma.
"""
import glob
import json
import math
import os
import sys


def wilson(k, n, z=1.96):
    if n == 0:
        return 0.0, 0.0
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return centre - half, centre + half


def main():
    paths = sys.argv[1:] or sorted(glob.glob("answers/eval_*_test.jsonl"))
    if not paths:
        print("Dosya bulunamadı (answers/eval_*_test.jsonl).")
        return
    rows = []
    for path in paths:
        recs = []
        with open(path, encoding="utf-8") as f:
            for line in f:
                recs.append(json.loads(line))
        # Aynı soru birden fazla kez geldiyse ilk örneği say
        seen, uniq = set(), []
        for r in recs:
            if r["id"] not in seen:
                seen.add(r["id"])
                uniq.append(r)
        n = len(uniq)
        k = sum(r["correct"] for r in uniq)
        no_fmt = sum("####" not in r["response"] for r in uniq)
        lo, hi = wilson(k, n)
        name = os.path.basename(path).replace("eval_", "").replace("_test.jsonl", "")
        rows.append((name, n, k / n if n else 0, lo, hi, no_fmt / n if n else 0))

    rows.sort(key=lambda x: -x[2])
    print(f"{'model':22s} {'soru':>5s} {'doğruluk':>9s} {'%95 aralık':>16s} {'biçim hatası':>13s}")
    for name, n, acc, lo, hi, nf in rows:
        print(f"{name:22s} {n:5d} {acc:9.1%} {lo:7.1%} - {hi:5.1%} {nf:13.1%}")


if __name__ == "__main__":
    main()
