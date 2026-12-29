"""Eşleştirilmiş test (McNemar): iki modelin aynı test sorularındaki doğru/yanlışlarını karşılaştırır.

Neden? Güven aralıkları örtüşünce "fark yok" demek yanlış olabilir. İki model aynı soruları
çözdüğü için asıl bilgi, modellerin HANGİ sorularda ayrıştığındadır:
  - sadece A'nın bildiği soru sayısı (b), sadece B'nin bildiği soru sayısı (c)
  - Fark gerçek değilse b ve c yaklaşık eşit olur. Tam (iki yönlü) binom testi p-değerini verir.

Kullanım:
    python paired_test.py --ref opd                 # answers/eval_*_test.jsonl hepsini opd ile kıyasla
    python paired_test.py --ref opd answers/eval_phi4mini_test.jsonl answers/eval_cok_cevapli_test.jsonl
Dosya adı eval_<ad>_test.jsonl ise <ad> model adı olur. --ref bir ad ya da dosya yolu olabilir.
"""
import argparse
import glob
import json
import math
import os
import random


def load(path):
    d = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            d.setdefault(r["id"], bool(r["correct"]))
    return d


def name_of(path):
    b = os.path.basename(path)
    for pre in ("eval_",):
        if b.startswith(pre):
            b = b[len(pre):]
    return b.replace("_test.jsonl", "").replace(".jsonl", "")


def mcnemar_exact(b, c):
    """İki yönlü tam binom p-değeri (H0: b ve c eşit olasılıklı)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def bootstrap_interval(a, b, n_boot=10000):
    """a - b doğruluk farkının %95 aralığı (puan): sorular yeniden örneklenir."""
    ids = sorted(set(a) & set(b))
    diff = [a[i] - b[i] for i in ids]
    rng = random.Random(0)
    means = sorted(sum(rng.choices(diff, k=len(diff))) / len(diff) for _ in range(n_boot))
    return 100 * means[int(0.025 * n_boot)], 100 * means[int(0.975 * n_boot) - 1]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("files", nargs="*", help="Karşılaştırılacak cevap dosyaları (boşsa answers/eval_*_test.jsonl)")
    p.add_argument("--ref", required=True, help="Referans model: ad (ör. opd) ya da dosya yolu")
    args = p.parse_args()

    files = args.files or sorted(glob.glob("answers/eval_*_test.jsonl"))
    ref_path = args.ref if os.path.exists(args.ref) else f"answers/eval_{args.ref}_test.jsonl"
    if not os.path.exists(ref_path):
        raise SystemExit(f"Referans dosyası bulunamadı: {ref_path}")
    ref = load(ref_path)
    ref_name = name_of(ref_path)

    rows = []
    for path in files:
        if os.path.abspath(path) == os.path.abspath(ref_path):
            continue
        other = load(path)
        common = sorted(set(ref) & set(other))
        if not common:
            continue
        b = sum(1 for i in common if other[i] and not ref[i])   # sadece bu model doğru
        c = sum(1 for i in common if ref[i] and not other[i])   # sadece referans doğru
        acc = sum(other[i] for i in common) / len(common)
        racc = sum(ref[i] for i in common) / len(common)
        lo, hi = bootstrap_interval(other, ref)
        rows.append((name_of(path), len(common), acc, (acc - racc) * 100, b, c, mcnemar_exact(b, c), lo, hi))

    print(f"Referans: {ref_name}  (soru sayısı ortak olanlar üzerinden)")
    print(f"{'model':18s} {'soru':>5s} {'doğruluk':>9s} {'fark(puan)':>10s} {'sadece_bu':>9s} {'sadece_ref':>10s} {'p':>8s}  %95 aralık")
    for name, n, acc, diff, b, c, pv, lo, hi in sorted(rows, key=lambda r: -r[2]):
        print(f"{name:18s} {n:5d} {acc * 100:8.1f}% {diff:+10.1f} {b:9d} {c:10d} {pv:8.3f}  [{lo:+.1f}, {hi:+.1f}]")


if __name__ == "__main__":
    main()
