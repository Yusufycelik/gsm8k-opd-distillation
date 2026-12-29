"""Tam eşit eğitim verisi: bütün modeller AYNI soruları ve AYNI sayıda çözümü görür.

Bir soru ancak şu koşulların hepsi sağlanırsa alınır:
  1. Bütün öğretmenler soruyu İLK denemede doğru çözmüş (kimseye ikinci şans verilmez).
  2. En iyi öğretmenin birbirinden farklı üç doğru çözümü var (çok cevaplı model için).
  3. Bu çözümlerin hepsi --max-len token'a sığıyor (eğitimde sessizce örnek atılmaz).

N soru kalırsa: her uzman N çözüm, üç uzman toplam 3N, çok cevaplı model 3N çözüm görür. OPD aynı N soruyu kullanır.

    python build_data.py
Çıktı: data/sft_<öğretmen>.jsonl, data/sft_cok_cevapli.jsonl, data/questions.jsonl
"""
import argparse
import json
import os
from collections import defaultdict

from collect_answers import PROMPT
from train_sft import encode_example


def load(path):
    """{soru_id: {sample_idx: kayıt}}"""
    d = defaultdict(dict)
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            d[r["id"]].setdefault(r["sample_idx"], r)
    return d


def completion(r):
    resp = r["response"].strip()
    return resp if "####" in resp else resp + f"\n#### {r['pred']}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--best", default="qwen27b")
    p.add_argument("--others", nargs="+", default=["phi4mini", "llama32_3b"])
    p.add_argument("--answers-dir", default="answers")
    p.add_argument("--data-dir", default="data")
    p.add_argument("--base-model", default="Qwen/Qwen3-1.7B-Base")
    p.add_argument("--max-len", type=int, default=768)
    p.add_argument("--k", type=int, default=3, help="Çok cevaplı model için soru başına çözüm")
    p.add_argument("--min-questions", type=int, default=2000)
    args = p.parse_args()

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.base_model)

    names = [args.best] + args.others
    ans = {n: load(os.path.join(args.answers_dir, f"{n}_train.jsonl")) for n in names}
    common = set.intersection(*(set(a) for a in ans.values()))
    ids = common
    print(f"Üç öğretmene de sorulan soru: {len(ids)}")

    ids = {i for i in ids if all(0 in ans[n][i] and ans[n][i][0]["correct"] and ans[n][i][0]["response"].strip()
                                 for n in names)}
    print(f"Üçünün de ilk denemede doğru çözdüğü: {len(ids)}")

    best = {}
    for i in ids:
        out = []
        for s in sorted(ans[args.best][i]):
            r = ans[args.best][i][s]
            if r["correct"] and r["response"].strip() and completion(r) not in out:
                out.append(completion(r))
        if len(out) >= args.k:
            best[i] = out[:args.k]
    print(f"{args.best} için {args.k} farklı doğru çözümü olan: {len(best)}")

    expert = {n: {i: completion(ans[n][i][0]) for i in best} for n in names}

    def fits(i):
        prompt = PROMPT.format(question=ans[args.best][i][0]["question"])
        texts = best[i] + [expert[n][i] for n in names]
        return all(encode_example(tok, prompt, t, args.max_len) is not None for t in texts)

    final = sorted(i for i in best if fits(i))
    print(f"Bütün çözümleri {args.max_len} token'a sığan: {len(final)}")
    if len(final) < args.min_questions:
        raise SystemExit(f"DUR: {len(final)} soru kaldı, en az {args.min_questions} gerekli")

    def write(path, rows):
        with open(path, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"  {len(rows):5d} satır -> {path}")

    def row(i, text):
        return {"id": i, "prompt": PROMPT.format(question=ans[args.best][i][0]["question"]), "completion": text}

    for n in names:
        write(os.path.join(args.data_dir, f"sft_{n}.jsonl"), [row(i, expert[n][i]) for i in final])
    write(os.path.join(args.data_dir, "sft_cok_cevapli.jsonl"), [row(i, t) for i in final for t in best[i]])
    write(os.path.join(args.data_dir, "questions.jsonl"),
          [{"id": i, "question": ans[args.best][i][0]["question"], "gold": ans[args.best][i][0]["gold"]} for i in final])
    print(f"SONUÇ: her uzman {len(final)}, üç uzman toplam {len(final) * len(names)}, "
          f"çok cevaplı {len(final) * args.k} çözüm; hepsi aynı {len(final)} sorudan")


if __name__ == "__main__":
    main()
