"""OPD (on-policy distillation) ile birden çok uzmanı tek öğrencide birleştirir.

Fikir, tane tane:
  1. Öğrenci bir soruya KENDİ cevabını yazar (kendi örnekleri = "on-policy").
  2. Üç uzman, öğrencinin yazdığı HER token için "ben bunu ne kadar olası bulurdum?" diye not verir
     (log-olasılık). Üç uzmanın notunun ortalaması alınır.
  3. Öğrenci bir token'ı uzmanlardan daha az olası buluyorsa o token'ın olasılığı artırılır,
     daha olası buluyorsa azaltılır. Bu, öğrenci ile uzmanlar arasındaki "ters KL" (reverse KL)
     uzaklığını küçültür. Her token için ödül:  r_t = log p_uzman(x_t) - log p_öğrenci(x_t)

Başlangıç noktası (--init):
  base  : eğitilmemiş taban model (OPD deneyinde kullanılan)
  avg   : üç uzmanın ağırlık ortalaması
  <yol> : verilen adaptörden devam et

Örnek:
    python opd_merge.py --init base --questions data/questions.jsonl --prompts-per-step 32 --steps 150 \
        --lr 1e-4 --grad-ckpt --out checkpoints/opd

Gereken paketler: torch, transformers, peft, safetensors (train_sft.py ile aynı ortam).
Çıktı: --out klasörüne LoRA adaptörü (vLLM'de --lora-modules ile aynen kullanılır),
       <out>_log.jsonl dosyasına her adımın sayıları.
"""
import argparse
import json
import os
import random
import time

from collect_answers import PROMPT, SUFFIX, cut_after_answer, extract_answer, is_correct

DEFAULT_TEACHERS = [
    "qwen27b=checkpoints/qwen27b",
    "phi4mini=checkpoints/phi4mini",
    "llama32_3b=checkpoints/llama32_3b",
]


# ----------------------------------------------------------------------------------------
# Küçük, tek başına test edilebilen yardımcılar
# ----------------------------------------------------------------------------------------
def build_prompt_ids(tok, question):
    ids = tok(PROMPT.format(question=question) + SUFFIX, add_special_tokens=False)["input_ids"]
    if tok.bos_token_id is not None:
        ids = [tok.bos_token_id] + ids
    return ids


def cut_at_eos(gen_ids, eos_id):
    """Üretilen token'ları ilk EOS'ta (EOS dahil) keser. (kesilmiş_liste, bitti_mi) döndürür."""
    if eos_id in gen_ids:
        return gen_ids[: gen_ids.index(eos_id) + 1], True
    return list(gen_ids), False


def build_avg_adapter(paths):
    """Birkaç LoRA adaptörünün ağırlık-uzayı ortalamasını TEK bir LoRA olarak döndürür.

    Her adaptörün etkisi  dW_i = s_i * B_i @ A_i  (s_i = alpha_i / r_i).
    Ortalama: dW = (1/k) * sum_i dW_i. Bunu tek LoRA olarak yazmak için A'ları alt alta,
    B'leri yan yana yapıştırırız (rank = r_1 + ... + r_k):
        B_cat = [w*s_1/s*B_1 | ... | w*s_k/s*B_k],   A_cat = [A_1; ...; A_k]
    böylece  s * B_cat @ A_cat = (1/k) * sum_i s_i * B_i @ A_i  (tam eşitlik).
    Döner: (state_dict, rank, alpha, target_modules)
    """
    import torch
    from safetensors.torch import load_file

    sds, cfgs = [], []
    for p in paths:
        sds.append(load_file(os.path.join(p, "adapter_model.safetensors")))
        with open(os.path.join(p, "adapter_config.json"), encoding="utf-8") as f:
            cfgs.append(json.load(f))
    for c in cfgs:
        if c.get("use_rslora") or c.get("use_dora"):
            raise ValueError("rsLoRA / DoRA adaptörleri ortalanamaz")
    keys = sorted(sds[0].keys())
    for sd in sds[1:]:
        if sorted(sd.keys()) != keys:
            raise ValueError("Adaptörlerin katman adları farklı; aynı yapılandırmayla eğitilmiş olmalı")
    k = len(paths)
    scales = [c["lora_alpha"] / c["r"] for c in cfgs]
    r_new = sum(c["r"] for c in cfgs)
    s_new = scales[0]
    alpha_new = s_new * r_new
    out = {}
    for key in keys:
        if ".lora_A." in key:
            out[key] = torch.cat([sd[key].float() for sd in sds], dim=0)
        elif ".lora_B." in key:
            out[key] = torch.cat([sd[key].float() * (s / s_new / k) for sd, s in zip(sds, scales)], dim=1)
        else:
            raise ValueError(f"Beklenmeyen anahtar: {key}")
    return out, r_new, alpha_new, cfgs[0]["target_modules"]


# ----------------------------------------------------------------------------------------
# Ana program
# ----------------------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser(description="Çok uzmanlı OPD ile birleştirme")
    p.add_argument("--base-model", default="Qwen/Qwen3-1.7B-Base")
    p.add_argument("--teachers", nargs="+", default=DEFAULT_TEACHERS, help="ad=adaptör_klasörü ...")
    p.add_argument("--questions", default="data/train.jsonl", help="Sadece soruları kullanılır")
    p.add_argument("--out", required=True)
    p.add_argument("--init", default="avg", help="avg | base | <adaptör klasörü>")
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--prompts-per-step", type=int, default=16)
    p.add_argument("--samples-per-prompt", type=int, default=2)
    p.add_argument("--max-new-tokens", type=int, default=512)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--teacher-mode", choices=["mean", "sample"], default="mean",
                   help="mean: uzmanların log-olasılık ortalaması; sample: her cevap için rastgele tek uzman")
    p.add_argument("--no-center", action="store_true", help="Avantajı ortalamadan arındırmayı kapat")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--micro-batch", type=int, default=2, help="Güncelleme için (bellek)")
    p.add_argument("--score-batch", type=int, default=4, help="Not verme (ileri geçiş) için")
    p.add_argument("--gen-batch", type=int, default=64)
    p.add_argument("--lora-r", type=int, default=64, help="Sadece --init base için")
    p.add_argument("--lora-alpha", type=int, default=128, help="Sadece --init base için")
    p.add_argument("--save-every", type=int, default=25)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--grad-ckpt", action="store_true", help="Bellek az ise aç (yavaşlatır)")
    args = p.parse_args()

    import torch
    import torch.nn.functional as F
    from peft import LoraConfig, PeftModel, get_peft_model, set_peft_model_state_dict
    from transformers import AutoModelForCausalLM, AutoTokenizer

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    use_amp = device == "cuda"

    tok = AutoTokenizer.from_pretrained(args.base_model)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    eos_id, pad_id = tok.eos_token_id, tok.pad_token_id

    teachers = []
    for item in args.teachers:
        name, path = item.split("=", 1)
        if name == "default":
            raise SystemExit("Uzman adı 'default' olamaz (öğrenci adaptörünün adı bu)")
        teachers.append((name, path))
    if args.teacher_mode == "mean" and len(teachers) < 1:
        raise SystemExit("En az bir uzman gerekli")

    # Sorular
    questions = []
    with open(args.questions, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            questions.append({"id": r["id"], "question": r["question"], "gold": str(r["gold"])})
    random.shuffle(questions)
    need = args.steps * args.prompts_per_step
    if need > len(questions):
        print(f"Uyarı: {need} soru gerekiyor, {len(questions)} var; sorular tekrar kullanılacak")
    print(f"{len(questions)} soru yüklendi, uzmanlar: {[n for n, _ in teachers]}, cihaz: {device}")

    # Model
    try:
        base = AutoModelForCausalLM.from_pretrained(args.base_model, dtype=dtype)
    except TypeError:
        base = AutoModelForCausalLM.from_pretrained(args.base_model, torch_dtype=dtype)
    base = base.to(device)
    if args.grad_ckpt:
        base.gradient_checkpointing_enable()
        base.enable_input_require_grads()

    # Öğrenci = "default" adaptörü
    if args.init == "avg":
        state, r_new, alpha_new, targets = build_avg_adapter([pth for _, pth in teachers])
        cfg = LoraConfig(r=r_new, lora_alpha=alpha_new, lora_dropout=0.0, target_modules=targets,
                         task_type="CAUSAL_LM")
        model = get_peft_model(base, cfg)
        res = set_peft_model_state_dict(model, state, adapter_name="default")
        unexpected = getattr(res, "unexpected_keys", [])
        if unexpected:
            raise RuntimeError(f"Ortalama adaptör yüklenemedi, beklenmeyen anahtarlar: {unexpected[:3]}")
        print(f"Başlangıç: {len(teachers)} uzmanın ağırlık ortalaması (LoRA rank {r_new})")
    elif args.init == "base":
        cfg = LoraConfig(r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=0.0,
                         target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
                         task_type="CAUSAL_LM")
        model = get_peft_model(base, cfg)
        print("Başlangıç: sıfırdan LoRA")
    else:
        model = PeftModel.from_pretrained(base, args.init, is_trainable=True)
        print(f"Başlangıç: {args.init}")

    for name, path in teachers:
        model.load_adapter(path, adapter_name=name, is_trainable=False)
    for n, m in model.named_modules():  # on-policy tutarlılığı için dropout kapalı
        if "lora_dropout" in n and isinstance(m, torch.nn.Dropout):
            m.p = 0.0

    def use_student():
        model.set_adapter("default")
        for n, prm in model.named_parameters():
            prm.requires_grad = ("lora_" in n and ".default." in n)

    use_student()

    def teacher_fingerprint():
        return sum(prm.detach().float().abs().sum().item() for n, prm in model.named_parameters()
                   if "lora_" in n and any(f".{t}." in n for t, _ in teachers))

    fp0 = teacher_fingerprint()
    params = [prm for prm in model.parameters() if prm.requires_grad]
    print(f"Eğitilen parametre sayısı: {sum(x.numel() for x in params):,}")
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)

    def save(path):
        os.makedirs(path, exist_ok=True)
        model.save_pretrained(path, selected_adapters=["default"])
        tok.save_pretrained(path)

    if args.init == "avg":
        save(args.out + "_init")
        print(f"Ağırlık-ortalaması baseline'ı kaydedildi: {args.out}_init")

    # --- adım fonksiyonları ---------------------------------------------------------
    @torch.no_grad()
    def generate(prompt_ids_list):
        """Her prompt için --samples-per-prompt cevap üretir. [(prompt_ids, gen_ids, bitti_mi)]"""
        seqs = [pi for pi in prompt_ids_list for _ in range(args.samples_per_prompt)]
        results = []
        for s in range(0, len(seqs), args.gen_batch):
            chunk = seqs[s:s + args.gen_batch]
            L = max(len(x) for x in chunk)
            ids = torch.tensor([[pad_id] * (L - len(x)) + x for x in chunk], device=device)
            att = torch.tensor([[0] * (L - len(x)) + [1] * len(x) for x in chunk], device=device)
            with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=use_amp):
                out = model.generate(input_ids=ids, attention_mask=att, do_sample=True,
                                     temperature=args.temperature, top_k=0, top_p=1.0,
                                     max_new_tokens=args.max_new_tokens,
                                     eos_token_id=eos_id, pad_token_id=pad_id)
            for x, row in zip(chunk, out[:, L:].tolist()):
                g, done = cut_at_eos(row, eos_id)
                results.append((x, g, done))
        return results

    def seq_logps(seqs):
        """seqs: [(ids, plen)] -> (logp [B,n-1], tamamlama maskesi [B,n-1]). Sağdan dolgulu."""
        n = max(len(ids) for ids, _ in seqs)
        ids_t = torch.full((len(seqs), n), pad_id, dtype=torch.long)
        att = torch.zeros((len(seqs), n), dtype=torch.long)
        comp = torch.zeros((len(seqs), n), dtype=torch.bool)
        for i, (ids, plen) in enumerate(seqs):
            ids_t[i, :len(ids)] = torch.tensor(ids)
            att[i, :len(ids)] = 1
            comp[i, plen:len(ids)] = True
        ids_t, att = ids_t.to(device), att.to(device)
        with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=use_amp):
            logits = model(input_ids=ids_t, attention_mask=att, use_cache=False).logits
        logits = logits[:, :-1].float()
        targets_t = ids_t[:, 1:]
        logp = -F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets_t.reshape(-1),
                                reduction="none").view(targets_t.shape)
        return logp, comp[:, 1:].to(device)

    @torch.no_grad()
    def score_all(seqs):
        """Etkin adaptörle her cevabın token log-olasılıkları: [1-B tensör (len(gen))] (CPU)."""
        outs = []
        for s in range(0, len(seqs), args.score_batch):
            chunk = seqs[s:s + args.score_batch]
            logp, mask = seq_logps(chunk)
            for i in range(len(chunk)):
                outs.append(logp[i][mask[i]].float().cpu())
        return outs

    # --- ana döngü --------------------------------------------------------------------
    log_path = args.out + "_log.jsonl"
    os.makedirs(os.path.dirname(os.path.abspath(log_path)), exist_ok=True)
    qi, t0 = 0, time.time()
    done_steps = 0
    try:
        for step in range(1, args.steps + 1):
            ts = time.time()
            batch = [questions[(qi + j) % len(questions)] for j in range(args.prompts_per_step)]
            qi += args.prompts_per_step
            prompt_ids_list = [build_prompt_ids(tok, q["question"]) for q in batch]

            # 1) Öğrenci kendi cevaplarını yazar
            use_student()
            model.eval()
            samples = generate(prompt_ids_list)
            if device == "cuda":
                torch.cuda.empty_cache()
            q_of = [j for j in range(len(batch)) for _ in range(args.samples_per_prompt)]
            seqs = [(pi + g, len(pi)) for pi, g, _ in samples]
            t_gen = time.time() - ts

            # 2) Öğrenci ve uzmanlar aynı cevapları puanlar
            s_logps = score_all(seqs)
            t_logps = []
            for name, _ in teachers:
                model.set_adapter(name)
                t_logps.append(score_all(seqs))
            use_student()

            # 3) Ödül (avantaj) = uzman notu - öğrenci notu
            n_seq = len(seqs)
            if args.teacher_mode == "mean":
                T = [torch.stack([t_logps[k][i] for k in range(len(teachers))]).mean(0) for i in range(n_seq)]
            else:
                T = [t_logps[random.randrange(len(teachers))][i] for i in range(n_seq)]
            adv = [T[i] - s_logps[i] for i in range(n_seq)]
            all_adv = torch.cat(adv)
            n_tok = all_adv.numel()
            rkl = -all_adv.mean().item()  # token başına tahmini ters KL (küçülmeli)
            if not args.no_center:
                m = all_adv.mean()
                adv = [a - m for a in adv]

            # 4) Güncelleme: -(avantaj * log p_öğrenci), token ortalaması
            model.train()
            lr_now = args.lr * min(1.0, step / max(1, args.warmup))
            for pg in opt.param_groups:
                pg["lr"] = lr_now
            order = list(range(n_seq))
            loss_val = 0.0
            for s in range(0, n_seq, args.micro_batch):
                idx = order[s:s + args.micro_batch]
                logp, mask = seq_logps([seqs[i] for i in idx])
                adv_full = torch.zeros_like(logp)
                adv_full[mask] = torch.cat([adv[i] for i in idx]).to(device)
                loss = -(adv_full * logp * mask).sum() / n_tok
                loss.backward()
                loss_val += loss.item()
            gnorm = torch.nn.utils.clip_grad_norm_(params, 1.0).item()
            opt.step()
            opt.zero_grad(set_to_none=True)
            model.eval()
            done_steps = step

            # 5) Sayılar
            lens = [len(g) for _, g, _ in samples]
            ended = sum(1 for _, _, d in samples if d)
            correct = 0
            for (_, g, _), j in zip(samples, q_of):
                text = tok.decode(g, skip_special_tokens=True)
                correct += is_correct(extract_answer(cut_after_answer(text)), batch[j]["gold"])
            per_t = {}
            for k, (name, _) in enumerate(teachers):
                per_t[name] = round(torch.cat(t_logps[k]).mean().item(), 4)
            rec = {"step": step, "rkl": round(rkl, 4), "student_logp": round(torch.cat(s_logps).mean().item(), 4),
                   "teacher_logp": per_t, "mean_len": round(sum(lens) / len(lens), 1),
                   "eos_rate": round(ended / n_seq, 3), "sample_acc": round(correct / n_seq, 3),
                   "grad_norm": round(gnorm, 4), "lr": lr_now, "sec": round(time.time() - ts, 1)}
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            print(f"adım {step}/{args.steps} ters-KL/token {rkl:.4f} eğitim-örnek-doğruluğu {correct / n_seq:.2f} "
                  f"ort.uzunluk {rec['mean_len']:.0f} EOS {ended}/{n_seq} grad {gnorm:.2f} "
                  f"({t_gen:.0f}s üretim, {rec['sec']:.0f}s adım, toplam {(time.time() - t0) / 60:.1f} dk)", flush=True)

            if args.save_every and step % args.save_every == 0 and step < args.steps:
                save(args.out)
                print(f"  ara kayıt: {args.out} (adım {step})", flush=True)
    except KeyboardInterrupt:
        print("\nCtrl+C: şimdiye kadarki model kaydediliyor...")
    save(args.out)
    print(f"Kaydedildi: {args.out} ({done_steps} adım)")
    print("Uzman ağırlıkları değişmeden kaldı:", teacher_fingerprint() == fp0)
    print("Değerlendirme için vLLM'i şöyle aç (rank büyük olduğu için --max-lora-rank 256):\n"
          f"  vllm serve {args.base_model} --port 8300 --max-model-len 2048 --enable-lora --max-lora-rank 256 "
          f"--max-loras 4 --lora-modules opd={args.out}"
          + (f" opd_init={args.out}_init" if args.init == "avg" else ""))


if __name__ == "__main__":
    main()
