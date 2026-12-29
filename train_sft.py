"""LoRA ile SFT: bir öğretmenin çözümleriyle öğrenci modeli eğitir.

Önce build_data.py ile data/sft_<ad>.jsonl dosyalarını üret.

Örnek:
    python train_sft.py --data data/sft_qwen27b.jsonl --out checkpoints/qwen27b

Gereken paketler: torch, transformers, peft, requests (vLLM ortamında zaten torch ve transformers var).
Çıktı: --out klasörüne LoRA adaptörü kaydedilir (taban model değişmez).

Biçim: <prompt> + "\n\n### Solution\n" + <cevap> + <eos>. Kayıp sadece cevap kısmında hesaplanır.
"""
import argparse
import json
import math
import os
import random
import time

from collect_answers import SUFFIX


def encode_example(tok, prompt, completion, max_len):
    """(girdi_idleri, etiketler) döndürür. Prompt kısmının etiketi -100 (kayıp hesaplanmaz).
    max_len'den uzunsa None döner."""
    p_ids = tok(prompt + SUFFIX, add_special_tokens=False)["input_ids"]
    if tok.bos_token_id is not None:
        p_ids = [tok.bos_token_id] + p_ids
    c_ids = tok(completion, add_special_tokens=False)["input_ids"] + [tok.eos_token_id]
    if len(p_ids) + len(c_ids) > max_len:
        return None
    return p_ids + c_ids, [-100] * len(p_ids) + c_ids


def pad_batch(examples, pad_id):
    """examples: [(ids, labels), ...] -> (input_ids, labels, attention_mask) iç içe listeler."""
    n = max(len(ids) for ids, _ in examples)
    input_ids, labels, mask = [], [], []
    for ids, lab in examples:
        pad = n - len(ids)
        input_ids.append(ids + [pad_id] * pad)
        labels.append(lab + [-100] * pad)
        mask.append([1] * len(ids) + [0] * pad)
    return input_ids, labels, mask


def lr_at(step, total, warmup, base_lr):
    if step < warmup:
        return base_lr * (step + 1) / max(1, warmup)
    progress = (step - warmup) / max(1, total - warmup)
    return base_lr * 0.5 * (1 + math.cos(math.pi * progress))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base-model", default="Qwen/Qwen3-1.7B-Base")
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--micro-batch", type=int, default=8)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--max-len", type=int, default=768)
    p.add_argument("--lora-r", type=int, default=64)
    p.add_argument("--lora-alpha", type=int, default=128)
    p.add_argument("--lora-dropout", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--grad-ckpt", action="store_true", help="Bellek az ise aç (yavaşlatır)")
    args = p.parse_args()

    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32

    tok = AutoTokenizer.from_pretrained(args.base_model)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    # Veri
    examples, skipped = [], 0
    with open(args.data, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            ex = encode_example(tok, r["prompt"], r["completion"], args.max_len)
            if ex is None:
                skipped += 1
            else:
                examples.append(ex)
    print(f"{len(examples)} örnek yüklendi ({skipped} tanesi {args.max_len} token'dan uzun olduğu için atıldı)")

    # Model
    model = AutoModelForCausalLM.from_pretrained(args.base_model, torch_dtype=dtype).to(device)
    if args.grad_ckpt:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
    lora = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    params = [p_ for p_ in model.parameters() if p_.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)

    steps_per_epoch = math.ceil(len(examples) / (args.micro_batch * args.grad_accum))
    total_steps = steps_per_epoch * args.epochs
    warmup = max(1, int(0.03 * total_steps))
    print(f"Toplam {total_steps} adım ({steps_per_epoch} adım/epoch), etkili batch {args.micro_batch * args.grad_accum}")

    model.train()
    step, t0 = 0, time.time()
    for epoch in range(args.epochs):
        random.shuffle(examples)
        micro_batches = [examples[i:i + args.micro_batch] for i in range(0, len(examples), args.micro_batch)]
        for g in range(0, len(micro_batches), args.grad_accum):
            group = micro_batches[g:g + args.grad_accum]
            for pg in opt.param_groups:
                pg["lr"] = lr_at(step, total_steps, warmup, args.lr)
            loss_sum = 0.0
            for mb in group:
                ids, lab, mask = pad_batch(mb, tok.pad_token_id)
                ids = torch.tensor(ids, device=device)
                lab = torch.tensor(lab, device=device)
                mask = torch.tensor(mask, device=device)
                with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=(device == "cuda")):
                    out = model(input_ids=ids, attention_mask=mask, labels=lab)
                (out.loss / len(group)).backward()
                loss_sum += out.loss.item() / len(group)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % 10 == 0 or step == total_steps:
                print(f"epoch {epoch + 1}/{args.epochs} adım {step}/{total_steps} kayıp {loss_sum:.4f} "
                      f"lr {opt.param_groups[0]['lr']:.2e} {time.time() - t0:.0f} sn", flush=True)

    os.makedirs(args.out, exist_ok=True)
    model.save_pretrained(args.out)
    tok.save_pretrained(args.out)
    print(f"Kaydedildi: {args.out}")


if __name__ == "__main__":
    main()
