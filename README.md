# Farklı Öğretmenlerden Eğitilen Uzmanların OPD ile Birleştirilmesi

Qwen3-1.7B-Base modeli, üç öğretmen modelin GSM8K çözümleriyle eğitilir. Elde edilen üç uzman, OPD (on-policy distillation) ile tek modelde birleştirilir.

Öğretmenler: Qwen3.8-27B, Phi-4-mini-instruct, Llama-3.2-3B-Instruct

## Sonuçlar (1319 test sorusu)

| Model | Eğitim | Doğruluk |
|---|---|---|
| Taban | Yok | %77,3 |
| Uzman: Llama | Soru başına 1 çözüm | %77,3 |
| Uzman: Phi | Soru başına 1 çözüm | %80,9 |
| Uzman: Qwen | Soru başına 1 çözüm | %81,0 |
| Çok cevaplı model | Yalnızca Qwen, soru başına 3 çözüm | %80,7 |
| OPD | Üç uzmanın birleşimi | %80,9 |
| Ağırlık ortalaması | Yok | %79,9 |

## Çalıştırma

```bash
pip install -r requirements.txt

# 1. GSM8K'yı indir
python prep_data.py

# 2. Öğretmen cevaplarını topla (her öğretmen için; adlar: qwen27b, phi4mini, llama32_3b)
python collect_answers.py --teacher-name phi4mini --base-url http://localhost:8000/v1 \
    --model microsoft/Phi-4-mini-instruct --split train --limit 3000
# Qwen'de düşünme kipi kapalıdır: --extra-json '{"chat_template_kwargs": {"enable_thinking": false}}'
# Qwen için ek çözümler: aynı komut, --n-samples 3 --temperature 0.8

# 3. Eğitim verisini hazırla
python build_data.py

# 4. Üç uzmanı ve çok cevaplı modeli eğit
for m in qwen27b phi4mini llama32_3b cok_cevapli; do
    python train_sft.py --data data/sft_$m.jsonl --out checkpoints/$m --micro-batch 2 --grad-accum 16 --grad-ckpt
done

# 5. Uzmanları birleştir
python opd_merge.py --init base --questions data/questions.jsonl --prompts-per-step 32 --steps 150 \
    --lr 1e-4 --grad-ckpt --out checkpoints/opd
python opd_merge.py --init avg --steps 0 --questions data/questions.jsonl --out checkpoints/avg

# 6. Test et (her model için)
vllm serve Qwen/Qwen3-1.7B-Base --port 8300 --max-model-len 2048 --enable-lora --max-lora-rank 256 \
    --lora-modules opd=checkpoints/opd
python collect_answers.py --teacher-name eval_opd --base-url http://localhost:8300/v1 --model opd \
    --split test --completions --no-stop --max-tokens 1024
# Taban model --no-stop olmadan test edilir

# 7. Sonuçlar
python summarize_eval.py
python paired_test.py --ref opd
```
