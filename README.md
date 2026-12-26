<div align="center">

# Auditing & Exploiting LoRA's Low-Rank Assumption

### A matched-budget, multi-seed audit of LoRA design choices on BERT-base (GLUE MRPC)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Zero0311/lora-lowrank-audit/blob/main/lora_rerun_mrpc.ipynb)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)
![Model](https://img.shields.io/badge/Model-BERT--base-yellow)
![Task](https://img.shields.io/badge/Task-GLUE%20MRPC-blue)

</div>

---

## TL;DR

LoRA assumes that fine-tuning updates have low intrinsic rank. This repo measures that assumption and then tests three popular ideas for "exploiting" it: **data-informed variable ranks**, **layer placement**, and **LoRA on the input embedding**. Every config gets **3 seeds** and an **exactly matched trainable-parameter budget**.

> With budgets matched and seeds repeated, **none of the "smarter" LoRA variants beat plain uniform r = 8**. The only clear effect is negative: fully fine-tuning the bottom layers while putting LoRA on top costs **4.1 pp**.

<p align="center"><img src="fig_lora_rerun.png" width="85%" alt="MRPC validation accuracy per configuration, mean ± std over 3 seeds"></p>

## Background

This started as Assignment 1 of *Foundations of LLMs* (AI60213, IIT Kharagpur). The original single-seed run suggested that variable-rank LoRA and embedding LoRA each helped by about 1–2 pp. Re-checking it surfaced two problems:

1. **The variable-rank config wasn't budget-matched.** It used each matrix's raw effective rank (k90 ≈ 50–450) directly as its LoRA rank, giving **37.2M trainable parameters vs 1.3M** for uniform r = 8.
2. **One seed on 408 dev examples can't resolve 1–2 pp.** The binomial standard error alone is about ±1.7 pp.

This repo is the corrected, independent rerun.

## Method

**Step 1: audit the low-rank hypothesis.** Fully fine-tune BERT-base on MRPC, compute ΔW = W_ft − W_pre for all 72 encoder matrices (Q, K, V, O, FFN-in, FFN-out × 12 layers), and record each matrix's effective rank k90: the smallest k whose top-k singular values hold 90% of ‖ΔW‖²_F.

**Step 2: exploit it, fairly.** Seven configurations × seeds {42, 43, 44}. Within a seed, every config shares the classifier initialization and the training-data order, so differences are paired.

| Config | What is adapted | Trainable params |
|---|---|---|
| `uniform_r8` | LoRA r = 8 on all 72 matrices | 1,328,642 |
| `variable_r` | LoRA with r ∝ k90, scaled to the **same budget** (binary search on the scale, integer r ≥ 1) | 1,325,570 (99.8%) |
| `lora_bottom` / `lora_top` | LoRA r = 8 on layers 0–5 / 6–11 only | 665,090 each |
| `uniform_r8_emb` | `uniform_r8` + gather-based LoRA on the input embedding (r = 8) | 1,578,962 |
| `hybrid_loraB_fftT` / `hybrid_fftB_loraT` | LoRA on one half of the layers, full fine-tuning on the other | 43,192,322 |

**Setup:** BERT-base-uncased, α = 16, LoRA lr 5e-4, hybrid lr 1e-4, 4 epochs, batch 32, AdamW with linear warmup, fp16 mixed precision, final-epoch accuracy (no best-epoch selection on dev). Each comparison reports a **paired bootstrap 95% CI** that resamples the 408 dev examples (10,000 draws).

## Results

**Full fine-tuning:** 82.35% MRPC accuracy. Mean k90 by matrix type: FFN-in 341.7, FFN-out 229.1, K 185.1, Q 174.9, V 146.1, O 144.3. FFN-in updates are the highest-rank; value/output projections are the lowest.

| Config | Val acc (%) mean ± std | F1 (%) mean ± std | Per-seed acc |
|---|:---:|:---:|---|
| `uniform_r8` | **87.01 ± 0.88** | 90.78 ± 0.52 | 86.03, 87.75, 87.25 |
| `variable_r` | 86.44 ± 0.99 | 90.37 ± 0.80 | 87.50, 85.54, 86.27 |
| `lora_bottom` | 84.15 ± 0.75 | 88.90 ± 0.55 | 83.33, 84.80, 84.31 |
| `lora_top` | 84.89 ± 0.57 | 89.58 ± 0.41 | 84.56, 84.56, 85.54 |
| `uniform_r8_emb` | 86.11 ± 1.63 | 90.18 ± 1.17 | 86.52, 87.50, 84.31 |
| `hybrid_loraB_fftT` | 85.78 ± 0.42 | 89.95 ± 0.35 | 86.03, 85.29, 86.03 |
| `hybrid_fftB_loraT` | 82.92 ± 1.44 | 88.21 ± 0.92 | 84.56, 81.86, 82.35 |

| Comparison | Δ acc (pp) | 95% CI | Verdict |
|---|:---:|:---:|---|
| Variable rank vs uniform r = 8 (matched budget) | −0.57 | [−1.96, +0.74] | no gain |
| LoRA top vs bottom layers | +0.74 | [−1.63, +3.19] | within noise |
| Adding embedding LoRA | −0.90 | [−2.21, +0.41] | no gain |
| Hybrid LoRA-bottom + FFT-top vs uniform | −1.23 | [−3.02, +0.57] | no gain |
| Hybrid FFT-bottom + LoRA-top vs uniform | **−4.08** | **[−6.21, −1.96]** | **significantly worse** |

**Embedding delta.** The full-FT embedding update ΔE has k90 = 587 over all 30,522 vocabulary rows, and the same 587 over just the 11,563 tokens that occur in MRPC training. Those rows carry nearly all of the change (‖ΔE‖ = 0.485 vs 0.005 for unseen rows), so the high rank reflects real learning rather than weight-decay noise. It is far above the attention matrices (mean k90 144–185), yet adapting the embedding didn't improve accuracy.

## Key takeaways

1. **The low-rank hypothesis holds in degree, not uniformly.** Effective ranks vary about 2.4× across matrix types, and FFN-in is consistently the highest.
2. **Rank structure doesn't translate into better allocation.** Allocating LoRA rank in proportion to the measured rank, at the same budget, does no better than uniform r = 8.
3. **Single-seed LoRA comparisons on small GLUE tasks are unreliable.** Seed-to-seed swings of 1–3 pp are larger than most effects people report.
4. **Mixing mechanisms can hurt.** Full fine-tuning the lower layers at a shared learning rate, with LoRA above, was the only configuration that was significantly worse.

## Reproduce

Open the notebook in Colab with the badge above, select a **T4 GPU**, and click **Run all**. It takes about 20 minutes. Results are saved after every run, so a disconnect resumes where it stopped.

```bash
git clone https://github.com/Zero0311/lora-lowrank-audit.git
cd lora-lowrank-audit
pip install -r requirements.txt
jupyter notebook lora_rerun_mrpc.ipynb   # CUDA GPU recommended
```

## Repository structure

```
lora-lowrank-audit/
├── lora_rerun_mrpc.ipynb      # full pipeline: full-FT audit → 7 configs × 3 seeds → stats & figure
├── lora_rerun_table.md        # summary tables (as printed by the notebook)
├── lora_rerun_results.json    # every run: accuracy, F1, per-example correctness
├── lora_rerun_stats.json      # paired comparisons with bootstrap CIs
├── partA_profile.json         # per-matrix k90/k99 and embedding-delta diagnostics
├── fig_lora_rerun.png
└── requirements.txt
```

## Limitations

- One task (MRPC, 408 dev examples) and one model (BERT-base). The ranking of configs may differ on larger tasks or decoder models.
- Three seeds narrow the uncertainty but don't remove it. Most CIs still span about ±1.5 pp.
- The variable-rank rule uses the standard α/r scaling, so low-rank matrices get a larger update scale. Alternatives such as rsLoRA scaling weren't tested.

## References

- Hu et al., *LoRA: Low-Rank Adaptation of Large Language Models*, ICLR 2022.
- Devlin et al., *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding*, NAACL 2019.
- Dolan & Brockett, *Automatically Constructing a Corpus of Sentential Paraphrases* (MRPC), IWP 2005.

<div align="center">

Made by [Zero0311](https://github.com/Zero0311)

</div>
