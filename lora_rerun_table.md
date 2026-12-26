| Config | Trainable params | Val acc (%) mean ± std | F1 (%) mean ± std | Per-seed acc |
|---|---|---|---|---|
| `uniform_r8` | 1,328,642 | 87.01 ± 0.88 | 90.78 ± 0.52 | 86.03, 87.75, 87.25 |
| `variable_r` | 1,325,570 | 86.44 ± 0.99 | 90.37 ± 0.80 | 87.50, 85.54, 86.27 |
| `lora_bottom` | 665,090 | 84.15 ± 0.75 | 88.90 ± 0.55 | 83.33, 84.80, 84.31 |
| `lora_top` | 665,090 | 84.89 ± 0.57 | 89.58 ± 0.41 | 84.56, 84.56, 85.54 |
| `uniform_r8_emb` | 1,578,962 | 86.11 ± 1.63 | 90.18 ± 1.17 | 86.52, 87.50, 84.31 |
| `hybrid_loraB_fftT` | 43,192,322 | 85.78 ± 0.42 | 89.95 ± 0.35 | 86.03, 85.29, 86.03 |
| `hybrid_fftB_loraT` | 43,192,322 | 82.92 ± 1.44 | 88.21 ± 0.92 | 84.56, 81.86, 82.35 |

| Comparison | Δ acc (pp) | 95% CI (paired bootstrap) | Per-seed Δ (pp) |
|---|---|---|---|
| Budget-matched variable rank vs uniform r=8 | -0.57 | [-1.96, +0.74] (CI includes 0) | +1.47, -2.21, -0.98 |
| LoRA top layers vs bottom layers | +0.74 | [-1.63, +3.19] (CI includes 0) | +1.23, -0.25, +1.23 |
| Adding LoRA to the input embedding | -0.90 | [-2.21, +0.41] (CI includes 0) | +0.49, -0.25, -2.94 |
| Hybrid LoRA-bottom + FFT-top vs uniform r=8 | -1.23 | [-3.02, +0.57] (CI includes 0) | +0.00, -2.45, -1.23 |
| Hybrid FFT-bottom + LoRA-top vs uniform r=8 | -4.08 | [-6.21, -1.96] | -1.47, -5.88, -4.90 |
