

---

## [W2-1] Implement + train Class-weighted CE
*Tuần 2 · Baseline · 17/11 · TV2 · 2026-11-21 08:32 · git `n/a`*

- Split lesion-level (seed split 42), metric trên **val** · ResNet-50 (timm, pretrained), AdamW lr 0.0001, wd 1e-2, cosine, bs 32, 15 epoch · runs 1/1

### Kết quả từng run (%, ECE×100)
|    | method   |   seed |   macro_f1 |   rare3 |   bal_acc |   ece |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|---:|:---------|-------:|-----------:|--------:|----------:|------:|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
|  0 | wce      |     42 |      68.23 |   82.33 |     73.92 |  4.04 |       81.63 |     70.15 |     51.66 |    70.37 |     66.01 |    82.64 |         95 |

### Recall từng lớp (%), trung bình theo seed; lớp hiếm: akiec, vasc, df
| method   |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|:---------|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
| wce      |        81.6 |      70.1 |      51.7 |     70.4 |        66 |     82.6 |         95 |

### Câu mô tả (EN, dán thẳng vào báo cáo)
- **Weighted CE**: Macro-F1 68.2%, Rare-3 recall 82.3% (on val, n=1 seed).

---

## [W2-2] Implement + train Focal Loss
*Tuần 2 · Baseline · 17/11 · TV2 · 2026-11-21 08:32 · git `n/a`*

- Split lesion-level (seed split 42), metric trên **val** · ResNet-50 (timm, pretrained), AdamW lr 0.0001, wd 1e-2, cosine, bs 32, 15 epoch · runs 1/1

### Kết quả từng run (%, ECE×100)
|    | method   |   seed |   macro_f1 |   rare3 |   bal_acc |   ece |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|---:|:---------|-------:|-----------:|--------:|----------:|------:|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
|  0 | focal    |     42 |      63.47 |   54.79 |     61.55 |  6.59 |       63.27 |     67.16 |     58.28 |    11.11 |     46.41 |    94.59 |         90 |

### Recall từng lớp (%), trung bình theo seed; lớp hiếm: akiec, vasc, df
| method   |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|:---------|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
| focal    |        63.3 |      67.2 |      58.3 |     11.1 |      46.4 |     94.6 |         90 |

### Câu mô tả (EN, dán thẳng vào báo cáo)
- **Focal (γ=2)**: Macro-F1 63.5%, Rare-3 recall 54.8% (on val, n=1 seed).

---

## [W2-3] Implement + train Logit Adjustment
*Tuần 2 · Baseline · 18/11 · TV2 · 2026-11-21 08:32 · git `n/a`*

- Split lesion-level (seed split 42), metric trên **val** · ResNet-50 (timm, pretrained), AdamW lr 0.0001, wd 1e-2, cosine, bs 32, 15 epoch · runs 1/1

### Kết quả từng run (%, ECE×100)
|    | method    |   seed |   macro_f1 |   rare3 |   bal_acc |   ece |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|---:|:----------|-------:|-----------:|--------:|----------:|------:|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
|  0 | logit_adj |     42 |      61.12 |   74.17 |     70.51 |  2.04 |       63.27 |     71.64 |     58.28 |    59.26 |     55.56 |    85.55 |        100 |

### Recall từng lớp (%), trung bình theo seed; lớp hiếm: akiec, vasc, df
| method    |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|:----------|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
| logit_adj |        63.3 |      71.6 |      58.3 |     59.3 |      55.6 |     85.6 |        100 |

### Câu mô tả (EN, dán thẳng vào báo cáo)
- **LA**: Macro-F1 61.1%, Rare-3 recall 74.2% (on val, n=1 seed).

---

## [W2-4] Implement + train LDAM-style DRW (linear head, s=1)
*Tuần 2 · Baseline · 19/11 · TV2 · 2026-11-21 09:17 · git `n/a`*

- Split lesion-level (seed split 42), metric trên **val** · ResNet-50 (timm, pretrained), AdamW lr 0.0001, wd 1e-2, cosine, bs 32, 15 epoch · runs 1/1

### Kết quả từng run (%, ECE×100)
|    | method   |   seed |   macro_f1 |   rare3 |   bal_acc |   ece |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|---:|:---------|-------:|-----------:|--------:|----------:|------:|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
|  0 | ldam_drw |     42 |      62.15 |   60.29 |     65.25 |  4.55 |       67.35 |     74.63 |     55.63 |    18.52 |     56.21 |     89.4 |         95 |

### Recall từng lớp (%), trung bình theo seed; lớp hiếm: akiec, vasc, df
| method   |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|:---------|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
| ldam_drw |        67.3 |      74.6 |      55.6 |     18.5 |      56.2 |     89.4 |         95 |

### Câu mô tả (EN, dán thẳng vào báo cáo)
- **LDAM-style DRW (linear)**: Macro-F1 62.1%, Rare-3 recall 60.3% (on val, n=1 seed).

---

## [W2-5] Tính Macro-F1 + Per-class Recall (df, vasc, akiec)
*Tuần 2 · Metric · 20/11 · TV2 · 2026-11-21 09:17 · git `n/a`*

- Split lesion-level (seed split 42), metric trên **val** · ResNet-50 (timm, pretrained), AdamW lr 0.0001, wd 1e-2, cosine, bs 32, 15 epoch · runs 5/5

### Kết quả từng run (%, ECE×100)
|    | method    |   seed |   macro_f1 |   rare3 |   bal_acc |   ece |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|---:|:----------|-------:|-----------:|--------:|----------:|------:|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
|  0 | ce        |     42 |      58.32 |   42.99 |     58.2  |  5.25 |       48.98 |     73.13 |     62.25 |     0    |     49.67 |    93.35 |         80 |
|  1 | wce       |     42 |      68.23 |   82.33 |     73.92 |  4.04 |       81.63 |     70.15 |     51.66 |    70.37 |     66.01 |    82.64 |         95 |
|  2 | focal     |     42 |      63.47 |   54.79 |     61.55 |  6.59 |       63.27 |     67.16 |     58.28 |    11.11 |     46.41 |    94.59 |         90 |
|  3 | logit_adj |     42 |      61.12 |   74.17 |     70.51 |  2.04 |       63.27 |     71.64 |     58.28 |    59.26 |     55.56 |    85.55 |        100 |
|  4 | ldam_drw  |     42 |      62.15 |   60.29 |     65.25 |  4.55 |       67.35 |     74.63 |     55.63 |    18.52 |     56.21 |    89.4  |         95 |

### Recall từng lớp (%), trung bình theo seed; lớp hiếm: akiec, vasc, df
| method    |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|:----------|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
| ce        |        49   |      73.1 |      62.3 |      0   |      49.7 |     93.3 |         80 |
| focal     |        63.3 |      67.2 |      58.3 |     11.1 |      46.4 |     94.6 |         90 |
| ldam_drw  |        67.3 |      74.6 |      55.6 |     18.5 |      56.2 |     89.4 |         95 |
| logit_adj |        63.3 |      71.6 |      58.3 |     59.3 |      55.6 |     85.6 |        100 |
| wce       |        81.6 |      70.1 |      51.7 |     70.4 |      66   |     82.6 |         95 |

### Câu mô tả (EN, dán thẳng vào báo cáo)
- **CE**: Macro-F1 58.3%, Rare-3 recall 43.0% (on val, n=1 seed).
- **Weighted CE**: Macro-F1 68.2%, Rare-3 recall 82.3% (on val, n=1 seed).
- **Focal (γ=2)**: Macro-F1 63.5%, Rare-3 recall 54.8% (on val, n=1 seed).
- **LA**: Macro-F1 61.1%, Rare-3 recall 74.2% (on val, n=1 seed).
- **LDAM-style DRW (linear)**: Macro-F1 62.1%, Rare-3 recall 60.3% (on val, n=1 seed).

---

## [W2-1] Implement + train Class-weighted CE
*Tuần 2 · Baseline · 17/11 · TV2 · 2026-11-22 17:21 · git `n/a`*

- Split lesion-level (seed split 42), metric trên **val** · ResNet-50 (timm, pretrained), AdamW lr 0.0001, wd 1e-2, cosine, bs 32, 15 epoch · runs 1/1

### Kết quả từng run (%, ECE×100)
|    | method   |   seed |   macro_f1 |   rare3 |   bal_acc |   ece |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|---:|:---------|-------:|-----------:|--------:|----------:|------:|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
|  0 | wce      |     42 |      68.23 |   82.33 |     73.92 |  4.04 |       81.63 |     70.15 |     51.66 |    70.37 |     66.01 |    82.64 |         95 |

### Recall từng lớp (%), trung bình theo seed; lớp hiếm: akiec, vasc, df
| method   |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|:---------|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
| wce      |        81.6 |      70.1 |      51.7 |     70.4 |        66 |     82.6 |         95 |

### Câu mô tả (EN, dán thẳng vào báo cáo)
- **Weighted CE**: Macro-F1 68.2%, Rare-3 recall 82.3% (on val, n=1 seed).

---

## [W2-2] Implement + train Focal Loss
*Tuần 2 · Baseline · 17/11 · TV2 · 2026-11-22 17:21 · git `n/a`*

- Split lesion-level (seed split 42), metric trên **val** · ResNet-50 (timm, pretrained), AdamW lr 0.0001, wd 1e-2, cosine, bs 32, 15 epoch · runs 1/1

### Kết quả từng run (%, ECE×100)
|    | method   |   seed |   macro_f1 |   rare3 |   bal_acc |   ece |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|---:|:---------|-------:|-----------:|--------:|----------:|------:|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
|  0 | focal    |     42 |      63.47 |   54.79 |     61.55 |  6.59 |       63.27 |     67.16 |     58.28 |    11.11 |     46.41 |    94.59 |         90 |

### Recall từng lớp (%), trung bình theo seed; lớp hiếm: akiec, vasc, df
| method   |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|:---------|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
| focal    |        63.3 |      67.2 |      58.3 |     11.1 |      46.4 |     94.6 |         90 |

### Câu mô tả (EN, dán thẳng vào báo cáo)
- **Focal (γ=2)**: Macro-F1 63.5%, Rare-3 recall 54.8% (on val, n=1 seed).

---

## [W2-3] Implement + train Logit Adjustment
*Tuần 2 · Baseline · 18/11 · TV2 · 2026-11-22 17:21 · git `n/a`*

- Split lesion-level (seed split 42), metric trên **val** · ResNet-50 (timm, pretrained), AdamW lr 0.0001, wd 1e-2, cosine, bs 32, 15 epoch · runs 1/1

### Kết quả từng run (%, ECE×100)
|    | method    |   seed |   macro_f1 |   rare3 |   bal_acc |   ece |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|---:|:----------|-------:|-----------:|--------:|----------:|------:|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
|  0 | logit_adj |     42 |      61.12 |   74.17 |     70.51 |  2.04 |       63.27 |     71.64 |     58.28 |    59.26 |     55.56 |    85.55 |        100 |

### Recall từng lớp (%), trung bình theo seed; lớp hiếm: akiec, vasc, df
| method    |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|:----------|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
| logit_adj |        63.3 |      71.6 |      58.3 |     59.3 |      55.6 |     85.6 |        100 |

### Câu mô tả (EN, dán thẳng vào báo cáo)
- **LA**: Macro-F1 61.1%, Rare-3 recall 74.2% (on val, n=1 seed).

---

## [W2-4] Implement + train LDAM-style DRW (linear head, s=1)
*Tuần 2 · Baseline · 19/11 · TV2 · 2026-11-22 17:21 · git `n/a`*

- Split lesion-level (seed split 42), metric trên **val** · ResNet-50 (timm, pretrained), AdamW lr 0.0001, wd 1e-2, cosine, bs 32, 15 epoch · runs 1/1

### Kết quả từng run (%, ECE×100)
|    | method   |   seed |   macro_f1 |   rare3 |   bal_acc |   ece |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|---:|:---------|-------:|-----------:|--------:|----------:|------:|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
|  0 | ldam_drw |     42 |      62.15 |   60.29 |     65.25 |  4.55 |       67.35 |     74.63 |     55.63 |    18.52 |     56.21 |     89.4 |         95 |

### Recall từng lớp (%), trung bình theo seed; lớp hiếm: akiec, vasc, df
| method   |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|:---------|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
| ldam_drw |        67.3 |      74.6 |      55.6 |     18.5 |      56.2 |     89.4 |         95 |

### Câu mô tả (EN, dán thẳng vào báo cáo)
- **LDAM-style DRW (linear)**: Macro-F1 62.1%, Rare-3 recall 60.3% (on val, n=1 seed).

---

## [W2-5] Tính Macro-F1 + Per-class Recall (df, vasc, akiec)
*Tuần 2 · Metric · 20/11 · TV2 · 2026-11-22 17:21 · git `n/a`*

- Split lesion-level (seed split 42), metric trên **val** · ResNet-50 (timm, pretrained), AdamW lr 0.0001, wd 1e-2, cosine, bs 32, 15 epoch · runs 5/5

### Kết quả từng run (%, ECE×100)
|    | method    |   seed |   macro_f1 |   rare3 |   bal_acc |   ece |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|---:|:----------|-------:|-----------:|--------:|----------:|------:|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
|  0 | ce        |     42 |      58.32 |   42.99 |     58.2  |  5.25 |       48.98 |     73.13 |     62.25 |     0    |     49.67 |    93.35 |         80 |
|  1 | wce       |     42 |      68.23 |   82.33 |     73.92 |  4.04 |       81.63 |     70.15 |     51.66 |    70.37 |     66.01 |    82.64 |         95 |
|  2 | focal     |     42 |      63.47 |   54.79 |     61.55 |  6.59 |       63.27 |     67.16 |     58.28 |    11.11 |     46.41 |    94.59 |         90 |
|  3 | logit_adj |     42 |      61.12 |   74.17 |     70.51 |  2.04 |       63.27 |     71.64 |     58.28 |    59.26 |     55.56 |    85.55 |        100 |
|  4 | ldam_drw  |     42 |      62.15 |   60.29 |     65.25 |  4.55 |       67.35 |     74.63 |     55.63 |    18.52 |     56.21 |    89.4  |         95 |

### Recall từng lớp (%), trung bình theo seed; lớp hiếm: akiec, vasc, df
| method    |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|:----------|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
| ce        |        49   |      73.1 |      62.3 |      0   |      49.7 |     93.3 |         80 |
| focal     |        63.3 |      67.2 |      58.3 |     11.1 |      46.4 |     94.6 |         90 |
| ldam_drw  |        67.3 |      74.6 |      55.6 |     18.5 |      56.2 |     89.4 |         95 |
| logit_adj |        63.3 |      71.6 |      58.3 |     59.3 |      55.6 |     85.6 |        100 |
| wce       |        81.6 |      70.1 |      51.7 |     70.4 |      66   |     82.6 |         95 |

### Câu mô tả (EN, dán thẳng vào báo cáo)
- **CE**: Macro-F1 58.3%, Rare-3 recall 43.0% (on val, n=1 seed).
- **Weighted CE**: Macro-F1 68.2%, Rare-3 recall 82.3% (on val, n=1 seed).
- **Focal (γ=2)**: Macro-F1 63.5%, Rare-3 recall 54.8% (on val, n=1 seed).
- **LA**: Macro-F1 61.1%, Rare-3 recall 74.2% (on val, n=1 seed).
- **LDAM-style DRW (linear)**: Macro-F1 62.1%, Rare-3 recall 60.3% (on val, n=1 seed).

---

## [W2-6] Bảng so sánh baseline dưới lesion split
*Tuần 2 · Deliverable · 21–22/11 · TV2 · 2026-11-22 20:42 · git `n/a`*

- Split lesion-level (seed split 42), metric trên **val** · ResNet-50 (timm, pretrained), AdamW lr 0.0001, wd 1e-2, cosine, bs 32, 15 epoch · runs 10/10

### Kết quả từng run (%, ECE×100)
|    | method    |   seed |   macro_f1 |   rare3 |   bal_acc |   ece |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|---:|:----------|-------:|-----------:|--------:|----------:|------:|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
|  0 | ce        |     42 |      58.32 |   42.99 |     58.2  |  5.25 |       48.98 |     73.13 |     62.25 |     0    |     49.67 |    93.35 |         80 |
|  1 | ce        |     43 |      59.95 |   46.7  |     58.09 |  5.4  |       55.1  |     71.64 |     52.98 |     0    |     46.41 |    95.53 |         85 |
|  2 | wce       |     42 |      68.23 |   82.33 |     73.92 |  4.04 |       81.63 |     70.15 |     51.66 |    70.37 |     66.01 |    82.64 |         95 |
|  3 | wce       |     43 |      67.13 |   78.5  |     73.64 |  2.58 |       77.55 |     77.61 |     58.94 |    62.96 |     63.4  |    80.04 |         95 |
|  4 | focal     |     42 |      63.47 |   54.79 |     61.55 |  6.59 |       63.27 |     67.16 |     58.28 |    11.11 |     46.41 |    94.59 |         90 |
|  5 | focal     |     43 |      64.42 |   58.37 |     62.42 |  6.01 |       65.31 |     76.12 |     54.3  |    14.81 |     36.6  |    94.8  |         95 |
|  6 | logit_adj |     42 |      61.12 |   74.17 |     70.51 |  2.04 |       63.27 |     71.64 |     58.28 |    59.26 |     55.56 |    85.55 |        100 |
|  7 | logit_adj |     43 |      64.03 |   72.08 |     71.82 |  2.48 |       69.39 |     85.07 |     56.95 |    51.85 |     58.17 |    86.28 |         95 |
|  8 | ldam_drw  |     42 |      62.15 |   60.29 |     65.25 |  4.55 |       67.35 |     74.63 |     55.63 |    18.52 |     56.21 |    89.4  |         95 |
|  9 | ldam_drw  |     43 |      63.21 |   60.16 |     65.43 |  4.1  |       63.27 |     71.64 |     59.6  |    22.22 |     56.86 |    89.4  |         95 |

### Mean ± std theo seed
|                         | macro_f1     | rare3        | bal_acc      | ece         |
|:------------------------|:-------------|:-------------|:-------------|:------------|
| CE                      | 59.13 ± 1.15 | 44.85 ± 2.62 | 58.15 ± 0.07 | 5.32 ± 0.11 |
| Weighted CE             | 67.68 ± 0.77 | 80.42 ± 2.71 | 73.78 ± 0.20 | 3.31 ± 1.03 |
| Focal (γ=2)             | 63.95 ± 0.67 | 56.58 ± 2.53 | 61.98 ± 0.62 | 6.30 ± 0.40 |
| LA                      | 62.58 ± 2.06 | 73.13 ± 1.48 | 71.16 ± 0.93 | 2.26 ± 0.31 |
| LDAM-style DRW (linear) | 62.68 ± 0.75 | 60.23 ± 0.09 | 65.34 ± 0.13 | 4.33 ± 0.32 |

### Recall từng lớp (%), trung bình theo seed; lớp hiếm: akiec, vasc, df
| method    |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|:----------|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
| ce        |        52   |      72.4 |      57.6 |      0   |      48   |     94.4 |       82.5 |
| focal     |        64.3 |      71.6 |      56.3 |     13   |      41.5 |     94.7 |       92.5 |
| ldam_drw  |        65.3 |      73.1 |      57.6 |     20.4 |      56.5 |     89.4 |       95   |
| logit_adj |        66.3 |      78.4 |      57.6 |     55.6 |      56.9 |     85.9 |       97.5 |
| wce       |        79.6 |      73.9 |      55.3 |     66.7 |      64.7 |     81.3 |       95   |

### Câu mô tả (EN, dán thẳng vào báo cáo)
- **CE**: Macro-F1 59.1%, Rare-3 recall 44.8% (on val, n=2 seeds).
- **Weighted CE**: Macro-F1 67.7%, Rare-3 recall 80.4% (on val, n=2 seeds).
- **Focal (γ=2)**: Macro-F1 63.9%, Rare-3 recall 56.6% (on val, n=2 seeds).
- **LA**: Macro-F1 62.6%, Rare-3 recall 73.1% (on val, n=2 seeds).
- **LDAM-style DRW (linear)**: Macro-F1 62.7%, Rare-3 recall 60.2% (on val, n=2 seeds).

---

## [W2-1] Implement + train Class-weighted CE
*Tuần 2 · Baseline · 17/11 · TV2 · 2026-11-24 03:57 · git `n/a`*

- Split lesion-level (seed split 42), metric trên **val** · ResNet-50 (timm, pretrained), AdamW lr 0.0001, wd 1e-2, cosine, bs 32, 15 epoch · runs 1/1

### Kết quả từng run (%, ECE×100)
|    | method   |   seed |   macro_f1 |   rare3 |   bal_acc |   ece |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|---:|:---------|-------:|-----------:|--------:|----------:|------:|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
|  0 | wce      |     42 |      68.23 |   82.33 |     73.92 |  4.04 |       81.63 |     70.15 |     51.66 |    70.37 |     66.01 |    82.64 |         95 |

### Recall từng lớp (%), trung bình theo seed; lớp hiếm: akiec, vasc, df
| method   |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|:---------|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
| wce      |        81.6 |      70.1 |      51.7 |     70.4 |        66 |     82.6 |         95 |

### Câu mô tả (EN, dán thẳng vào báo cáo)
- **Weighted CE**: Macro-F1 68.2%, Rare-3 recall 82.3% (on val, n=1 seed).

---

## [W2-2] Implement + train Focal Loss
*Tuần 2 · Baseline · 17/11 · TV2 · 2026-11-24 03:57 · git `n/a`*

- Split lesion-level (seed split 42), metric trên **val** · ResNet-50 (timm, pretrained), AdamW lr 0.0001, wd 1e-2, cosine, bs 32, 15 epoch · runs 1/1

### Kết quả từng run (%, ECE×100)
|    | method   |   seed |   macro_f1 |   rare3 |   bal_acc |   ece |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|---:|:---------|-------:|-----------:|--------:|----------:|------:|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
|  0 | focal    |     42 |      63.47 |   54.79 |     61.55 |  6.59 |       63.27 |     67.16 |     58.28 |    11.11 |     46.41 |    94.59 |         90 |

### Recall từng lớp (%), trung bình theo seed; lớp hiếm: akiec, vasc, df
| method   |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|:---------|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
| focal    |        63.3 |      67.2 |      58.3 |     11.1 |      46.4 |     94.6 |         90 |

### Câu mô tả (EN, dán thẳng vào báo cáo)
- **Focal (γ=2)**: Macro-F1 63.5%, Rare-3 recall 54.8% (on val, n=1 seed).

---

## [W2-3] Implement + train Logit Adjustment
*Tuần 2 · Baseline · 18/11 · TV2 · 2026-11-24 03:57 · git `n/a`*

- Split lesion-level (seed split 42), metric trên **val** · ResNet-50 (timm, pretrained), AdamW lr 0.0001, wd 1e-2, cosine, bs 32, 15 epoch · runs 1/1

### Kết quả từng run (%, ECE×100)
|    | method    |   seed |   macro_f1 |   rare3 |   bal_acc |   ece |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|---:|:----------|-------:|-----------:|--------:|----------:|------:|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
|  0 | logit_adj |     42 |      61.12 |   74.17 |     70.51 |  2.04 |       63.27 |     71.64 |     58.28 |    59.26 |     55.56 |    85.55 |        100 |

### Recall từng lớp (%), trung bình theo seed; lớp hiếm: akiec, vasc, df
| method    |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|:----------|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
| logit_adj |        63.3 |      71.6 |      58.3 |     59.3 |      55.6 |     85.6 |        100 |

### Câu mô tả (EN, dán thẳng vào báo cáo)
- **LA**: Macro-F1 61.1%, Rare-3 recall 74.2% (on val, n=1 seed).

---

## [W2-4] Implement + train LDAM-style DRW (linear head, s=1)
*Tuần 2 · Baseline · 19/11 · TV2 · 2026-11-24 03:57 · git `n/a`*

- Split lesion-level (seed split 42), metric trên **val** · ResNet-50 (timm, pretrained), AdamW lr 0.0001, wd 1e-2, cosine, bs 32, 15 epoch · runs 1/1

### Kết quả từng run (%, ECE×100)
|    | method   |   seed |   macro_f1 |   rare3 |   bal_acc |   ece |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|---:|:---------|-------:|-----------:|--------:|----------:|------:|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
|  0 | ldam_drw |     42 |      62.15 |   60.29 |     65.25 |  4.55 |       67.35 |     74.63 |     55.63 |    18.52 |     56.21 |     89.4 |         95 |

### Recall từng lớp (%), trung bình theo seed; lớp hiếm: akiec, vasc, df
| method   |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|:---------|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
| ldam_drw |        67.3 |      74.6 |      55.6 |     18.5 |      56.2 |     89.4 |         95 |

### Câu mô tả (EN, dán thẳng vào báo cáo)
- **LDAM-style DRW (linear)**: Macro-F1 62.1%, Rare-3 recall 60.3% (on val, n=1 seed).

---

## [W2-5] Tính Macro-F1 + Per-class Recall (df, vasc, akiec)
*Tuần 2 · Metric · 20/11 · TV2 · 2026-11-24 03:57 · git `n/a`*

- Split lesion-level (seed split 42), metric trên **val** · ResNet-50 (timm, pretrained), AdamW lr 0.0001, wd 1e-2, cosine, bs 32, 15 epoch · runs 5/5

### Kết quả từng run (%, ECE×100)
|    | method    |   seed |   macro_f1 |   rare3 |   bal_acc |   ece |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|---:|:----------|-------:|-----------:|--------:|----------:|------:|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
|  0 | ce        |     42 |      58.32 |   42.99 |     58.2  |  5.25 |       48.98 |     73.13 |     62.25 |     0    |     49.67 |    93.35 |         80 |
|  1 | wce       |     42 |      68.23 |   82.33 |     73.92 |  4.04 |       81.63 |     70.15 |     51.66 |    70.37 |     66.01 |    82.64 |         95 |
|  2 | focal     |     42 |      63.47 |   54.79 |     61.55 |  6.59 |       63.27 |     67.16 |     58.28 |    11.11 |     46.41 |    94.59 |         90 |
|  3 | logit_adj |     42 |      61.12 |   74.17 |     70.51 |  2.04 |       63.27 |     71.64 |     58.28 |    59.26 |     55.56 |    85.55 |        100 |
|  4 | ldam_drw  |     42 |      62.15 |   60.29 |     65.25 |  4.55 |       67.35 |     74.63 |     55.63 |    18.52 |     56.21 |    89.4  |         95 |

### Recall từng lớp (%), trung bình theo seed; lớp hiếm: akiec, vasc, df
| method    |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|:----------|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
| ce        |        49   |      73.1 |      62.3 |      0   |      49.7 |     93.3 |         80 |
| focal     |        63.3 |      67.2 |      58.3 |     11.1 |      46.4 |     94.6 |         90 |
| ldam_drw  |        67.3 |      74.6 |      55.6 |     18.5 |      56.2 |     89.4 |         95 |
| logit_adj |        63.3 |      71.6 |      58.3 |     59.3 |      55.6 |     85.6 |        100 |
| wce       |        81.6 |      70.1 |      51.7 |     70.4 |      66   |     82.6 |         95 |

### Câu mô tả (EN, dán thẳng vào báo cáo)
- **CE**: Macro-F1 58.3%, Rare-3 recall 43.0% (on val, n=1 seed).
- **Weighted CE**: Macro-F1 68.2%, Rare-3 recall 82.3% (on val, n=1 seed).
- **Focal (γ=2)**: Macro-F1 63.5%, Rare-3 recall 54.8% (on val, n=1 seed).
- **LA**: Macro-F1 61.1%, Rare-3 recall 74.2% (on val, n=1 seed).
- **LDAM-style DRW (linear)**: Macro-F1 62.1%, Rare-3 recall 60.3% (on val, n=1 seed).

---

## [W2-6] Bảng so sánh baseline dưới lesion split
*Tuần 2 · Deliverable · 21–22/11 · TV2 · 2026-11-24 03:57 · git `n/a`*

- Split lesion-level (seed split 42), metric trên **val** · ResNet-50 (timm, pretrained), AdamW lr 0.0001, wd 1e-2, cosine, bs 32, 15 epoch · runs 10/10

### Kết quả từng run (%, ECE×100)
|    | method    |   seed |   macro_f1 |   rare3 |   bal_acc |   ece |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|---:|:----------|-------:|-----------:|--------:|----------:|------:|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
|  0 | ce        |     42 |      58.32 |   42.99 |     58.2  |  5.25 |       48.98 |     73.13 |     62.25 |     0    |     49.67 |    93.35 |         80 |
|  1 | ce        |     43 |      59.95 |   46.7  |     58.09 |  5.4  |       55.1  |     71.64 |     52.98 |     0    |     46.41 |    95.53 |         85 |
|  2 | wce       |     42 |      68.23 |   82.33 |     73.92 |  4.04 |       81.63 |     70.15 |     51.66 |    70.37 |     66.01 |    82.64 |         95 |
|  3 | wce       |     43 |      67.13 |   78.5  |     73.64 |  2.58 |       77.55 |     77.61 |     58.94 |    62.96 |     63.4  |    80.04 |         95 |
|  4 | focal     |     42 |      63.47 |   54.79 |     61.55 |  6.59 |       63.27 |     67.16 |     58.28 |    11.11 |     46.41 |    94.59 |         90 |
|  5 | focal     |     43 |      64.42 |   58.37 |     62.42 |  6.01 |       65.31 |     76.12 |     54.3  |    14.81 |     36.6  |    94.8  |         95 |
|  6 | logit_adj |     42 |      61.12 |   74.17 |     70.51 |  2.04 |       63.27 |     71.64 |     58.28 |    59.26 |     55.56 |    85.55 |        100 |
|  7 | logit_adj |     43 |      64.03 |   72.08 |     71.82 |  2.48 |       69.39 |     85.07 |     56.95 |    51.85 |     58.17 |    86.28 |         95 |
|  8 | ldam_drw  |     42 |      62.15 |   60.29 |     65.25 |  4.55 |       67.35 |     74.63 |     55.63 |    18.52 |     56.21 |    89.4  |         95 |
|  9 | ldam_drw  |     43 |      63.21 |   60.16 |     65.43 |  4.1  |       63.27 |     71.64 |     59.6  |    22.22 |     56.86 |    89.4  |         95 |

### Mean ± std theo seed
|                         | macro_f1     | rare3        | bal_acc      | ece         |
|:------------------------|:-------------|:-------------|:-------------|:------------|
| CE                      | 59.13 ± 1.15 | 44.85 ± 2.62 | 58.15 ± 0.07 | 5.32 ± 0.11 |
| Weighted CE             | 67.68 ± 0.77 | 80.42 ± 2.71 | 73.78 ± 0.20 | 3.31 ± 1.03 |
| Focal (γ=2)             | 63.95 ± 0.67 | 56.58 ± 2.53 | 61.98 ± 0.62 | 6.30 ± 0.40 |
| LA                      | 62.58 ± 2.06 | 73.13 ± 1.48 | 71.16 ± 0.93 | 2.26 ± 0.31 |
| LDAM-style DRW (linear) | 62.68 ± 0.75 | 60.23 ± 0.09 | 65.34 ± 0.13 | 4.33 ± 0.32 |

### Recall từng lớp (%), trung bình theo seed; lớp hiếm: akiec, vasc, df
| method    |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|:----------|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
| ce        |        52   |      72.4 |      57.6 |      0   |      48   |     94.4 |       82.5 |
| focal     |        64.3 |      71.6 |      56.3 |     13   |      41.5 |     94.7 |       92.5 |
| ldam_drw  |        65.3 |      73.1 |      57.6 |     20.4 |      56.5 |     89.4 |       95   |
| logit_adj |        66.3 |      78.4 |      57.6 |     55.6 |      56.9 |     85.9 |       97.5 |
| wce       |        79.6 |      73.9 |      55.3 |     66.7 |      64.7 |     81.3 |       95   |

### Câu mô tả (EN, dán thẳng vào báo cáo)
- **CE**: Macro-F1 59.1%, Rare-3 recall 44.8% (on val, n=2 seeds).
- **Weighted CE**: Macro-F1 67.7%, Rare-3 recall 80.4% (on val, n=2 seeds).
- **Focal (γ=2)**: Macro-F1 63.9%, Rare-3 recall 56.6% (on val, n=2 seeds).
- **LA**: Macro-F1 62.6%, Rare-3 recall 73.1% (on val, n=2 seeds).
- **LDAM-style DRW (linear)**: Macro-F1 62.7%, Rare-3 recall 60.2% (on val, n=2 seeds).

---

## [W2-1] Implement + train Class-weighted CE
*Tuần 2 · Baseline · 17/11 · TV2 · 2026-11-24 14:47 · git `n/a`*

- Split lesion-level (seed split 42), metric trên **val** · ResNet-50 (timm, pretrained), AdamW lr 0.0001, wd 1e-2, cosine, bs 32, 15 epoch · runs 1/1

### Kết quả từng run (%, ECE×100)
|    | method   |   seed |   macro_f1 |   rare3 |   bal_acc |   ece |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|---:|:---------|-------:|-----------:|--------:|----------:|------:|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
|  0 | wce      |     42 |      68.23 |   82.33 |     73.92 |  4.04 |       81.63 |     70.15 |     51.66 |    70.37 |     66.01 |    82.64 |         95 |

### Recall từng lớp (%), trung bình theo seed; lớp hiếm: akiec, vasc, df
| method   |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|:---------|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
| wce      |        81.6 |      70.1 |      51.7 |     70.4 |        66 |     82.6 |         95 |

### Câu mô tả (EN, dán thẳng vào báo cáo)
- **Weighted CE**: Macro-F1 68.2%, Rare-3 recall 82.3% (on val, n=1 seed).

---

## [W2-2] Implement + train Focal Loss
*Tuần 2 · Baseline · 17/11 · TV2 · 2026-11-24 14:47 · git `n/a`*

- Split lesion-level (seed split 42), metric trên **val** · ResNet-50 (timm, pretrained), AdamW lr 0.0001, wd 1e-2, cosine, bs 32, 15 epoch · runs 1/1

### Kết quả từng run (%, ECE×100)
|    | method   |   seed |   macro_f1 |   rare3 |   bal_acc |   ece |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|---:|:---------|-------:|-----------:|--------:|----------:|------:|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
|  0 | focal    |     42 |      63.47 |   54.79 |     61.55 |  6.59 |       63.27 |     67.16 |     58.28 |    11.11 |     46.41 |    94.59 |         90 |

### Recall từng lớp (%), trung bình theo seed; lớp hiếm: akiec, vasc, df
| method   |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|:---------|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
| focal    |        63.3 |      67.2 |      58.3 |     11.1 |      46.4 |     94.6 |         90 |

### Câu mô tả (EN, dán thẳng vào báo cáo)
- **Focal (γ=2)**: Macro-F1 63.5%, Rare-3 recall 54.8% (on val, n=1 seed).

---

## [W2-3] Implement + train Logit Adjustment
*Tuần 2 · Baseline · 18/11 · TV2 · 2026-11-24 14:47 · git `n/a`*

- Split lesion-level (seed split 42), metric trên **val** · ResNet-50 (timm, pretrained), AdamW lr 0.0001, wd 1e-2, cosine, bs 32, 15 epoch · runs 1/1

### Kết quả từng run (%, ECE×100)
|    | method    |   seed |   macro_f1 |   rare3 |   bal_acc |   ece |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|---:|:----------|-------:|-----------:|--------:|----------:|------:|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
|  0 | logit_adj |     42 |      61.12 |   74.17 |     70.51 |  2.04 |       63.27 |     71.64 |     58.28 |    59.26 |     55.56 |    85.55 |        100 |

### Recall từng lớp (%), trung bình theo seed; lớp hiếm: akiec, vasc, df
| method    |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|:----------|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
| logit_adj |        63.3 |      71.6 |      58.3 |     59.3 |      55.6 |     85.6 |        100 |

### Câu mô tả (EN, dán thẳng vào báo cáo)
- **LA**: Macro-F1 61.1%, Rare-3 recall 74.2% (on val, n=1 seed).

---

## [W2-4] Implement + train LDAM-style DRW (linear head, s=1)
*Tuần 2 · Baseline · 19/11 · TV2 · 2026-11-24 14:47 · git `n/a`*

- Split lesion-level (seed split 42), metric trên **val** · ResNet-50 (timm, pretrained), AdamW lr 0.0001, wd 1e-2, cosine, bs 32, 15 epoch · runs 1/1

### Kết quả từng run (%, ECE×100)
|    | method   |   seed |   macro_f1 |   rare3 |   bal_acc |   ece |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|---:|:---------|-------:|-----------:|--------:|----------:|------:|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
|  0 | ldam_drw |     42 |      62.15 |   60.29 |     65.25 |  4.55 |       67.35 |     74.63 |     55.63 |    18.52 |     56.21 |     89.4 |         95 |

### Recall từng lớp (%), trung bình theo seed; lớp hiếm: akiec, vasc, df
| method   |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|:---------|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
| ldam_drw |        67.3 |      74.6 |      55.6 |     18.5 |      56.2 |     89.4 |         95 |

### Câu mô tả (EN, dán thẳng vào báo cáo)
- **LDAM-style DRW (linear)**: Macro-F1 62.1%, Rare-3 recall 60.3% (on val, n=1 seed).

---

## [W2-5] Tính Macro-F1 + Per-class Recall (df, vasc, akiec)
*Tuần 2 · Metric · 20/11 · TV2 · 2026-11-24 14:47 · git `n/a`*

- Split lesion-level (seed split 42), metric trên **val** · ResNet-50 (timm, pretrained), AdamW lr 0.0001, wd 1e-2, cosine, bs 32, 15 epoch · runs 5/5

### Kết quả từng run (%, ECE×100)
|    | method    |   seed |   macro_f1 |   rare3 |   bal_acc |   ece |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|---:|:----------|-------:|-----------:|--------:|----------:|------:|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
|  0 | ce        |     42 |      58.32 |   42.99 |     58.2  |  5.25 |       48.98 |     73.13 |     62.25 |     0    |     49.67 |    93.35 |         80 |
|  1 | wce       |     42 |      68.23 |   82.33 |     73.92 |  4.04 |       81.63 |     70.15 |     51.66 |    70.37 |     66.01 |    82.64 |         95 |
|  2 | focal     |     42 |      63.47 |   54.79 |     61.55 |  6.59 |       63.27 |     67.16 |     58.28 |    11.11 |     46.41 |    94.59 |         90 |
|  3 | logit_adj |     42 |      61.12 |   74.17 |     70.51 |  2.04 |       63.27 |     71.64 |     58.28 |    59.26 |     55.56 |    85.55 |        100 |
|  4 | ldam_drw  |     42 |      62.15 |   60.29 |     65.25 |  4.55 |       67.35 |     74.63 |     55.63 |    18.52 |     56.21 |    89.4  |         95 |

### Recall từng lớp (%), trung bình theo seed; lớp hiếm: akiec, vasc, df
| method    |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|:----------|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
| ce        |        49   |      73.1 |      62.3 |      0   |      49.7 |     93.3 |         80 |
| focal     |        63.3 |      67.2 |      58.3 |     11.1 |      46.4 |     94.6 |         90 |
| ldam_drw  |        67.3 |      74.6 |      55.6 |     18.5 |      56.2 |     89.4 |         95 |
| logit_adj |        63.3 |      71.6 |      58.3 |     59.3 |      55.6 |     85.6 |        100 |
| wce       |        81.6 |      70.1 |      51.7 |     70.4 |      66   |     82.6 |         95 |

### Câu mô tả (EN, dán thẳng vào báo cáo)
- **CE**: Macro-F1 58.3%, Rare-3 recall 43.0% (on val, n=1 seed).
- **Weighted CE**: Macro-F1 68.2%, Rare-3 recall 82.3% (on val, n=1 seed).
- **Focal (γ=2)**: Macro-F1 63.5%, Rare-3 recall 54.8% (on val, n=1 seed).
- **LA**: Macro-F1 61.1%, Rare-3 recall 74.2% (on val, n=1 seed).
- **LDAM-style DRW (linear)**: Macro-F1 62.1%, Rare-3 recall 60.3% (on val, n=1 seed).

---

## [W2-6] Bảng so sánh baseline dưới lesion split
*Tuần 2 · Deliverable · 21–22/11 · TV2 · 2026-11-24 14:47 · git `n/a`*

- Split lesion-level (seed split 42), metric trên **val** · ResNet-50 (timm, pretrained), AdamW lr 0.0001, wd 1e-2, cosine, bs 32, 15 epoch · runs 10/10

### Kết quả từng run (%, ECE×100)
|    | method    |   seed |   macro_f1 |   rare3 |   bal_acc |   ece |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|---:|:----------|-------:|-----------:|--------:|----------:|------:|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
|  0 | ce        |     42 |      58.32 |   42.99 |     58.2  |  5.25 |       48.98 |     73.13 |     62.25 |     0    |     49.67 |    93.35 |         80 |
|  1 | ce        |     43 |      59.95 |   46.7  |     58.09 |  5.4  |       55.1  |     71.64 |     52.98 |     0    |     46.41 |    95.53 |         85 |
|  2 | wce       |     42 |      68.23 |   82.33 |     73.92 |  4.04 |       81.63 |     70.15 |     51.66 |    70.37 |     66.01 |    82.64 |         95 |
|  3 | wce       |     43 |      67.13 |   78.5  |     73.64 |  2.58 |       77.55 |     77.61 |     58.94 |    62.96 |     63.4  |    80.04 |         95 |
|  4 | focal     |     42 |      63.47 |   54.79 |     61.55 |  6.59 |       63.27 |     67.16 |     58.28 |    11.11 |     46.41 |    94.59 |         90 |
|  5 | focal     |     43 |      64.42 |   58.37 |     62.42 |  6.01 |       65.31 |     76.12 |     54.3  |    14.81 |     36.6  |    94.8  |         95 |
|  6 | logit_adj |     42 |      61.12 |   74.17 |     70.51 |  2.04 |       63.27 |     71.64 |     58.28 |    59.26 |     55.56 |    85.55 |        100 |
|  7 | logit_adj |     43 |      64.03 |   72.08 |     71.82 |  2.48 |       69.39 |     85.07 |     56.95 |    51.85 |     58.17 |    86.28 |         95 |
|  8 | ldam_drw  |     42 |      62.15 |   60.29 |     65.25 |  4.55 |       67.35 |     74.63 |     55.63 |    18.52 |     56.21 |    89.4  |         95 |
|  9 | ldam_drw  |     43 |      63.21 |   60.16 |     65.43 |  4.1  |       63.27 |     71.64 |     59.6  |    22.22 |     56.86 |    89.4  |         95 |

### Mean ± std theo seed
|                         | macro_f1     | rare3        | bal_acc      | ece         |
|:------------------------|:-------------|:-------------|:-------------|:------------|
| CE                      | 59.13 ± 1.15 | 44.85 ± 2.62 | 58.15 ± 0.07 | 5.32 ± 0.11 |
| Weighted CE             | 67.68 ± 0.77 | 80.42 ± 2.71 | 73.78 ± 0.20 | 3.31 ± 1.03 |
| Focal (γ=2)             | 63.95 ± 0.67 | 56.58 ± 2.53 | 61.98 ± 0.62 | 6.30 ± 0.40 |
| LA                      | 62.58 ± 2.06 | 73.13 ± 1.48 | 71.16 ± 0.93 | 2.26 ± 0.31 |
| LDAM-style DRW (linear) | 62.68 ± 0.75 | 60.23 ± 0.09 | 65.34 ± 0.13 | 4.33 ± 0.32 |

### Recall từng lớp (%), trung bình theo seed; lớp hiếm: akiec, vasc, df
| method    |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|:----------|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
| ce        |        52   |      72.4 |      57.6 |      0   |      48   |     94.4 |       82.5 |
| focal     |        64.3 |      71.6 |      56.3 |     13   |      41.5 |     94.7 |       92.5 |
| ldam_drw  |        65.3 |      73.1 |      57.6 |     20.4 |      56.5 |     89.4 |       95   |
| logit_adj |        66.3 |      78.4 |      57.6 |     55.6 |      56.9 |     85.9 |       97.5 |
| wce       |        79.6 |      73.9 |      55.3 |     66.7 |      64.7 |     81.3 |       95   |

### Câu mô tả (EN, dán thẳng vào báo cáo)
- **CE**: Macro-F1 59.1%, Rare-3 recall 44.8% (on val, n=2 seeds).
- **Weighted CE**: Macro-F1 67.7%, Rare-3 recall 80.4% (on val, n=2 seeds).
- **Focal (γ=2)**: Macro-F1 63.9%, Rare-3 recall 56.6% (on val, n=2 seeds).
- **LA**: Macro-F1 62.6%, Rare-3 recall 73.1% (on val, n=2 seeds).
- **LDAM-style DRW (linear)**: Macro-F1 62.7%, Rare-3 recall 60.2% (on val, n=2 seeds).

---

## [W3-1] Implement DH-LA (Logit Adj + hardness weight động)
*Tuần 3 · Method · 24/11 · TV2 · 2026-11-24 15:21 · git `n/a`*

- Split lesion-level (seed split 42), metric trên **val** · ResNet-50 (timm, pretrained), AdamW lr 0.0001, wd 1e-2, cosine, bs 32, 15 epoch · runs 1/1

### Kết quả từng run (%, ECE×100)
|    | method        |   seed |   macro_f1 |   rare3 |   bal_acc |   ece |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|---:|:--------------|-------:|-----------:|--------:|----------:|------:|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
|  0 | dhla_conf_dyn |     42 |       60.7 |   78.13 |     71.98 |     4 |       71.43 |     71.64 |      59.6 |    62.96 |     55.56 |    82.64 |        100 |

### Recall từng lớp (%), trung bình theo seed; lớp hiếm: akiec, vasc, df
| method        |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|:--------------|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
| dhla_conf_dyn |        71.4 |      71.6 |      59.6 |       63 |      55.6 |     82.6 |        100 |

### Câu mô tả (EN, dán thẳng vào báo cáo)
- **DH-LA (ours)**: Macro-F1 60.7%, Rare-3 recall 78.1% (on val, n=1 seed).

---

## [W2-1] Implement + train Class-weighted CE
*Tuần 2 · Baseline · 17/11 · TV2 · 2026-11-25 06:38 · git `n/a`*

- Split lesion-level (seed split 42), metric trên **val** · ResNet-50 (timm, pretrained), AdamW lr 0.0001, wd 1e-2, cosine, bs 32, 15 epoch · runs 1/1

### Kết quả từng run (%, ECE×100)
|    | method   |   seed |   macro_f1 |   rare3 |   bal_acc |   ece |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|---:|:---------|-------:|-----------:|--------:|----------:|------:|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
|  0 | wce      |     42 |      68.23 |   82.33 |     73.92 |  4.04 |       81.63 |     70.15 |     51.66 |    70.37 |     66.01 |    82.64 |         95 |

### Recall từng lớp (%), trung bình theo seed; lớp hiếm: akiec, vasc, df
| method   |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|:---------|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
| wce      |        81.6 |      70.1 |      51.7 |     70.4 |        66 |     82.6 |         95 |

### Câu mô tả (EN, dán thẳng vào báo cáo)
- **Weighted CE**: Macro-F1 68.2%, Rare-3 recall 82.3% (on val, n=1 seed).

---

## [W2-2] Implement + train Focal Loss
*Tuần 2 · Baseline · 17/11 · TV2 · 2026-11-25 06:38 · git `n/a`*

- Split lesion-level (seed split 42), metric trên **val** · ResNet-50 (timm, pretrained), AdamW lr 0.0001, wd 1e-2, cosine, bs 32, 15 epoch · runs 1/1

### Kết quả từng run (%, ECE×100)
|    | method   |   seed |   macro_f1 |   rare3 |   bal_acc |   ece |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|---:|:---------|-------:|-----------:|--------:|----------:|------:|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
|  0 | focal    |     42 |      63.47 |   54.79 |     61.55 |  6.59 |       63.27 |     67.16 |     58.28 |    11.11 |     46.41 |    94.59 |         90 |

### Recall từng lớp (%), trung bình theo seed; lớp hiếm: akiec, vasc, df
| method   |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|:---------|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
| focal    |        63.3 |      67.2 |      58.3 |     11.1 |      46.4 |     94.6 |         90 |

### Câu mô tả (EN, dán thẳng vào báo cáo)
- **Focal (γ=2)**: Macro-F1 63.5%, Rare-3 recall 54.8% (on val, n=1 seed).

---

## [W2-3] Implement + train Logit Adjustment
*Tuần 2 · Baseline · 18/11 · TV2 · 2026-11-25 06:38 · git `n/a`*

- Split lesion-level (seed split 42), metric trên **val** · ResNet-50 (timm, pretrained), AdamW lr 0.0001, wd 1e-2, cosine, bs 32, 15 epoch · runs 1/1

### Kết quả từng run (%, ECE×100)
|    | method    |   seed |   macro_f1 |   rare3 |   bal_acc |   ece |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|---:|:----------|-------:|-----------:|--------:|----------:|------:|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
|  0 | logit_adj |     42 |      61.12 |   74.17 |     70.51 |  2.04 |       63.27 |     71.64 |     58.28 |    59.26 |     55.56 |    85.55 |        100 |

### Recall từng lớp (%), trung bình theo seed; lớp hiếm: akiec, vasc, df
| method    |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|:----------|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
| logit_adj |        63.3 |      71.6 |      58.3 |     59.3 |      55.6 |     85.6 |        100 |

### Câu mô tả (EN, dán thẳng vào báo cáo)
- **LA**: Macro-F1 61.1%, Rare-3 recall 74.2% (on val, n=1 seed).

---

## [W2-4] Implement + train LDAM-style DRW (linear head, s=1)
*Tuần 2 · Baseline · 19/11 · TV2 · 2026-11-25 06:38 · git `n/a`*

- Split lesion-level (seed split 42), metric trên **val** · ResNet-50 (timm, pretrained), AdamW lr 0.0001, wd 1e-2, cosine, bs 32, 15 epoch · runs 1/1

### Kết quả từng run (%, ECE×100)
|    | method   |   seed |   macro_f1 |   rare3 |   bal_acc |   ece |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|---:|:---------|-------:|-----------:|--------:|----------:|------:|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
|  0 | ldam_drw |     42 |      62.15 |   60.29 |     65.25 |  4.55 |       67.35 |     74.63 |     55.63 |    18.52 |     56.21 |     89.4 |         95 |

### Recall từng lớp (%), trung bình theo seed; lớp hiếm: akiec, vasc, df
| method   |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|:---------|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
| ldam_drw |        67.3 |      74.6 |      55.6 |     18.5 |      56.2 |     89.4 |         95 |

### Câu mô tả (EN, dán thẳng vào báo cáo)
- **LDAM-style DRW (linear)**: Macro-F1 62.1%, Rare-3 recall 60.3% (on val, n=1 seed).

---

## [W2-5] Tính Macro-F1 + Per-class Recall (df, vasc, akiec)
*Tuần 2 · Metric · 20/11 · TV2 · 2026-11-25 06:38 · git `n/a`*

- Split lesion-level (seed split 42), metric trên **val** · ResNet-50 (timm, pretrained), AdamW lr 0.0001, wd 1e-2, cosine, bs 32, 15 epoch · runs 5/5

### Kết quả từng run (%, ECE×100)
|    | method    |   seed |   macro_f1 |   rare3 |   bal_acc |   ece |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|---:|:----------|-------:|-----------:|--------:|----------:|------:|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
|  0 | ce        |     42 |      58.32 |   42.99 |     58.2  |  5.25 |       48.98 |     73.13 |     62.25 |     0    |     49.67 |    93.35 |         80 |
|  1 | wce       |     42 |      68.23 |   82.33 |     73.92 |  4.04 |       81.63 |     70.15 |     51.66 |    70.37 |     66.01 |    82.64 |         95 |
|  2 | focal     |     42 |      63.47 |   54.79 |     61.55 |  6.59 |       63.27 |     67.16 |     58.28 |    11.11 |     46.41 |    94.59 |         90 |
|  3 | logit_adj |     42 |      61.12 |   74.17 |     70.51 |  2.04 |       63.27 |     71.64 |     58.28 |    59.26 |     55.56 |    85.55 |        100 |
|  4 | ldam_drw  |     42 |      62.15 |   60.29 |     65.25 |  4.55 |       67.35 |     74.63 |     55.63 |    18.52 |     56.21 |    89.4  |         95 |

### Recall từng lớp (%), trung bình theo seed; lớp hiếm: akiec, vasc, df
| method    |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|:----------|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
| ce        |        49   |      73.1 |      62.3 |      0   |      49.7 |     93.3 |         80 |
| focal     |        63.3 |      67.2 |      58.3 |     11.1 |      46.4 |     94.6 |         90 |
| ldam_drw  |        67.3 |      74.6 |      55.6 |     18.5 |      56.2 |     89.4 |         95 |
| logit_adj |        63.3 |      71.6 |      58.3 |     59.3 |      55.6 |     85.6 |        100 |
| wce       |        81.6 |      70.1 |      51.7 |     70.4 |      66   |     82.6 |         95 |

### Câu mô tả (EN, dán thẳng vào báo cáo)
- **CE**: Macro-F1 58.3%, Rare-3 recall 43.0% (on val, n=1 seed).
- **Weighted CE**: Macro-F1 68.2%, Rare-3 recall 82.3% (on val, n=1 seed).
- **Focal (γ=2)**: Macro-F1 63.5%, Rare-3 recall 54.8% (on val, n=1 seed).
- **LA**: Macro-F1 61.1%, Rare-3 recall 74.2% (on val, n=1 seed).
- **LDAM-style DRW (linear)**: Macro-F1 62.1%, Rare-3 recall 60.3% (on val, n=1 seed).

---

## [W2-6] Bảng so sánh baseline dưới lesion split
*Tuần 2 · Deliverable · 21–22/11 · TV2 · 2026-11-25 06:38 · git `n/a`*

- Split lesion-level (seed split 42), metric trên **val** · ResNet-50 (timm, pretrained), AdamW lr 0.0001, wd 1e-2, cosine, bs 32, 15 epoch · runs 10/10

### Kết quả từng run (%, ECE×100)
|    | method    |   seed |   macro_f1 |   rare3 |   bal_acc |   ece |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|---:|:----------|-------:|-----------:|--------:|----------:|------:|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
|  0 | ce        |     42 |      58.32 |   42.99 |     58.2  |  5.25 |       48.98 |     73.13 |     62.25 |     0    |     49.67 |    93.35 |         80 |
|  1 | ce        |     43 |      59.95 |   46.7  |     58.09 |  5.4  |       55.1  |     71.64 |     52.98 |     0    |     46.41 |    95.53 |         85 |
|  2 | wce       |     42 |      68.23 |   82.33 |     73.92 |  4.04 |       81.63 |     70.15 |     51.66 |    70.37 |     66.01 |    82.64 |         95 |
|  3 | wce       |     43 |      67.13 |   78.5  |     73.64 |  2.58 |       77.55 |     77.61 |     58.94 |    62.96 |     63.4  |    80.04 |         95 |
|  4 | focal     |     42 |      63.47 |   54.79 |     61.55 |  6.59 |       63.27 |     67.16 |     58.28 |    11.11 |     46.41 |    94.59 |         90 |
|  5 | focal     |     43 |      64.42 |   58.37 |     62.42 |  6.01 |       65.31 |     76.12 |     54.3  |    14.81 |     36.6  |    94.8  |         95 |
|  6 | logit_adj |     42 |      61.12 |   74.17 |     70.51 |  2.04 |       63.27 |     71.64 |     58.28 |    59.26 |     55.56 |    85.55 |        100 |
|  7 | logit_adj |     43 |      64.03 |   72.08 |     71.82 |  2.48 |       69.39 |     85.07 |     56.95 |    51.85 |     58.17 |    86.28 |         95 |
|  8 | ldam_drw  |     42 |      62.15 |   60.29 |     65.25 |  4.55 |       67.35 |     74.63 |     55.63 |    18.52 |     56.21 |    89.4  |         95 |
|  9 | ldam_drw  |     43 |      63.21 |   60.16 |     65.43 |  4.1  |       63.27 |     71.64 |     59.6  |    22.22 |     56.86 |    89.4  |         95 |

### Mean ± std theo seed
|                         | macro_f1     | rare3        | bal_acc      | ece         |
|:------------------------|:-------------|:-------------|:-------------|:------------|
| CE                      | 59.13 ± 1.15 | 44.85 ± 2.62 | 58.15 ± 0.07 | 5.32 ± 0.11 |
| Weighted CE             | 67.68 ± 0.77 | 80.42 ± 2.71 | 73.78 ± 0.20 | 3.31 ± 1.03 |
| Focal (γ=2)             | 63.95 ± 0.67 | 56.58 ± 2.53 | 61.98 ± 0.62 | 6.30 ± 0.40 |
| LA                      | 62.58 ± 2.06 | 73.13 ± 1.48 | 71.16 ± 0.93 | 2.26 ± 0.31 |
| LDAM-style DRW (linear) | 62.68 ± 0.75 | 60.23 ± 0.09 | 65.34 ± 0.13 | 4.33 ± 0.32 |

### Recall từng lớp (%), trung bình theo seed; lớp hiếm: akiec, vasc, df
| method    |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|:----------|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
| ce        |        52   |      72.4 |      57.6 |      0   |      48   |     94.4 |       82.5 |
| focal     |        64.3 |      71.6 |      56.3 |     13   |      41.5 |     94.7 |       92.5 |
| ldam_drw  |        65.3 |      73.1 |      57.6 |     20.4 |      56.5 |     89.4 |       95   |
| logit_adj |        66.3 |      78.4 |      57.6 |     55.6 |      56.9 |     85.9 |       97.5 |
| wce       |        79.6 |      73.9 |      55.3 |     66.7 |      64.7 |     81.3 |       95   |

### Câu mô tả (EN, dán thẳng vào báo cáo)
- **CE**: Macro-F1 59.1%, Rare-3 recall 44.8% (on val, n=2 seeds).
- **Weighted CE**: Macro-F1 67.7%, Rare-3 recall 80.4% (on val, n=2 seeds).
- **Focal (γ=2)**: Macro-F1 63.9%, Rare-3 recall 56.6% (on val, n=2 seeds).
- **LA**: Macro-F1 62.6%, Rare-3 recall 73.1% (on val, n=2 seeds).
- **LDAM-style DRW (linear)**: Macro-F1 62.7%, Rare-3 recall 60.2% (on val, n=2 seeds).

---

## [W3-1] Implement DH-LA (Logit Adj + hardness weight động)
*Tuần 3 · Method · 24/11 · TV2 · 2026-11-25 06:48 · git `n/a`*

- Split lesion-level (seed split 42), metric trên **val** · ResNet-50 (timm, pretrained), AdamW lr 0.0001, wd 1e-2, cosine, bs 32, 15 epoch · runs 1/1

### Kết quả từng run (%, ECE×100)
|    | method        |   seed |   macro_f1 |   rare3 |   bal_acc |   ece |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|---:|:--------------|-------:|-----------:|--------:|----------:|------:|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
|  0 | dhla_conf_dyn |     42 |       60.7 |   78.13 |     71.98 |     4 |       71.43 |     71.64 |      59.6 |    62.96 |     55.56 |    82.64 |        100 |

### Recall từng lớp (%), trung bình theo seed; lớp hiếm: akiec, vasc, df
| method        |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|:--------------|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
| dhla_conf_dyn |        71.4 |      71.6 |      59.6 |       63 |      55.6 |     82.6 |        100 |

### Câu mô tả (EN, dán thẳng vào báo cáo)
- **DH-LA (ours)**: Macro-F1 60.7%, Rare-3 recall 78.1% (on val, n=1 seed).

---

## [W3-3] Ablation: static vs dynamic weight
*Tuần 3 · Ablation · 26/11 · TV2 · 2026-11-25 07:34 · git `n/a`*

- Split lesion-level (seed split 42), metric trên **val** · ResNet-50 (timm, pretrained), AdamW lr 0.0001, wd 1e-2, cosine, bs 32, 15 epoch · runs 1/1

### Kết quả từng run (%, ECE×100)
|    | method           |   seed |   macro_f1 |   rare3 |   bal_acc |   ece |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|---:|:-----------------|-------:|-----------:|--------:|----------:|------:|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
|  0 | dhla_conf_static |     42 |      61.91 |   79.92 |     73.15 |  1.99 |       69.39 |     73.13 |     60.26 |    70.37 |     56.86 |    82.02 |        100 |

### Recall từng lớp (%), trung bình theo seed; lớp hiếm: akiec, vasc, df
| method           |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|:-----------------|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
| dhla_conf_static |        69.4 |      73.1 |      60.3 |     70.4 |      56.9 |       82 |        100 |

### Câu mô tả (EN, dán thẳng vào báo cáo)
- **DH-LA static**: Macro-F1 61.9%, Rare-3 recall 79.9% (on val, n=1 seed).

---

## [W2-1] Implement + train Class-weighted CE
*Tuần 2 · Baseline · 17/11 · TV2 · 2026-11-25 15:21 · git `n/a`*

- Split lesion-level (seed split 42), metric trên **val** · ResNet-50 (timm, pretrained), AdamW lr 0.0001, wd 1e-2, cosine, bs 32, 15 epoch · runs 1/1

### Kết quả từng run (%, ECE×100)
|    | method   |   seed |   macro_f1 |   rare3 |   bal_acc |   ece |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|---:|:---------|-------:|-----------:|--------:|----------:|------:|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
|  0 | wce      |     42 |      68.23 |   82.33 |     73.92 |  4.04 |       81.63 |     70.15 |     51.66 |    70.37 |     66.01 |    82.64 |         95 |

### Recall từng lớp (%), trung bình theo seed; lớp hiếm: akiec, vasc, df
| method   |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|:---------|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
| wce      |        81.6 |      70.1 |      51.7 |     70.4 |        66 |     82.6 |         95 |

### Câu mô tả (EN, dán thẳng vào báo cáo)
- **Weighted CE**: Macro-F1 68.2%, Rare-3 recall 82.3% (on val, n=1 seed).

---

## [W2-2] Implement + train Focal Loss
*Tuần 2 · Baseline · 17/11 · TV2 · 2026-11-25 15:21 · git `n/a`*

- Split lesion-level (seed split 42), metric trên **val** · ResNet-50 (timm, pretrained), AdamW lr 0.0001, wd 1e-2, cosine, bs 32, 15 epoch · runs 1/1

### Kết quả từng run (%, ECE×100)
|    | method   |   seed |   macro_f1 |   rare3 |   bal_acc |   ece |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|---:|:---------|-------:|-----------:|--------:|----------:|------:|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
|  0 | focal    |     42 |      63.47 |   54.79 |     61.55 |  6.59 |       63.27 |     67.16 |     58.28 |    11.11 |     46.41 |    94.59 |         90 |

### Recall từng lớp (%), trung bình theo seed; lớp hiếm: akiec, vasc, df
| method   |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|:---------|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
| focal    |        63.3 |      67.2 |      58.3 |     11.1 |      46.4 |     94.6 |         90 |

### Câu mô tả (EN, dán thẳng vào báo cáo)
- **Focal (γ=2)**: Macro-F1 63.5%, Rare-3 recall 54.8% (on val, n=1 seed).

---

## [W2-3] Implement + train Logit Adjustment
*Tuần 2 · Baseline · 18/11 · TV2 · 2026-11-25 15:21 · git `n/a`*

- Split lesion-level (seed split 42), metric trên **val** · ResNet-50 (timm, pretrained), AdamW lr 0.0001, wd 1e-2, cosine, bs 32, 15 epoch · runs 1/1

### Kết quả từng run (%, ECE×100)
|    | method    |   seed |   macro_f1 |   rare3 |   bal_acc |   ece |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|---:|:----------|-------:|-----------:|--------:|----------:|------:|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
|  0 | logit_adj |     42 |      61.12 |   74.17 |     70.51 |  2.04 |       63.27 |     71.64 |     58.28 |    59.26 |     55.56 |    85.55 |        100 |

### Recall từng lớp (%), trung bình theo seed; lớp hiếm: akiec, vasc, df
| method    |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|:----------|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
| logit_adj |        63.3 |      71.6 |      58.3 |     59.3 |      55.6 |     85.6 |        100 |

### Câu mô tả (EN, dán thẳng vào báo cáo)
- **LA**: Macro-F1 61.1%, Rare-3 recall 74.2% (on val, n=1 seed).

---

## [W2-4] Implement + train LDAM-style DRW (linear head, s=1)
*Tuần 2 · Baseline · 19/11 · TV2 · 2026-11-25 15:21 · git `n/a`*

- Split lesion-level (seed split 42), metric trên **val** · ResNet-50 (timm, pretrained), AdamW lr 0.0001, wd 1e-2, cosine, bs 32, 15 epoch · runs 1/1

### Kết quả từng run (%, ECE×100)
|    | method   |   seed |   macro_f1 |   rare3 |   bal_acc |   ece |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|---:|:---------|-------:|-----------:|--------:|----------:|------:|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
|  0 | ldam_drw |     42 |      62.15 |   60.29 |     65.25 |  4.55 |       67.35 |     74.63 |     55.63 |    18.52 |     56.21 |     89.4 |         95 |

### Recall từng lớp (%), trung bình theo seed; lớp hiếm: akiec, vasc, df
| method   |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|:---------|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
| ldam_drw |        67.3 |      74.6 |      55.6 |     18.5 |      56.2 |     89.4 |         95 |

### Câu mô tả (EN, dán thẳng vào báo cáo)
- **LDAM-style DRW (linear)**: Macro-F1 62.1%, Rare-3 recall 60.3% (on val, n=1 seed).

---

## [W2-5] Tính Macro-F1 + Per-class Recall (df, vasc, akiec)
*Tuần 2 · Metric · 20/11 · TV2 · 2026-11-25 15:21 · git `n/a`*

- Split lesion-level (seed split 42), metric trên **val** · ResNet-50 (timm, pretrained), AdamW lr 0.0001, wd 1e-2, cosine, bs 32, 15 epoch · runs 5/5

### Kết quả từng run (%, ECE×100)
|    | method    |   seed |   macro_f1 |   rare3 |   bal_acc |   ece |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|---:|:----------|-------:|-----------:|--------:|----------:|------:|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
|  0 | ce        |     42 |      58.32 |   42.99 |     58.2  |  5.25 |       48.98 |     73.13 |     62.25 |     0    |     49.67 |    93.35 |         80 |
|  1 | wce       |     42 |      68.23 |   82.33 |     73.92 |  4.04 |       81.63 |     70.15 |     51.66 |    70.37 |     66.01 |    82.64 |         95 |
|  2 | focal     |     42 |      63.47 |   54.79 |     61.55 |  6.59 |       63.27 |     67.16 |     58.28 |    11.11 |     46.41 |    94.59 |         90 |
|  3 | logit_adj |     42 |      61.12 |   74.17 |     70.51 |  2.04 |       63.27 |     71.64 |     58.28 |    59.26 |     55.56 |    85.55 |        100 |
|  4 | ldam_drw  |     42 |      62.15 |   60.29 |     65.25 |  4.55 |       67.35 |     74.63 |     55.63 |    18.52 |     56.21 |    89.4  |         95 |

### Recall từng lớp (%), trung bình theo seed; lớp hiếm: akiec, vasc, df
| method    |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|:----------|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
| ce        |        49   |      73.1 |      62.3 |      0   |      49.7 |     93.3 |         80 |
| focal     |        63.3 |      67.2 |      58.3 |     11.1 |      46.4 |     94.6 |         90 |
| ldam_drw  |        67.3 |      74.6 |      55.6 |     18.5 |      56.2 |     89.4 |         95 |
| logit_adj |        63.3 |      71.6 |      58.3 |     59.3 |      55.6 |     85.6 |        100 |
| wce       |        81.6 |      70.1 |      51.7 |     70.4 |      66   |     82.6 |         95 |

### Câu mô tả (EN, dán thẳng vào báo cáo)
- **CE**: Macro-F1 58.3%, Rare-3 recall 43.0% (on val, n=1 seed).
- **Weighted CE**: Macro-F1 68.2%, Rare-3 recall 82.3% (on val, n=1 seed).
- **Focal (γ=2)**: Macro-F1 63.5%, Rare-3 recall 54.8% (on val, n=1 seed).
- **LA**: Macro-F1 61.1%, Rare-3 recall 74.2% (on val, n=1 seed).
- **LDAM-style DRW (linear)**: Macro-F1 62.1%, Rare-3 recall 60.3% (on val, n=1 seed).

---

## [W2-6] Bảng so sánh baseline dưới lesion split
*Tuần 2 · Deliverable · 21–22/11 · TV2 · 2026-11-25 15:21 · git `n/a`*

- Split lesion-level (seed split 42), metric trên **val** · ResNet-50 (timm, pretrained), AdamW lr 0.0001, wd 1e-2, cosine, bs 32, 15 epoch · runs 10/10

### Kết quả từng run (%, ECE×100)
|    | method    |   seed |   macro_f1 |   rare3 |   bal_acc |   ece |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|---:|:----------|-------:|-----------:|--------:|----------:|------:|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
|  0 | ce        |     42 |      58.32 |   42.99 |     58.2  |  5.25 |       48.98 |     73.13 |     62.25 |     0    |     49.67 |    93.35 |         80 |
|  1 | ce        |     43 |      59.95 |   46.7  |     58.09 |  5.4  |       55.1  |     71.64 |     52.98 |     0    |     46.41 |    95.53 |         85 |
|  2 | wce       |     42 |      68.23 |   82.33 |     73.92 |  4.04 |       81.63 |     70.15 |     51.66 |    70.37 |     66.01 |    82.64 |         95 |
|  3 | wce       |     43 |      67.13 |   78.5  |     73.64 |  2.58 |       77.55 |     77.61 |     58.94 |    62.96 |     63.4  |    80.04 |         95 |
|  4 | focal     |     42 |      63.47 |   54.79 |     61.55 |  6.59 |       63.27 |     67.16 |     58.28 |    11.11 |     46.41 |    94.59 |         90 |
|  5 | focal     |     43 |      64.42 |   58.37 |     62.42 |  6.01 |       65.31 |     76.12 |     54.3  |    14.81 |     36.6  |    94.8  |         95 |
|  6 | logit_adj |     42 |      61.12 |   74.17 |     70.51 |  2.04 |       63.27 |     71.64 |     58.28 |    59.26 |     55.56 |    85.55 |        100 |
|  7 | logit_adj |     43 |      64.03 |   72.08 |     71.82 |  2.48 |       69.39 |     85.07 |     56.95 |    51.85 |     58.17 |    86.28 |         95 |
|  8 | ldam_drw  |     42 |      62.15 |   60.29 |     65.25 |  4.55 |       67.35 |     74.63 |     55.63 |    18.52 |     56.21 |    89.4  |         95 |
|  9 | ldam_drw  |     43 |      63.21 |   60.16 |     65.43 |  4.1  |       63.27 |     71.64 |     59.6  |    22.22 |     56.86 |    89.4  |         95 |

### Mean ± std theo seed
|                         | macro_f1     | rare3        | bal_acc      | ece         |
|:------------------------|:-------------|:-------------|:-------------|:------------|
| CE                      | 59.13 ± 1.15 | 44.85 ± 2.62 | 58.15 ± 0.07 | 5.32 ± 0.11 |
| Weighted CE             | 67.68 ± 0.77 | 80.42 ± 2.71 | 73.78 ± 0.20 | 3.31 ± 1.03 |
| Focal (γ=2)             | 63.95 ± 0.67 | 56.58 ± 2.53 | 61.98 ± 0.62 | 6.30 ± 0.40 |
| LA                      | 62.58 ± 2.06 | 73.13 ± 1.48 | 71.16 ± 0.93 | 2.26 ± 0.31 |
| LDAM-style DRW (linear) | 62.68 ± 0.75 | 60.23 ± 0.09 | 65.34 ± 0.13 | 4.33 ± 0.32 |

### Recall từng lớp (%), trung bình theo seed; lớp hiếm: akiec, vasc, df
| method    |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|:----------|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
| ce        |        52   |      72.4 |      57.6 |      0   |      48   |     94.4 |       82.5 |
| focal     |        64.3 |      71.6 |      56.3 |     13   |      41.5 |     94.7 |       92.5 |
| ldam_drw  |        65.3 |      73.1 |      57.6 |     20.4 |      56.5 |     89.4 |       95   |
| logit_adj |        66.3 |      78.4 |      57.6 |     55.6 |      56.9 |     85.9 |       97.5 |
| wce       |        79.6 |      73.9 |      55.3 |     66.7 |      64.7 |     81.3 |       95   |

### Câu mô tả (EN, dán thẳng vào báo cáo)
- **CE**: Macro-F1 59.1%, Rare-3 recall 44.8% (on val, n=2 seeds).
- **Weighted CE**: Macro-F1 67.7%, Rare-3 recall 80.4% (on val, n=2 seeds).
- **Focal (γ=2)**: Macro-F1 63.9%, Rare-3 recall 56.6% (on val, n=2 seeds).
- **LA**: Macro-F1 62.6%, Rare-3 recall 73.1% (on val, n=2 seeds).
- **LDAM-style DRW (linear)**: Macro-F1 62.7%, Rare-3 recall 60.2% (on val, n=2 seeds).

---

## [W3-1] Implement DH-LA (Logit Adj + hardness weight động)
*Tuần 3 · Method · 24/11 · TV2 · 2026-11-25 15:21 · git `n/a`*

- Split lesion-level (seed split 42), metric trên **val** · ResNet-50 (timm, pretrained), AdamW lr 0.0001, wd 1e-2, cosine, bs 32, 15 epoch · runs 1/1

### Kết quả từng run (%, ECE×100)
|    | method        |   seed |   macro_f1 |   rare3 |   bal_acc |   ece |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|---:|:--------------|-------:|-----------:|--------:|----------:|------:|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
|  0 | dhla_conf_dyn |     42 |       60.7 |   78.13 |     71.98 |     4 |       71.43 |     71.64 |      59.6 |    62.96 |     55.56 |    82.64 |        100 |

### Recall từng lớp (%), trung bình theo seed; lớp hiếm: akiec, vasc, df
| method        |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|:--------------|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
| dhla_conf_dyn |        71.4 |      71.6 |      59.6 |       63 |      55.6 |     82.6 |        100 |

### Câu mô tả (EN, dán thẳng vào báo cáo)
- **DH-LA (ours)**: Macro-F1 60.7%, Rare-3 recall 78.1% (on val, n=1 seed).

---

## [W2-1] Implement + train Class-weighted CE
*Tuần 2 · Baseline · 17/11 · TV2 · 2026-11-26 04:27 · git `n/a`*

- Split lesion-level (seed split 42), metric trên **val** · ResNet-50 (timm, pretrained), AdamW lr 0.0001, wd 1e-2, cosine, bs 32, 15 epoch · runs 1/1

### Kết quả từng run (%, ECE×100)
|    | method   |   seed |   macro_f1 |   rare3 |   bal_acc |   ece |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|---:|:---------|-------:|-----------:|--------:|----------:|------:|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
|  0 | wce      |     42 |      68.23 |   82.33 |     73.92 |  4.04 |       81.63 |     70.15 |     51.66 |    70.37 |     66.01 |    82.64 |         95 |

### Recall từng lớp (%), trung bình theo seed; lớp hiếm: akiec, vasc, df
| method   |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|:---------|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
| wce      |        81.6 |      70.1 |      51.7 |     70.4 |        66 |     82.6 |         95 |

### Câu mô tả (EN, dán thẳng vào báo cáo)
- **Weighted CE**: Macro-F1 68.2%, Rare-3 recall 82.3% (on val, n=1 seed).

---

## [W2-2] Implement + train Focal Loss
*Tuần 2 · Baseline · 17/11 · TV2 · 2026-11-26 04:28 · git `n/a`*

- Split lesion-level (seed split 42), metric trên **val** · ResNet-50 (timm, pretrained), AdamW lr 0.0001, wd 1e-2, cosine, bs 32, 15 epoch · runs 1/1

### Kết quả từng run (%, ECE×100)
|    | method   |   seed |   macro_f1 |   rare3 |   bal_acc |   ece |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|---:|:---------|-------:|-----------:|--------:|----------:|------:|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
|  0 | focal    |     42 |      63.47 |   54.79 |     61.55 |  6.59 |       63.27 |     67.16 |     58.28 |    11.11 |     46.41 |    94.59 |         90 |

### Recall từng lớp (%), trung bình theo seed; lớp hiếm: akiec, vasc, df
| method   |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|:---------|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
| focal    |        63.3 |      67.2 |      58.3 |     11.1 |      46.4 |     94.6 |         90 |

### Câu mô tả (EN, dán thẳng vào báo cáo)
- **Focal (γ=2)**: Macro-F1 63.5%, Rare-3 recall 54.8% (on val, n=1 seed).

---

## [W2-3] Implement + train Logit Adjustment
*Tuần 2 · Baseline · 18/11 · TV2 · 2026-11-26 04:28 · git `n/a`*

- Split lesion-level (seed split 42), metric trên **val** · ResNet-50 (timm, pretrained), AdamW lr 0.0001, wd 1e-2, cosine, bs 32, 15 epoch · runs 1/1

### Kết quả từng run (%, ECE×100)
|    | method    |   seed |   macro_f1 |   rare3 |   bal_acc |   ece |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|---:|:----------|-------:|-----------:|--------:|----------:|------:|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
|  0 | logit_adj |     42 |      61.12 |   74.17 |     70.51 |  2.04 |       63.27 |     71.64 |     58.28 |    59.26 |     55.56 |    85.55 |        100 |

### Recall từng lớp (%), trung bình theo seed; lớp hiếm: akiec, vasc, df
| method    |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|:----------|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
| logit_adj |        63.3 |      71.6 |      58.3 |     59.3 |      55.6 |     85.6 |        100 |

### Câu mô tả (EN, dán thẳng vào báo cáo)
- **LA**: Macro-F1 61.1%, Rare-3 recall 74.2% (on val, n=1 seed).

---

## [W2-4] Implement + train LDAM-style DRW (linear head, s=1)
*Tuần 2 · Baseline · 19/11 · TV2 · 2026-11-26 04:28 · git `n/a`*

- Split lesion-level (seed split 42), metric trên **val** · ResNet-50 (timm, pretrained), AdamW lr 0.0001, wd 1e-2, cosine, bs 32, 15 epoch · runs 1/1

### Kết quả từng run (%, ECE×100)
|    | method   |   seed |   macro_f1 |   rare3 |   bal_acc |   ece |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|---:|:---------|-------:|-----------:|--------:|----------:|------:|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
|  0 | ldam_drw |     42 |      62.15 |   60.29 |     65.25 |  4.55 |       67.35 |     74.63 |     55.63 |    18.52 |     56.21 |     89.4 |         95 |

### Recall từng lớp (%), trung bình theo seed; lớp hiếm: akiec, vasc, df
| method   |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|:---------|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
| ldam_drw |        67.3 |      74.6 |      55.6 |     18.5 |      56.2 |     89.4 |         95 |

### Câu mô tả (EN, dán thẳng vào báo cáo)
- **LDAM-style DRW (linear)**: Macro-F1 62.1%, Rare-3 recall 60.3% (on val, n=1 seed).

---

## [W2-5] Tính Macro-F1 + Per-class Recall (df, vasc, akiec)
*Tuần 2 · Metric · 20/11 · TV2 · 2026-11-26 04:28 · git `n/a`*

- Split lesion-level (seed split 42), metric trên **val** · ResNet-50 (timm, pretrained), AdamW lr 0.0001, wd 1e-2, cosine, bs 32, 15 epoch · runs 5/5

### Kết quả từng run (%, ECE×100)
|    | method    |   seed |   macro_f1 |   rare3 |   bal_acc |   ece |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|---:|:----------|-------:|-----------:|--------:|----------:|------:|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
|  0 | ce        |     42 |      58.32 |   42.99 |     58.2  |  5.25 |       48.98 |     73.13 |     62.25 |     0    |     49.67 |    93.35 |         80 |
|  1 | wce       |     42 |      68.23 |   82.33 |     73.92 |  4.04 |       81.63 |     70.15 |     51.66 |    70.37 |     66.01 |    82.64 |         95 |
|  2 | focal     |     42 |      63.47 |   54.79 |     61.55 |  6.59 |       63.27 |     67.16 |     58.28 |    11.11 |     46.41 |    94.59 |         90 |
|  3 | logit_adj |     42 |      61.12 |   74.17 |     70.51 |  2.04 |       63.27 |     71.64 |     58.28 |    59.26 |     55.56 |    85.55 |        100 |
|  4 | ldam_drw  |     42 |      62.15 |   60.29 |     65.25 |  4.55 |       67.35 |     74.63 |     55.63 |    18.52 |     56.21 |    89.4  |         95 |

### Recall từng lớp (%), trung bình theo seed; lớp hiếm: akiec, vasc, df
| method    |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|:----------|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
| ce        |        49   |      73.1 |      62.3 |      0   |      49.7 |     93.3 |         80 |
| focal     |        63.3 |      67.2 |      58.3 |     11.1 |      46.4 |     94.6 |         90 |
| ldam_drw  |        67.3 |      74.6 |      55.6 |     18.5 |      56.2 |     89.4 |         95 |
| logit_adj |        63.3 |      71.6 |      58.3 |     59.3 |      55.6 |     85.6 |        100 |
| wce       |        81.6 |      70.1 |      51.7 |     70.4 |      66   |     82.6 |         95 |

### Câu mô tả (EN, dán thẳng vào báo cáo)
- **CE**: Macro-F1 58.3%, Rare-3 recall 43.0% (on val, n=1 seed).
- **Weighted CE**: Macro-F1 68.2%, Rare-3 recall 82.3% (on val, n=1 seed).
- **Focal (γ=2)**: Macro-F1 63.5%, Rare-3 recall 54.8% (on val, n=1 seed).
- **LA**: Macro-F1 61.1%, Rare-3 recall 74.2% (on val, n=1 seed).
- **LDAM-style DRW (linear)**: Macro-F1 62.1%, Rare-3 recall 60.3% (on val, n=1 seed).

---

## [W2-6] Bảng so sánh baseline dưới lesion split
*Tuần 2 · Deliverable · 21–22/11 · TV2 · 2026-11-26 04:28 · git `n/a`*

- Split lesion-level (seed split 42), metric trên **val** · ResNet-50 (timm, pretrained), AdamW lr 0.0001, wd 1e-2, cosine, bs 32, 15 epoch · runs 10/10

### Kết quả từng run (%, ECE×100)
|    | method    |   seed |   macro_f1 |   rare3 |   bal_acc |   ece |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|---:|:----------|-------:|-----------:|--------:|----------:|------:|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
|  0 | ce        |     42 |      58.32 |   42.99 |     58.2  |  5.25 |       48.98 |     73.13 |     62.25 |     0    |     49.67 |    93.35 |         80 |
|  1 | ce        |     43 |      59.95 |   46.7  |     58.09 |  5.4  |       55.1  |     71.64 |     52.98 |     0    |     46.41 |    95.53 |         85 |
|  2 | wce       |     42 |      68.23 |   82.33 |     73.92 |  4.04 |       81.63 |     70.15 |     51.66 |    70.37 |     66.01 |    82.64 |         95 |
|  3 | wce       |     43 |      67.13 |   78.5  |     73.64 |  2.58 |       77.55 |     77.61 |     58.94 |    62.96 |     63.4  |    80.04 |         95 |
|  4 | focal     |     42 |      63.47 |   54.79 |     61.55 |  6.59 |       63.27 |     67.16 |     58.28 |    11.11 |     46.41 |    94.59 |         90 |
|  5 | focal     |     43 |      64.42 |   58.37 |     62.42 |  6.01 |       65.31 |     76.12 |     54.3  |    14.81 |     36.6  |    94.8  |         95 |
|  6 | logit_adj |     42 |      61.12 |   74.17 |     70.51 |  2.04 |       63.27 |     71.64 |     58.28 |    59.26 |     55.56 |    85.55 |        100 |
|  7 | logit_adj |     43 |      64.03 |   72.08 |     71.82 |  2.48 |       69.39 |     85.07 |     56.95 |    51.85 |     58.17 |    86.28 |         95 |
|  8 | ldam_drw  |     42 |      62.15 |   60.29 |     65.25 |  4.55 |       67.35 |     74.63 |     55.63 |    18.52 |     56.21 |    89.4  |         95 |
|  9 | ldam_drw  |     43 |      63.21 |   60.16 |     65.43 |  4.1  |       63.27 |     71.64 |     59.6  |    22.22 |     56.86 |    89.4  |         95 |

### Mean ± std theo seed
|                         | macro_f1     | rare3        | bal_acc      | ece         |
|:------------------------|:-------------|:-------------|:-------------|:------------|
| CE                      | 59.13 ± 1.15 | 44.85 ± 2.62 | 58.15 ± 0.07 | 5.32 ± 0.11 |
| Weighted CE             | 67.68 ± 0.77 | 80.42 ± 2.71 | 73.78 ± 0.20 | 3.31 ± 1.03 |
| Focal (γ=2)             | 63.95 ± 0.67 | 56.58 ± 2.53 | 61.98 ± 0.62 | 6.30 ± 0.40 |
| LA                      | 62.58 ± 2.06 | 73.13 ± 1.48 | 71.16 ± 0.93 | 2.26 ± 0.31 |
| LDAM-style DRW (linear) | 62.68 ± 0.75 | 60.23 ± 0.09 | 65.34 ± 0.13 | 4.33 ± 0.32 |

### Recall từng lớp (%), trung bình theo seed; lớp hiếm: akiec, vasc, df
| method    |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|:----------|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
| ce        |        52   |      72.4 |      57.6 |      0   |      48   |     94.4 |       82.5 |
| focal     |        64.3 |      71.6 |      56.3 |     13   |      41.5 |     94.7 |       92.5 |
| ldam_drw  |        65.3 |      73.1 |      57.6 |     20.4 |      56.5 |     89.4 |       95   |
| logit_adj |        66.3 |      78.4 |      57.6 |     55.6 |      56.9 |     85.9 |       97.5 |
| wce       |        79.6 |      73.9 |      55.3 |     66.7 |      64.7 |     81.3 |       95   |

### Câu mô tả (EN, dán thẳng vào báo cáo)
- **CE**: Macro-F1 59.1%, Rare-3 recall 44.8% (on val, n=2 seeds).
- **Weighted CE**: Macro-F1 67.7%, Rare-3 recall 80.4% (on val, n=2 seeds).
- **Focal (γ=2)**: Macro-F1 63.9%, Rare-3 recall 56.6% (on val, n=2 seeds).
- **LA**: Macro-F1 62.6%, Rare-3 recall 73.1% (on val, n=2 seeds).
- **LDAM-style DRW (linear)**: Macro-F1 62.7%, Rare-3 recall 60.2% (on val, n=2 seeds).

---

## [W3-1] Implement DH-LA (Logit Adj + hardness weight động)
*Tuần 3 · Method · 24/11 · TV2 · 2026-11-26 04:28 · git `n/a`*

- Split lesion-level (seed split 42), metric trên **val** · ResNet-50 (timm, pretrained), AdamW lr 0.0001, wd 1e-2, cosine, bs 32, 15 epoch · runs 1/1

### Kết quả từng run (%, ECE×100)
|    | method        |   seed |   macro_f1 |   rare3 |   bal_acc |   ece |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|---:|:--------------|-------:|-----------:|--------:|----------:|------:|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
|  0 | dhla_conf_dyn |     42 |       60.7 |   78.13 |     71.98 |     4 |       71.43 |     71.64 |      59.6 |    62.96 |     55.56 |    82.64 |        100 |

### Recall từng lớp (%), trung bình theo seed; lớp hiếm: akiec, vasc, df
| method        |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|:--------------|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
| dhla_conf_dyn |        71.4 |      71.6 |      59.6 |       63 |      55.6 |     82.6 |        100 |

### Câu mô tả (EN, dán thẳng vào báo cáo)
- **DH-LA (ours)**: Macro-F1 60.7%, Rare-3 recall 78.1% (on val, n=1 seed).

---

## [W2-1] Implement + train Class-weighted CE
*Tuần 2 · Baseline · 17/11 · TV2 · 2026-11-26 04:28 · git `n/a`*

- Split lesion-level (seed split 42), metric trên **val** · ResNet-50 (timm, pretrained), AdamW lr 0.0001, wd 1e-2, cosine, bs 32, 15 epoch · runs 1/1

### Kết quả từng run (%, ECE×100)
|    | method   |   seed |   macro_f1 |   rare3 |   bal_acc |   ece |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|---:|:---------|-------:|-----------:|--------:|----------:|------:|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
|  0 | wce      |     42 |      68.23 |   82.33 |     73.92 |  4.04 |       81.63 |     70.15 |     51.66 |    70.37 |     66.01 |    82.64 |         95 |

### Recall từng lớp (%), trung bình theo seed; lớp hiếm: akiec, vasc, df
| method   |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|:---------|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
| wce      |        81.6 |      70.1 |      51.7 |     70.4 |        66 |     82.6 |         95 |

### Câu mô tả (EN, dán thẳng vào báo cáo)
- **Weighted CE**: Macro-F1 68.2%, Rare-3 recall 82.3% (on val, n=1 seed).

---

## [W2-2] Implement + train Focal Loss
*Tuần 2 · Baseline · 17/11 · TV2 · 2026-11-26 04:28 · git `n/a`*

- Split lesion-level (seed split 42), metric trên **val** · ResNet-50 (timm, pretrained), AdamW lr 0.0001, wd 1e-2, cosine, bs 32, 15 epoch · runs 1/1

### Kết quả từng run (%, ECE×100)
|    | method   |   seed |   macro_f1 |   rare3 |   bal_acc |   ece |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|---:|:---------|-------:|-----------:|--------:|----------:|------:|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
|  0 | focal    |     42 |      63.47 |   54.79 |     61.55 |  6.59 |       63.27 |     67.16 |     58.28 |    11.11 |     46.41 |    94.59 |         90 |

### Recall từng lớp (%), trung bình theo seed; lớp hiếm: akiec, vasc, df
| method   |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|:---------|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
| focal    |        63.3 |      67.2 |      58.3 |     11.1 |      46.4 |     94.6 |         90 |

### Câu mô tả (EN, dán thẳng vào báo cáo)
- **Focal (γ=2)**: Macro-F1 63.5%, Rare-3 recall 54.8% (on val, n=1 seed).

---

## [W2-3] Implement + train Logit Adjustment
*Tuần 2 · Baseline · 18/11 · TV2 · 2026-11-26 04:28 · git `n/a`*

- Split lesion-level (seed split 42), metric trên **val** · ResNet-50 (timm, pretrained), AdamW lr 0.0001, wd 1e-2, cosine, bs 32, 15 epoch · runs 1/1

### Kết quả từng run (%, ECE×100)
|    | method    |   seed |   macro_f1 |   rare3 |   bal_acc |   ece |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|---:|:----------|-------:|-----------:|--------:|----------:|------:|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
|  0 | logit_adj |     42 |      61.12 |   74.17 |     70.51 |  2.04 |       63.27 |     71.64 |     58.28 |    59.26 |     55.56 |    85.55 |        100 |

### Recall từng lớp (%), trung bình theo seed; lớp hiếm: akiec, vasc, df
| method    |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|:----------|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
| logit_adj |        63.3 |      71.6 |      58.3 |     59.3 |      55.6 |     85.6 |        100 |

### Câu mô tả (EN, dán thẳng vào báo cáo)
- **LA**: Macro-F1 61.1%, Rare-3 recall 74.2% (on val, n=1 seed).

---

## [W2-4] Implement + train LDAM-style DRW (linear head, s=1)
*Tuần 2 · Baseline · 19/11 · TV2 · 2026-11-26 04:28 · git `n/a`*

- Split lesion-level (seed split 42), metric trên **val** · ResNet-50 (timm, pretrained), AdamW lr 0.0001, wd 1e-2, cosine, bs 32, 15 epoch · runs 1/1

### Kết quả từng run (%, ECE×100)
|    | method   |   seed |   macro_f1 |   rare3 |   bal_acc |   ece |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|---:|:---------|-------:|-----------:|--------:|----------:|------:|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
|  0 | ldam_drw |     42 |      62.15 |   60.29 |     65.25 |  4.55 |       67.35 |     74.63 |     55.63 |    18.52 |     56.21 |     89.4 |         95 |

### Recall từng lớp (%), trung bình theo seed; lớp hiếm: akiec, vasc, df
| method   |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|:---------|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
| ldam_drw |        67.3 |      74.6 |      55.6 |     18.5 |      56.2 |     89.4 |         95 |

### Câu mô tả (EN, dán thẳng vào báo cáo)
- **LDAM-style DRW (linear)**: Macro-F1 62.1%, Rare-3 recall 60.3% (on val, n=1 seed).

---

## [W2-5] Tính Macro-F1 + Per-class Recall (df, vasc, akiec)
*Tuần 2 · Metric · 20/11 · TV2 · 2026-11-26 04:28 · git `n/a`*

- Split lesion-level (seed split 42), metric trên **val** · ResNet-50 (timm, pretrained), AdamW lr 0.0001, wd 1e-2, cosine, bs 32, 15 epoch · runs 5/5

### Kết quả từng run (%, ECE×100)
|    | method    |   seed |   macro_f1 |   rare3 |   bal_acc |   ece |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|---:|:----------|-------:|-----------:|--------:|----------:|------:|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
|  0 | ce        |     42 |      58.32 |   42.99 |     58.2  |  5.25 |       48.98 |     73.13 |     62.25 |     0    |     49.67 |    93.35 |         80 |
|  1 | wce       |     42 |      68.23 |   82.33 |     73.92 |  4.04 |       81.63 |     70.15 |     51.66 |    70.37 |     66.01 |    82.64 |         95 |
|  2 | focal     |     42 |      63.47 |   54.79 |     61.55 |  6.59 |       63.27 |     67.16 |     58.28 |    11.11 |     46.41 |    94.59 |         90 |
|  3 | logit_adj |     42 |      61.12 |   74.17 |     70.51 |  2.04 |       63.27 |     71.64 |     58.28 |    59.26 |     55.56 |    85.55 |        100 |
|  4 | ldam_drw  |     42 |      62.15 |   60.29 |     65.25 |  4.55 |       67.35 |     74.63 |     55.63 |    18.52 |     56.21 |    89.4  |         95 |

### Recall từng lớp (%), trung bình theo seed; lớp hiếm: akiec, vasc, df
| method    |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|:----------|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
| ce        |        49   |      73.1 |      62.3 |      0   |      49.7 |     93.3 |         80 |
| focal     |        63.3 |      67.2 |      58.3 |     11.1 |      46.4 |     94.6 |         90 |
| ldam_drw  |        67.3 |      74.6 |      55.6 |     18.5 |      56.2 |     89.4 |         95 |
| logit_adj |        63.3 |      71.6 |      58.3 |     59.3 |      55.6 |     85.6 |        100 |
| wce       |        81.6 |      70.1 |      51.7 |     70.4 |      66   |     82.6 |         95 |

### Câu mô tả (EN, dán thẳng vào báo cáo)
- **CE**: Macro-F1 58.3%, Rare-3 recall 43.0% (on val, n=1 seed).
- **Weighted CE**: Macro-F1 68.2%, Rare-3 recall 82.3% (on val, n=1 seed).
- **Focal (γ=2)**: Macro-F1 63.5%, Rare-3 recall 54.8% (on val, n=1 seed).
- **LA**: Macro-F1 61.1%, Rare-3 recall 74.2% (on val, n=1 seed).
- **LDAM-style DRW (linear)**: Macro-F1 62.1%, Rare-3 recall 60.3% (on val, n=1 seed).

---

## [W2-6] Bảng so sánh baseline dưới lesion split
*Tuần 2 · Deliverable · 21–22/11 · TV2 · 2026-11-26 04:28 · git `n/a`*

- Split lesion-level (seed split 42), metric trên **val** · ResNet-50 (timm, pretrained), AdamW lr 0.0001, wd 1e-2, cosine, bs 32, 15 epoch · runs 10/10

### Kết quả từng run (%, ECE×100)
|    | method    |   seed |   macro_f1 |   rare3 |   bal_acc |   ece |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|---:|:----------|-------:|-----------:|--------:|----------:|------:|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
|  0 | ce        |     42 |      58.32 |   42.99 |     58.2  |  5.25 |       48.98 |     73.13 |     62.25 |     0    |     49.67 |    93.35 |         80 |
|  1 | ce        |     43 |      59.95 |   46.7  |     58.09 |  5.4  |       55.1  |     71.64 |     52.98 |     0    |     46.41 |    95.53 |         85 |
|  2 | wce       |     42 |      68.23 |   82.33 |     73.92 |  4.04 |       81.63 |     70.15 |     51.66 |    70.37 |     66.01 |    82.64 |         95 |
|  3 | wce       |     43 |      67.13 |   78.5  |     73.64 |  2.58 |       77.55 |     77.61 |     58.94 |    62.96 |     63.4  |    80.04 |         95 |
|  4 | focal     |     42 |      63.47 |   54.79 |     61.55 |  6.59 |       63.27 |     67.16 |     58.28 |    11.11 |     46.41 |    94.59 |         90 |
|  5 | focal     |     43 |      64.42 |   58.37 |     62.42 |  6.01 |       65.31 |     76.12 |     54.3  |    14.81 |     36.6  |    94.8  |         95 |
|  6 | logit_adj |     42 |      61.12 |   74.17 |     70.51 |  2.04 |       63.27 |     71.64 |     58.28 |    59.26 |     55.56 |    85.55 |        100 |
|  7 | logit_adj |     43 |      64.03 |   72.08 |     71.82 |  2.48 |       69.39 |     85.07 |     56.95 |    51.85 |     58.17 |    86.28 |         95 |
|  8 | ldam_drw  |     42 |      62.15 |   60.29 |     65.25 |  4.55 |       67.35 |     74.63 |     55.63 |    18.52 |     56.21 |    89.4  |         95 |
|  9 | ldam_drw  |     43 |      63.21 |   60.16 |     65.43 |  4.1  |       63.27 |     71.64 |     59.6  |    22.22 |     56.86 |    89.4  |         95 |

### Mean ± std theo seed
|                         | macro_f1     | rare3        | bal_acc      | ece         |
|:------------------------|:-------------|:-------------|:-------------|:------------|
| CE                      | 59.13 ± 1.15 | 44.85 ± 2.62 | 58.15 ± 0.07 | 5.32 ± 0.11 |
| Weighted CE             | 67.68 ± 0.77 | 80.42 ± 2.71 | 73.78 ± 0.20 | 3.31 ± 1.03 |
| Focal (γ=2)             | 63.95 ± 0.67 | 56.58 ± 2.53 | 61.98 ± 0.62 | 6.30 ± 0.40 |
| LA                      | 62.58 ± 2.06 | 73.13 ± 1.48 | 71.16 ± 0.93 | 2.26 ± 0.31 |
| LDAM-style DRW (linear) | 62.68 ± 0.75 | 60.23 ± 0.09 | 65.34 ± 0.13 | 4.33 ± 0.32 |

### Recall từng lớp (%), trung bình theo seed; lớp hiếm: akiec, vasc, df
| method    |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|:----------|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
| ce        |        52   |      72.4 |      57.6 |      0   |      48   |     94.4 |       82.5 |
| focal     |        64.3 |      71.6 |      56.3 |     13   |      41.5 |     94.7 |       92.5 |
| ldam_drw  |        65.3 |      73.1 |      57.6 |     20.4 |      56.5 |     89.4 |       95   |
| logit_adj |        66.3 |      78.4 |      57.6 |     55.6 |      56.9 |     85.9 |       97.5 |
| wce       |        79.6 |      73.9 |      55.3 |     66.7 |      64.7 |     81.3 |       95   |

### Câu mô tả (EN, dán thẳng vào báo cáo)
- **CE**: Macro-F1 59.1%, Rare-3 recall 44.8% (on val, n=2 seeds).
- **Weighted CE**: Macro-F1 67.7%, Rare-3 recall 80.4% (on val, n=2 seeds).
- **Focal (γ=2)**: Macro-F1 63.9%, Rare-3 recall 56.6% (on val, n=2 seeds).
- **LA**: Macro-F1 62.6%, Rare-3 recall 73.1% (on val, n=2 seeds).
- **LDAM-style DRW (linear)**: Macro-F1 62.7%, Rare-3 recall 60.2% (on val, n=2 seeds).

---

## [W3-1] Implement DH-LA (Logit Adj + hardness weight động)
*Tuần 3 · Method · 24/11 · TV2 · 2026-11-26 04:28 · git `n/a`*

- Split lesion-level (seed split 42), metric trên **val** · ResNet-50 (timm, pretrained), AdamW lr 0.0001, wd 1e-2, cosine, bs 32, 15 epoch · runs 1/1

### Kết quả từng run (%, ECE×100)
|    | method        |   seed |   macro_f1 |   rare3 |   bal_acc |   ece |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|---:|:--------------|-------:|-----------:|--------:|----------:|------:|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
|  0 | dhla_conf_dyn |     42 |       60.7 |   78.13 |     71.98 |     4 |       71.43 |     71.64 |      59.6 |    62.96 |     55.56 |    82.64 |        100 |

### Recall từng lớp (%), trung bình theo seed; lớp hiếm: akiec, vasc, df
| method        |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|:--------------|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
| dhla_conf_dyn |        71.4 |      71.6 |      59.6 |       63 |      55.6 |     82.6 |        100 |

### Câu mô tả (EN, dán thẳng vào báo cáo)
- **DH-LA (ours)**: Macro-F1 60.7%, Rare-3 recall 78.1% (on val, n=1 seed).

---

## [W3-3] Ablation: static vs dynamic weight
*Tuần 3 · Ablation · 26/11 · TV2 · 2026-11-26 04:28 · git `n/a`*

- Split lesion-level (seed split 42), metric trên **val** · ResNet-50 (timm, pretrained), AdamW lr 0.0001, wd 1e-2, cosine, bs 32, 15 epoch · runs 1/1

### Kết quả từng run (%, ECE×100)
|    | method           |   seed |   macro_f1 |   rare3 |   bal_acc |   ece |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|---:|:-----------------|-------:|-----------:|--------:|----------:|------:|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
|  0 | dhla_conf_static |     42 |      61.91 |   79.92 |     73.15 |  1.99 |       69.39 |     73.13 |     60.26 |    70.37 |     56.86 |    82.02 |        100 |

### Recall từng lớp (%), trung bình theo seed; lớp hiếm: akiec, vasc, df
| method           |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|:-----------------|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
| dhla_conf_static |        69.4 |      73.1 |      60.3 |     70.4 |      56.9 |       82 |        100 |

### Câu mô tả (EN, dán thẳng vào báo cáo)
- **DH-LA static**: Macro-F1 61.9%, Rare-3 recall 79.9% (on val, n=1 seed).

---

## [W3-4] Ablation: confidence vs loss-based hardness
*Tuần 3 · Ablation · 26/11 · TV2 · 2026-11-26 05:02 · git `n/a`*

- Split lesion-level (seed split 42), metric trên **val** · ResNet-50 (timm, pretrained), AdamW lr 0.0001, wd 1e-2, cosine, bs 32, 15 epoch · runs 1/1

### Kết quả từng run (%, ECE×100)
|    | method        |   seed |   macro_f1 |   rare3 |   bal_acc |   ece |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|---:|:--------------|-------:|-----------:|--------:|----------:|------:|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
|  0 | dhla_loss_dyn |     42 |      57.72 |   83.75 |     74.61 |  5.31 |       73.47 |     82.09 |     57.62 |    77.78 |     57.52 |     73.8 |        100 |

### Recall từng lớp (%), trung bình theo seed; lớp hiếm: akiec, vasc, df
| method        |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|:--------------|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
| dhla_loss_dyn |        73.5 |      82.1 |      57.6 |     77.8 |      57.5 |     73.8 |        100 |

### Câu mô tả (EN, dán thẳng vào báo cáo)
- **DH-LA loss-hard**: Macro-F1 57.7%, Rare-3 recall 83.7% (on val, n=1 seed).

---

## [W2-1] Implement + train Class-weighted CE
*Tuần 2 · Baseline · 17/11 · TV2 · 2026-11-26 05:06 · git `n/a`*

- Split lesion-level (seed split 42), metric trên **val** · ResNet-50 (timm, pretrained), AdamW lr 0.0001, wd 1e-2, cosine, bs 32, 15 epoch · runs 1/1

### Kết quả từng run (%, ECE×100)
|    | method   |   seed |   macro_f1 |   rare3 |   bal_acc |   ece |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|---:|:---------|-------:|-----------:|--------:|----------:|------:|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
|  0 | wce      |     42 |      68.23 |   82.33 |     73.92 |  4.04 |       81.63 |     70.15 |     51.66 |    70.37 |     66.01 |    82.64 |         95 |

### Recall từng lớp (%), trung bình theo seed; lớp hiếm: akiec, vasc, df
| method   |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|:---------|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
| wce      |        81.6 |      70.1 |      51.7 |     70.4 |        66 |     82.6 |         95 |

### Câu mô tả (EN, dán thẳng vào báo cáo)
- **Weighted CE**: Macro-F1 68.2%, Rare-3 recall 82.3% (on val, n=1 seed).

---

## [W2-2] Implement + train Focal Loss
*Tuần 2 · Baseline · 17/11 · TV2 · 2026-11-26 05:06 · git `n/a`*

- Split lesion-level (seed split 42), metric trên **val** · ResNet-50 (timm, pretrained), AdamW lr 0.0001, wd 1e-2, cosine, bs 32, 15 epoch · runs 1/1

### Kết quả từng run (%, ECE×100)
|    | method   |   seed |   macro_f1 |   rare3 |   bal_acc |   ece |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|---:|:---------|-------:|-----------:|--------:|----------:|------:|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
|  0 | focal    |     42 |      63.47 |   54.79 |     61.55 |  6.59 |       63.27 |     67.16 |     58.28 |    11.11 |     46.41 |    94.59 |         90 |

### Recall từng lớp (%), trung bình theo seed; lớp hiếm: akiec, vasc, df
| method   |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|:---------|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
| focal    |        63.3 |      67.2 |      58.3 |     11.1 |      46.4 |     94.6 |         90 |

### Câu mô tả (EN, dán thẳng vào báo cáo)
- **Focal (γ=2)**: Macro-F1 63.5%, Rare-3 recall 54.8% (on val, n=1 seed).

---

## [W2-3] Implement + train Logit Adjustment
*Tuần 2 · Baseline · 18/11 · TV2 · 2026-11-26 05:06 · git `n/a`*

- Split lesion-level (seed split 42), metric trên **val** · ResNet-50 (timm, pretrained), AdamW lr 0.0001, wd 1e-2, cosine, bs 32, 15 epoch · runs 1/1

### Kết quả từng run (%, ECE×100)
|    | method    |   seed |   macro_f1 |   rare3 |   bal_acc |   ece |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|---:|:----------|-------:|-----------:|--------:|----------:|------:|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
|  0 | logit_adj |     42 |      61.12 |   74.17 |     70.51 |  2.04 |       63.27 |     71.64 |     58.28 |    59.26 |     55.56 |    85.55 |        100 |

### Recall từng lớp (%), trung bình theo seed; lớp hiếm: akiec, vasc, df
| method    |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|:----------|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
| logit_adj |        63.3 |      71.6 |      58.3 |     59.3 |      55.6 |     85.6 |        100 |

### Câu mô tả (EN, dán thẳng vào báo cáo)
- **LA**: Macro-F1 61.1%, Rare-3 recall 74.2% (on val, n=1 seed).

---

## [W2-4] Implement + train LDAM-style DRW (linear head, s=1)
*Tuần 2 · Baseline · 19/11 · TV2 · 2026-11-26 05:06 · git `n/a`*

- Split lesion-level (seed split 42), metric trên **val** · ResNet-50 (timm, pretrained), AdamW lr 0.0001, wd 1e-2, cosine, bs 32, 15 epoch · runs 1/1

### Kết quả từng run (%, ECE×100)
|    | method   |   seed |   macro_f1 |   rare3 |   bal_acc |   ece |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|---:|:---------|-------:|-----------:|--------:|----------:|------:|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
|  0 | ldam_drw |     42 |      62.15 |   60.29 |     65.25 |  4.55 |       67.35 |     74.63 |     55.63 |    18.52 |     56.21 |     89.4 |         95 |

### Recall từng lớp (%), trung bình theo seed; lớp hiếm: akiec, vasc, df
| method   |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|:---------|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
| ldam_drw |        67.3 |      74.6 |      55.6 |     18.5 |      56.2 |     89.4 |         95 |

### Câu mô tả (EN, dán thẳng vào báo cáo)
- **LDAM-style DRW (linear)**: Macro-F1 62.1%, Rare-3 recall 60.3% (on val, n=1 seed).

---

## [W2-5] Tính Macro-F1 + Per-class Recall (df, vasc, akiec)
*Tuần 2 · Metric · 20/11 · TV2 · 2026-11-26 05:06 · git `n/a`*

- Split lesion-level (seed split 42), metric trên **val** · ResNet-50 (timm, pretrained), AdamW lr 0.0001, wd 1e-2, cosine, bs 32, 15 epoch · runs 5/5

### Kết quả từng run (%, ECE×100)
|    | method    |   seed |   macro_f1 |   rare3 |   bal_acc |   ece |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|---:|:----------|-------:|-----------:|--------:|----------:|------:|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
|  0 | ce        |     42 |      58.32 |   42.99 |     58.2  |  5.25 |       48.98 |     73.13 |     62.25 |     0    |     49.67 |    93.35 |         80 |
|  1 | wce       |     42 |      68.23 |   82.33 |     73.92 |  4.04 |       81.63 |     70.15 |     51.66 |    70.37 |     66.01 |    82.64 |         95 |
|  2 | focal     |     42 |      63.47 |   54.79 |     61.55 |  6.59 |       63.27 |     67.16 |     58.28 |    11.11 |     46.41 |    94.59 |         90 |
|  3 | logit_adj |     42 |      61.12 |   74.17 |     70.51 |  2.04 |       63.27 |     71.64 |     58.28 |    59.26 |     55.56 |    85.55 |        100 |
|  4 | ldam_drw  |     42 |      62.15 |   60.29 |     65.25 |  4.55 |       67.35 |     74.63 |     55.63 |    18.52 |     56.21 |    89.4  |         95 |

### Recall từng lớp (%), trung bình theo seed; lớp hiếm: akiec, vasc, df
| method    |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|:----------|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
| ce        |        49   |      73.1 |      62.3 |      0   |      49.7 |     93.3 |         80 |
| focal     |        63.3 |      67.2 |      58.3 |     11.1 |      46.4 |     94.6 |         90 |
| ldam_drw  |        67.3 |      74.6 |      55.6 |     18.5 |      56.2 |     89.4 |         95 |
| logit_adj |        63.3 |      71.6 |      58.3 |     59.3 |      55.6 |     85.6 |        100 |
| wce       |        81.6 |      70.1 |      51.7 |     70.4 |      66   |     82.6 |         95 |

### Câu mô tả (EN, dán thẳng vào báo cáo)
- **CE**: Macro-F1 58.3%, Rare-3 recall 43.0% (on val, n=1 seed).
- **Weighted CE**: Macro-F1 68.2%, Rare-3 recall 82.3% (on val, n=1 seed).
- **Focal (γ=2)**: Macro-F1 63.5%, Rare-3 recall 54.8% (on val, n=1 seed).
- **LA**: Macro-F1 61.1%, Rare-3 recall 74.2% (on val, n=1 seed).
- **LDAM-style DRW (linear)**: Macro-F1 62.1%, Rare-3 recall 60.3% (on val, n=1 seed).

---

## [W2-6] Bảng so sánh baseline dưới lesion split
*Tuần 2 · Deliverable · 21–22/11 · TV2 · 2026-11-26 05:06 · git `n/a`*

- Split lesion-level (seed split 42), metric trên **val** · ResNet-50 (timm, pretrained), AdamW lr 0.0001, wd 1e-2, cosine, bs 32, 15 epoch · runs 10/10

### Kết quả từng run (%, ECE×100)
|    | method    |   seed |   macro_f1 |   rare3 |   bal_acc |   ece |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|---:|:----------|-------:|-----------:|--------:|----------:|------:|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
|  0 | ce        |     42 |      58.32 |   42.99 |     58.2  |  5.25 |       48.98 |     73.13 |     62.25 |     0    |     49.67 |    93.35 |         80 |
|  1 | ce        |     43 |      59.95 |   46.7  |     58.09 |  5.4  |       55.1  |     71.64 |     52.98 |     0    |     46.41 |    95.53 |         85 |
|  2 | wce       |     42 |      68.23 |   82.33 |     73.92 |  4.04 |       81.63 |     70.15 |     51.66 |    70.37 |     66.01 |    82.64 |         95 |
|  3 | wce       |     43 |      67.13 |   78.5  |     73.64 |  2.58 |       77.55 |     77.61 |     58.94 |    62.96 |     63.4  |    80.04 |         95 |
|  4 | focal     |     42 |      63.47 |   54.79 |     61.55 |  6.59 |       63.27 |     67.16 |     58.28 |    11.11 |     46.41 |    94.59 |         90 |
|  5 | focal     |     43 |      64.42 |   58.37 |     62.42 |  6.01 |       65.31 |     76.12 |     54.3  |    14.81 |     36.6  |    94.8  |         95 |
|  6 | logit_adj |     42 |      61.12 |   74.17 |     70.51 |  2.04 |       63.27 |     71.64 |     58.28 |    59.26 |     55.56 |    85.55 |        100 |
|  7 | logit_adj |     43 |      64.03 |   72.08 |     71.82 |  2.48 |       69.39 |     85.07 |     56.95 |    51.85 |     58.17 |    86.28 |         95 |
|  8 | ldam_drw  |     42 |      62.15 |   60.29 |     65.25 |  4.55 |       67.35 |     74.63 |     55.63 |    18.52 |     56.21 |    89.4  |         95 |
|  9 | ldam_drw  |     43 |      63.21 |   60.16 |     65.43 |  4.1  |       63.27 |     71.64 |     59.6  |    22.22 |     56.86 |    89.4  |         95 |

### Mean ± std theo seed
|                         | macro_f1     | rare3        | bal_acc      | ece         |
|:------------------------|:-------------|:-------------|:-------------|:------------|
| CE                      | 59.13 ± 1.15 | 44.85 ± 2.62 | 58.15 ± 0.07 | 5.32 ± 0.11 |
| Weighted CE             | 67.68 ± 0.77 | 80.42 ± 2.71 | 73.78 ± 0.20 | 3.31 ± 1.03 |
| Focal (γ=2)             | 63.95 ± 0.67 | 56.58 ± 2.53 | 61.98 ± 0.62 | 6.30 ± 0.40 |
| LA                      | 62.58 ± 2.06 | 73.13 ± 1.48 | 71.16 ± 0.93 | 2.26 ± 0.31 |
| LDAM-style DRW (linear) | 62.68 ± 0.75 | 60.23 ± 0.09 | 65.34 ± 0.13 | 4.33 ± 0.32 |

### Recall từng lớp (%), trung bình theo seed; lớp hiếm: akiec, vasc, df
| method    |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|:----------|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
| ce        |        52   |      72.4 |      57.6 |      0   |      48   |     94.4 |       82.5 |
| focal     |        64.3 |      71.6 |      56.3 |     13   |      41.5 |     94.7 |       92.5 |
| ldam_drw  |        65.3 |      73.1 |      57.6 |     20.4 |      56.5 |     89.4 |       95   |
| logit_adj |        66.3 |      78.4 |      57.6 |     55.6 |      56.9 |     85.9 |       97.5 |
| wce       |        79.6 |      73.9 |      55.3 |     66.7 |      64.7 |     81.3 |       95   |

### Câu mô tả (EN, dán thẳng vào báo cáo)
- **CE**: Macro-F1 59.1%, Rare-3 recall 44.8% (on val, n=2 seeds).
- **Weighted CE**: Macro-F1 67.7%, Rare-3 recall 80.4% (on val, n=2 seeds).
- **Focal (γ=2)**: Macro-F1 63.9%, Rare-3 recall 56.6% (on val, n=2 seeds).
- **LA**: Macro-F1 62.6%, Rare-3 recall 73.1% (on val, n=2 seeds).
- **LDAM-style DRW (linear)**: Macro-F1 62.7%, Rare-3 recall 60.2% (on val, n=2 seeds).

---

## [W3-1] Implement DH-LA (Logit Adj + hardness weight động)
*Tuần 3 · Method · 24/11 · TV2 · 2026-11-26 05:06 · git `n/a`*

- Split lesion-level (seed split 42), metric trên **val** · ResNet-50 (timm, pretrained), AdamW lr 0.0001, wd 1e-2, cosine, bs 32, 15 epoch · runs 1/1

### Kết quả từng run (%, ECE×100)
|    | method        |   seed |   macro_f1 |   rare3 |   bal_acc |   ece |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|---:|:--------------|-------:|-----------:|--------:|----------:|------:|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
|  0 | dhla_conf_dyn |     42 |       60.7 |   78.13 |     71.98 |     4 |       71.43 |     71.64 |      59.6 |    62.96 |     55.56 |    82.64 |        100 |

### Recall từng lớp (%), trung bình theo seed; lớp hiếm: akiec, vasc, df
| method        |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|:--------------|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
| dhla_conf_dyn |        71.4 |      71.6 |      59.6 |       63 |      55.6 |     82.6 |        100 |

### Câu mô tả (EN, dán thẳng vào báo cáo)
- **DH-LA (ours)**: Macro-F1 60.7%, Rare-3 recall 78.1% (on val, n=1 seed).

---

## [W3-3] Ablation: static vs dynamic weight
*Tuần 3 · Ablation · 26/11 · TV2 · 2026-11-26 05:06 · git `n/a`*

- Split lesion-level (seed split 42), metric trên **val** · ResNet-50 (timm, pretrained), AdamW lr 0.0001, wd 1e-2, cosine, bs 32, 15 epoch · runs 1/1

### Kết quả từng run (%, ECE×100)
|    | method           |   seed |   macro_f1 |   rare3 |   bal_acc |   ece |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|---:|:-----------------|-------:|-----------:|--------:|----------:|------:|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
|  0 | dhla_conf_static |     42 |      61.91 |   79.92 |     73.15 |  1.99 |       69.39 |     73.13 |     60.26 |    70.37 |     56.86 |    82.02 |        100 |

### Recall từng lớp (%), trung bình theo seed; lớp hiếm: akiec, vasc, df
| method           |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|:-----------------|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
| dhla_conf_static |        69.4 |      73.1 |      60.3 |     70.4 |      56.9 |       82 |        100 |

### Câu mô tả (EN, dán thẳng vào báo cáo)
- **DH-LA static**: Macro-F1 61.9%, Rare-3 recall 79.9% (on val, n=1 seed).

---

## [W3-4] Ablation: confidence vs loss-based hardness
*Tuần 3 · Ablation · 26/11 · TV2 · 2026-11-26 05:06 · git `n/a`*

- Split lesion-level (seed split 42), metric trên **val** · ResNet-50 (timm, pretrained), AdamW lr 0.0001, wd 1e-2, cosine, bs 32, 15 epoch · runs 1/1

### Kết quả từng run (%, ECE×100)
|    | method        |   seed |   macro_f1 |   rare3 |   bal_acc |   ece |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|---:|:--------------|-------:|-----------:|--------:|----------:|------:|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
|  0 | dhla_loss_dyn |     42 |      57.72 |   83.75 |     74.61 |  5.31 |       73.47 |     82.09 |     57.62 |    77.78 |     57.52 |     73.8 |        100 |

### Recall từng lớp (%), trung bình theo seed; lớp hiếm: akiec, vasc, df
| method        |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|:--------------|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
| dhla_loss_dyn |        73.5 |      82.1 |      57.6 |     77.8 |      57.5 |     73.8 |        100 |

### Câu mô tả (EN, dán thẳng vào báo cáo)
- **DH-LA loss-hard**: Macro-F1 57.7%, Rare-3 recall 83.7% (on val, n=1 seed).

---

## [W2-1] Implement + train Class-weighted CE
*Tuần 2 · Baseline · 17/11 · TV2 · 2026-11-26 05:22 · git `n/a`*

- Split lesion-level (seed split 42), metric trên **val** · ResNet-50 (timm, pretrained), AdamW lr 0.0001, wd 1e-2, cosine, bs 32, 15 epoch · runs 1/1

### Kết quả từng run (%, ECE×100)
|    | method   |   seed |   macro_f1 |   rare3 |   bal_acc |   ece |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|---:|:---------|-------:|-----------:|--------:|----------:|------:|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
|  0 | wce      |     42 |      68.23 |   82.33 |     73.92 |  4.04 |       81.63 |     70.15 |     51.66 |    70.37 |     66.01 |    82.64 |         95 |

### Recall từng lớp (%), trung bình theo seed; lớp hiếm: akiec, vasc, df
| method   |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|:---------|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
| wce      |        81.6 |      70.1 |      51.7 |     70.4 |        66 |     82.6 |         95 |

### Câu mô tả (EN, dán thẳng vào báo cáo)
- **Weighted CE**: Macro-F1 68.2%, Rare-3 recall 82.3% (on val, n=1 seed).

---

## [W2-2] Implement + train Focal Loss
*Tuần 2 · Baseline · 17/11 · TV2 · 2026-11-26 05:22 · git `n/a`*

- Split lesion-level (seed split 42), metric trên **val** · ResNet-50 (timm, pretrained), AdamW lr 0.0001, wd 1e-2, cosine, bs 32, 15 epoch · runs 1/1

### Kết quả từng run (%, ECE×100)
|    | method   |   seed |   macro_f1 |   rare3 |   bal_acc |   ece |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|---:|:---------|-------:|-----------:|--------:|----------:|------:|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
|  0 | focal    |     42 |      63.47 |   54.79 |     61.55 |  6.59 |       63.27 |     67.16 |     58.28 |    11.11 |     46.41 |    94.59 |         90 |

### Recall từng lớp (%), trung bình theo seed; lớp hiếm: akiec, vasc, df
| method   |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|:---------|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
| focal    |        63.3 |      67.2 |      58.3 |     11.1 |      46.4 |     94.6 |         90 |

### Câu mô tả (EN, dán thẳng vào báo cáo)
- **Focal (γ=2)**: Macro-F1 63.5%, Rare-3 recall 54.8% (on val, n=1 seed).

---

## [W2-3] Implement + train Logit Adjustment
*Tuần 2 · Baseline · 18/11 · TV2 · 2026-11-26 05:22 · git `n/a`*

- Split lesion-level (seed split 42), metric trên **val** · ResNet-50 (timm, pretrained), AdamW lr 0.0001, wd 1e-2, cosine, bs 32, 15 epoch · runs 1/1

### Kết quả từng run (%, ECE×100)
|    | method    |   seed |   macro_f1 |   rare3 |   bal_acc |   ece |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|---:|:----------|-------:|-----------:|--------:|----------:|------:|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
|  0 | logit_adj |     42 |      61.12 |   74.17 |     70.51 |  2.04 |       63.27 |     71.64 |     58.28 |    59.26 |     55.56 |    85.55 |        100 |

### Recall từng lớp (%), trung bình theo seed; lớp hiếm: akiec, vasc, df
| method    |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|:----------|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
| logit_adj |        63.3 |      71.6 |      58.3 |     59.3 |      55.6 |     85.6 |        100 |

### Câu mô tả (EN, dán thẳng vào báo cáo)
- **LA**: Macro-F1 61.1%, Rare-3 recall 74.2% (on val, n=1 seed).

---

## [W2-4] Implement + train LDAM-style DRW (linear head, s=1)
*Tuần 2 · Baseline · 19/11 · TV2 · 2026-11-26 05:22 · git `n/a`*

- Split lesion-level (seed split 42), metric trên **val** · ResNet-50 (timm, pretrained), AdamW lr 0.0001, wd 1e-2, cosine, bs 32, 15 epoch · runs 1/1

### Kết quả từng run (%, ECE×100)
|    | method   |   seed |   macro_f1 |   rare3 |   bal_acc |   ece |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|---:|:---------|-------:|-----------:|--------:|----------:|------:|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
|  0 | ldam_drw |     42 |      62.15 |   60.29 |     65.25 |  4.55 |       67.35 |     74.63 |     55.63 |    18.52 |     56.21 |     89.4 |         95 |

### Recall từng lớp (%), trung bình theo seed; lớp hiếm: akiec, vasc, df
| method   |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|:---------|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
| ldam_drw |        67.3 |      74.6 |      55.6 |     18.5 |      56.2 |     89.4 |         95 |

### Câu mô tả (EN, dán thẳng vào báo cáo)
- **LDAM-style DRW (linear)**: Macro-F1 62.1%, Rare-3 recall 60.3% (on val, n=1 seed).

---

## [W2-5] Tính Macro-F1 + Per-class Recall (df, vasc, akiec)
*Tuần 2 · Metric · 20/11 · TV2 · 2026-11-26 05:22 · git `n/a`*

- Split lesion-level (seed split 42), metric trên **val** · ResNet-50 (timm, pretrained), AdamW lr 0.0001, wd 1e-2, cosine, bs 32, 15 epoch · runs 5/5

### Kết quả từng run (%, ECE×100)
|    | method    |   seed |   macro_f1 |   rare3 |   bal_acc |   ece |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|---:|:----------|-------:|-----------:|--------:|----------:|------:|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
|  0 | ce        |     42 |      58.32 |   42.99 |     58.2  |  5.25 |       48.98 |     73.13 |     62.25 |     0    |     49.67 |    93.35 |         80 |
|  1 | wce       |     42 |      68.23 |   82.33 |     73.92 |  4.04 |       81.63 |     70.15 |     51.66 |    70.37 |     66.01 |    82.64 |         95 |
|  2 | focal     |     42 |      63.47 |   54.79 |     61.55 |  6.59 |       63.27 |     67.16 |     58.28 |    11.11 |     46.41 |    94.59 |         90 |
|  3 | logit_adj |     42 |      61.12 |   74.17 |     70.51 |  2.04 |       63.27 |     71.64 |     58.28 |    59.26 |     55.56 |    85.55 |        100 |
|  4 | ldam_drw  |     42 |      62.15 |   60.29 |     65.25 |  4.55 |       67.35 |     74.63 |     55.63 |    18.52 |     56.21 |    89.4  |         95 |

### Recall từng lớp (%), trung bình theo seed; lớp hiếm: akiec, vasc, df
| method    |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|:----------|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
| ce        |        49   |      73.1 |      62.3 |      0   |      49.7 |     93.3 |         80 |
| focal     |        63.3 |      67.2 |      58.3 |     11.1 |      46.4 |     94.6 |         90 |
| ldam_drw  |        67.3 |      74.6 |      55.6 |     18.5 |      56.2 |     89.4 |         95 |
| logit_adj |        63.3 |      71.6 |      58.3 |     59.3 |      55.6 |     85.6 |        100 |
| wce       |        81.6 |      70.1 |      51.7 |     70.4 |      66   |     82.6 |         95 |

### Câu mô tả (EN, dán thẳng vào báo cáo)
- **CE**: Macro-F1 58.3%, Rare-3 recall 43.0% (on val, n=1 seed).
- **Weighted CE**: Macro-F1 68.2%, Rare-3 recall 82.3% (on val, n=1 seed).
- **Focal (γ=2)**: Macro-F1 63.5%, Rare-3 recall 54.8% (on val, n=1 seed).
- **LA**: Macro-F1 61.1%, Rare-3 recall 74.2% (on val, n=1 seed).
- **LDAM-style DRW (linear)**: Macro-F1 62.1%, Rare-3 recall 60.3% (on val, n=1 seed).

---

## [W2-6] Bảng so sánh baseline dưới lesion split
*Tuần 2 · Deliverable · 21–22/11 · TV2 · 2026-11-26 05:22 · git `n/a`*

- Split lesion-level (seed split 42), metric trên **val** · ResNet-50 (timm, pretrained), AdamW lr 0.0001, wd 1e-2, cosine, bs 32, 15 epoch · runs 10/10

### Kết quả từng run (%, ECE×100)
|    | method    |   seed |   macro_f1 |   rare3 |   bal_acc |   ece |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|---:|:----------|-------:|-----------:|--------:|----------:|------:|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
|  0 | ce        |     42 |      58.32 |   42.99 |     58.2  |  5.25 |       48.98 |     73.13 |     62.25 |     0    |     49.67 |    93.35 |         80 |
|  1 | ce        |     43 |      59.95 |   46.7  |     58.09 |  5.4  |       55.1  |     71.64 |     52.98 |     0    |     46.41 |    95.53 |         85 |
|  2 | wce       |     42 |      68.23 |   82.33 |     73.92 |  4.04 |       81.63 |     70.15 |     51.66 |    70.37 |     66.01 |    82.64 |         95 |
|  3 | wce       |     43 |      67.13 |   78.5  |     73.64 |  2.58 |       77.55 |     77.61 |     58.94 |    62.96 |     63.4  |    80.04 |         95 |
|  4 | focal     |     42 |      63.47 |   54.79 |     61.55 |  6.59 |       63.27 |     67.16 |     58.28 |    11.11 |     46.41 |    94.59 |         90 |
|  5 | focal     |     43 |      64.42 |   58.37 |     62.42 |  6.01 |       65.31 |     76.12 |     54.3  |    14.81 |     36.6  |    94.8  |         95 |
|  6 | logit_adj |     42 |      61.12 |   74.17 |     70.51 |  2.04 |       63.27 |     71.64 |     58.28 |    59.26 |     55.56 |    85.55 |        100 |
|  7 | logit_adj |     43 |      64.03 |   72.08 |     71.82 |  2.48 |       69.39 |     85.07 |     56.95 |    51.85 |     58.17 |    86.28 |         95 |
|  8 | ldam_drw  |     42 |      62.15 |   60.29 |     65.25 |  4.55 |       67.35 |     74.63 |     55.63 |    18.52 |     56.21 |    89.4  |         95 |
|  9 | ldam_drw  |     43 |      63.21 |   60.16 |     65.43 |  4.1  |       63.27 |     71.64 |     59.6  |    22.22 |     56.86 |    89.4  |         95 |

### Mean ± std theo seed
|                         | macro_f1     | rare3        | bal_acc      | ece         |
|:------------------------|:-------------|:-------------|:-------------|:------------|
| CE                      | 59.13 ± 1.15 | 44.85 ± 2.62 | 58.15 ± 0.07 | 5.32 ± 0.11 |
| Weighted CE             | 67.68 ± 0.77 | 80.42 ± 2.71 | 73.78 ± 0.20 | 3.31 ± 1.03 |
| Focal (γ=2)             | 63.95 ± 0.67 | 56.58 ± 2.53 | 61.98 ± 0.62 | 6.30 ± 0.40 |
| LA                      | 62.58 ± 2.06 | 73.13 ± 1.48 | 71.16 ± 0.93 | 2.26 ± 0.31 |
| LDAM-style DRW (linear) | 62.68 ± 0.75 | 60.23 ± 0.09 | 65.34 ± 0.13 | 4.33 ± 0.32 |

### Recall từng lớp (%), trung bình theo seed; lớp hiếm: akiec, vasc, df
| method    |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|:----------|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
| ce        |        52   |      72.4 |      57.6 |      0   |      48   |     94.4 |       82.5 |
| focal     |        64.3 |      71.6 |      56.3 |     13   |      41.5 |     94.7 |       92.5 |
| ldam_drw  |        65.3 |      73.1 |      57.6 |     20.4 |      56.5 |     89.4 |       95   |
| logit_adj |        66.3 |      78.4 |      57.6 |     55.6 |      56.9 |     85.9 |       97.5 |
| wce       |        79.6 |      73.9 |      55.3 |     66.7 |      64.7 |     81.3 |       95   |

### Câu mô tả (EN, dán thẳng vào báo cáo)
- **CE**: Macro-F1 59.1%, Rare-3 recall 44.8% (on val, n=2 seeds).
- **Weighted CE**: Macro-F1 67.7%, Rare-3 recall 80.4% (on val, n=2 seeds).
- **Focal (γ=2)**: Macro-F1 63.9%, Rare-3 recall 56.6% (on val, n=2 seeds).
- **LA**: Macro-F1 62.6%, Rare-3 recall 73.1% (on val, n=2 seeds).
- **LDAM-style DRW (linear)**: Macro-F1 62.7%, Rare-3 recall 60.2% (on val, n=2 seeds).

---

## [W3-1] Implement DH-LA (Logit Adj + hardness weight động)
*Tuần 3 · Method · 24/11 · TV2 · 2026-11-26 05:22 · git `n/a`*

- Split lesion-level (seed split 42), metric trên **val** · ResNet-50 (timm, pretrained), AdamW lr 0.0001, wd 1e-2, cosine, bs 32, 15 epoch · runs 1/1

### Kết quả từng run (%, ECE×100)
|    | method        |   seed |   macro_f1 |   rare3 |   bal_acc |   ece |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|---:|:--------------|-------:|-----------:|--------:|----------:|------:|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
|  0 | dhla_conf_dyn |     42 |       60.7 |   78.13 |     71.98 |     4 |       71.43 |     71.64 |      59.6 |    62.96 |     55.56 |    82.64 |        100 |

### Recall từng lớp (%), trung bình theo seed; lớp hiếm: akiec, vasc, df
| method        |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|:--------------|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
| dhla_conf_dyn |        71.4 |      71.6 |      59.6 |       63 |      55.6 |     82.6 |        100 |

### Câu mô tả (EN, dán thẳng vào báo cáo)
- **DH-LA (ours)**: Macro-F1 60.7%, Rare-3 recall 78.1% (on val, n=1 seed).

---

## [W3-2] Ablation: bỏ hardness weight (= Logit Adjustment thuần)
*Tuần 3 · Ablation · 25/11 · TV2 · 2026-11-26 05:22 · git `n/a`*

- Split lesion-level (seed split 42), metric trên **val** · ResNet-50 (timm, pretrained), AdamW lr 0.0001, wd 1e-2, cosine, bs 32, 15 epoch · runs 1/1

### Kết quả từng run (%, ECE×100)
|    | method    |   seed |   macro_f1 |   rare3 |   bal_acc |   ece |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|---:|:----------|-------:|-----------:|--------:|----------:|------:|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
|  0 | logit_adj |     42 |      61.12 |   74.17 |     70.51 |  2.04 |       63.27 |     71.64 |     58.28 |    59.26 |     55.56 |    85.55 |        100 |

### Recall từng lớp (%), trung bình theo seed; lớp hiếm: akiec, vasc, df
| method    |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|:----------|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
| logit_adj |        63.3 |      71.6 |      58.3 |     59.3 |      55.6 |     85.6 |        100 |

### Câu mô tả (EN, dán thẳng vào báo cáo)
- **LA**: Macro-F1 61.1%, Rare-3 recall 74.2% (on val, n=1 seed).

---

## [W3-3] Ablation: static vs dynamic weight
*Tuần 3 · Ablation · 26/11 · TV2 · 2026-11-26 05:22 · git `n/a`*

- Split lesion-level (seed split 42), metric trên **val** · ResNet-50 (timm, pretrained), AdamW lr 0.0001, wd 1e-2, cosine, bs 32, 15 epoch · runs 1/1

### Kết quả từng run (%, ECE×100)
|    | method           |   seed |   macro_f1 |   rare3 |   bal_acc |   ece |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|---:|:-----------------|-------:|-----------:|--------:|----------:|------:|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
|  0 | dhla_conf_static |     42 |      61.91 |   79.92 |     73.15 |  1.99 |       69.39 |     73.13 |     60.26 |    70.37 |     56.86 |    82.02 |        100 |

### Recall từng lớp (%), trung bình theo seed; lớp hiếm: akiec, vasc, df
| method           |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|:-----------------|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
| dhla_conf_static |        69.4 |      73.1 |      60.3 |     70.4 |      56.9 |       82 |        100 |

### Câu mô tả (EN, dán thẳng vào báo cáo)
- **DH-LA static**: Macro-F1 61.9%, Rare-3 recall 79.9% (on val, n=1 seed).

---

## [W3-4] Ablation: confidence vs loss-based hardness
*Tuần 3 · Ablation · 26/11 · TV2 · 2026-11-26 05:22 · git `n/a`*

- Split lesion-level (seed split 42), metric trên **val** · ResNet-50 (timm, pretrained), AdamW lr 0.0001, wd 1e-2, cosine, bs 32, 15 epoch · runs 1/1

### Kết quả từng run (%, ECE×100)
|    | method        |   seed |   macro_f1 |   rare3 |   bal_acc |   ece |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|---:|:--------------|-------:|-----------:|--------:|----------:|------:|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
|  0 | dhla_loss_dyn |     42 |      57.72 |   83.75 |     74.61 |  5.31 |       73.47 |     82.09 |     57.62 |    77.78 |     57.52 |     73.8 |        100 |

### Recall từng lớp (%), trung bình theo seed; lớp hiếm: akiec, vasc, df
| method        |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|:--------------|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
| dhla_loss_dyn |        73.5 |      82.1 |      57.6 |     77.8 |      57.5 |     73.8 |        100 |

### Câu mô tả (EN, dán thẳng vào báo cáo)
- **DH-LA loss-hard**: Macro-F1 57.7%, Rare-3 recall 83.7% (on val, n=1 seed).

---

## [W3-5] DH-LA vs tất cả baseline (Macro-F1 + mean recall 3 lớp hiếm)
*Tuần 3 · So sánh · 27/11 · TV2 · 2026-11-26 05:23 · git `n/a`*

- Split lesion-level (seed split 42), metric trên **val** · ResNet-50 (timm, pretrained), AdamW lr 0.0001, wd 1e-2, cosine, bs 32, 15 epoch · runs 6/6

### Kết quả từng run (%, ECE×100)
|    | method        |   seed |   macro_f1 |   rare3 |   bal_acc |   ece |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|---:|:--------------|-------:|-----------:|--------:|----------:|------:|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
|  0 | ce            |     42 |      58.32 |   42.99 |     58.2  |  5.25 |       48.98 |     73.13 |     62.25 |     0    |     49.67 |    93.35 |         80 |
|  1 | wce           |     42 |      68.23 |   82.33 |     73.92 |  4.04 |       81.63 |     70.15 |     51.66 |    70.37 |     66.01 |    82.64 |         95 |
|  2 | focal         |     42 |      63.47 |   54.79 |     61.55 |  6.59 |       63.27 |     67.16 |     58.28 |    11.11 |     46.41 |    94.59 |         90 |
|  3 | logit_adj     |     42 |      61.12 |   74.17 |     70.51 |  2.04 |       63.27 |     71.64 |     58.28 |    59.26 |     55.56 |    85.55 |        100 |
|  4 | ldam_drw      |     42 |      62.15 |   60.29 |     65.25 |  4.55 |       67.35 |     74.63 |     55.63 |    18.52 |     56.21 |    89.4  |         95 |
|  5 | dhla_conf_dyn |     42 |      60.7  |   78.13 |     71.98 |  4    |       71.43 |     71.64 |     59.6  |    62.96 |     55.56 |    82.64 |        100 |

### Recall từng lớp (%), trung bình theo seed; lớp hiếm: akiec, vasc, df
| method        |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|:--------------|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
| ce            |        49   |      73.1 |      62.3 |      0   |      49.7 |     93.3 |         80 |
| dhla_conf_dyn |        71.4 |      71.6 |      59.6 |     63   |      55.6 |     82.6 |        100 |
| focal         |        63.3 |      67.2 |      58.3 |     11.1 |      46.4 |     94.6 |         90 |
| ldam_drw      |        67.3 |      74.6 |      55.6 |     18.5 |      56.2 |     89.4 |         95 |
| logit_adj     |        63.3 |      71.6 |      58.3 |     59.3 |      55.6 |     85.6 |        100 |
| wce           |        81.6 |      70.1 |      51.7 |     70.4 |      66   |     82.6 |         95 |

### Câu mô tả (EN, dán thẳng vào báo cáo)
- **CE**: Macro-F1 58.3%, Rare-3 recall 43.0% (on val, n=1 seed).
- **Weighted CE**: Macro-F1 68.2%, Rare-3 recall 82.3% (on val, n=1 seed).
- **Focal (γ=2)**: Macro-F1 63.5%, Rare-3 recall 54.8% (on val, n=1 seed).
- **LA**: Macro-F1 61.1%, Rare-3 recall 74.2% (on val, n=1 seed).
- **LDAM-style DRW (linear)**: Macro-F1 62.1%, Rare-3 recall 60.3% (on val, n=1 seed).
- **DH-LA (ours)**: Macro-F1 60.7%, Rare-3 recall 78.1% (on val, n=1 seed).

---

## [W3-6] Quyết định giữ/sửa method (26/11/2026)

- **Quyết định:** Tiếp tục giữ DH-LA, chưa chốt Dynamic là cấu hình cuối
- **Lý do:** Trên validation seed 42, DH-LA confidence dynamic đạt Macro-F1 60.70% và Rare-3 Recall 78.13%. Phương pháp cải thiện Rare-3 Recall so với Logit Adjustment (74.17%), nhưng chưa vượt Weighted CE (Macro-F1 68.23%, Rare-3 82.33%). Ablation Static đạt Macro-F1 61.91% và Rare-3 Recall 79.92%, nhỉnh hơn Dynamic trên seed hiện tại. Tuy nhiên, mỗi biến thể mới có một seed nên chưa đủ bằng chứng để kết luận cấu hình nào ổn định và tốt hơn.
- **Việc tiếp theo:** Hoàn tất ablation Confidence vs Loss; chạy robustness với 3 seeds cho các phương pháp chính và 2 seeds cho ablation. So sánh mean ± std trên validation trước khi khóa phương pháp và đánh giá test.
- **Người quyết định:** TV2


---

## [W3-6] Bảng kết quả + quyết định giữ/sửa method
*Tuần 3 · Deliverable · 28–29/11 · TV2 · 2026-11-26 05:33 · git `n/a`*

- Split lesion-level (seed split 42), metric trên **val** · ResNet-50 (timm, pretrained), AdamW lr 0.0001, wd 1e-2, cosine, bs 32, 15 epoch · runs 8/8

### Kết quả từng run (%, ECE×100)
|    | method           |   seed |   macro_f1 |   rare3 |   bal_acc |   ece |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|---:|:-----------------|-------:|-----------:|--------:|----------:|------:|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
|  0 | ce               |     42 |      58.32 |   42.99 |     58.2  |  5.25 |       48.98 |     73.13 |     62.25 |     0    |     49.67 |    93.35 |         80 |
|  1 | wce              |     42 |      68.23 |   82.33 |     73.92 |  4.04 |       81.63 |     70.15 |     51.66 |    70.37 |     66.01 |    82.64 |         95 |
|  2 | focal            |     42 |      63.47 |   54.79 |     61.55 |  6.59 |       63.27 |     67.16 |     58.28 |    11.11 |     46.41 |    94.59 |         90 |
|  3 | logit_adj        |     42 |      61.12 |   74.17 |     70.51 |  2.04 |       63.27 |     71.64 |     58.28 |    59.26 |     55.56 |    85.55 |        100 |
|  4 | ldam_drw         |     42 |      62.15 |   60.29 |     65.25 |  4.55 |       67.35 |     74.63 |     55.63 |    18.52 |     56.21 |    89.4  |         95 |
|  5 | dhla_conf_dyn    |     42 |      60.7  |   78.13 |     71.98 |  4    |       71.43 |     71.64 |     59.6  |    62.96 |     55.56 |    82.64 |        100 |
|  6 | dhla_conf_static |     42 |      61.91 |   79.92 |     73.15 |  1.99 |       69.39 |     73.13 |     60.26 |    70.37 |     56.86 |    82.02 |        100 |
|  7 | dhla_loss_dyn    |     42 |      57.72 |   83.75 |     74.61 |  5.31 |       73.47 |     82.09 |     57.62 |    77.78 |     57.52 |    73.8  |        100 |

### Recall từng lớp (%), trung bình theo seed; lớp hiếm: akiec, vasc, df
| method           |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|:-----------------|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
| ce               |        49   |      73.1 |      62.3 |      0   |      49.7 |     93.3 |         80 |
| dhla_conf_dyn    |        71.4 |      71.6 |      59.6 |     63   |      55.6 |     82.6 |        100 |
| dhla_conf_static |        69.4 |      73.1 |      60.3 |     70.4 |      56.9 |     82   |        100 |
| dhla_loss_dyn    |        73.5 |      82.1 |      57.6 |     77.8 |      57.5 |     73.8 |        100 |
| focal            |        63.3 |      67.2 |      58.3 |     11.1 |      46.4 |     94.6 |         90 |
| ldam_drw         |        67.3 |      74.6 |      55.6 |     18.5 |      56.2 |     89.4 |         95 |
| logit_adj        |        63.3 |      71.6 |      58.3 |     59.3 |      55.6 |     85.6 |        100 |
| wce              |        81.6 |      70.1 |      51.7 |     70.4 |      66   |     82.6 |         95 |

### Câu mô tả (EN, dán thẳng vào báo cáo)
- **CE**: Macro-F1 58.3%, Rare-3 recall 43.0% (on val, n=1 seed).
- **Weighted CE**: Macro-F1 68.2%, Rare-3 recall 82.3% (on val, n=1 seed).
- **Focal (γ=2)**: Macro-F1 63.5%, Rare-3 recall 54.8% (on val, n=1 seed).
- **LA**: Macro-F1 61.1%, Rare-3 recall 74.2% (on val, n=1 seed).
- **LDAM-style DRW (linear)**: Macro-F1 62.1%, Rare-3 recall 60.3% (on val, n=1 seed).
- **DH-LA (ours)**: Macro-F1 60.7%, Rare-3 recall 78.1% (on val, n=1 seed).
- **DH-LA static**: Macro-F1 61.9%, Rare-3 recall 79.9% (on val, n=1 seed).
- **DH-LA loss-hard**: Macro-F1 57.7%, Rare-3 recall 83.7% (on val, n=1 seed).

---

## [W2-1] Implement + train Class-weighted CE
*Tuần 2 · Baseline · 17/11 · TV2 · 2026-11-27 03:37 · git `n/a`*

- Split lesion-level (seed split 42), metric trên **val** · ResNet-50 (timm, pretrained), AdamW lr 0.0001, wd 1e-2, cosine, bs 32, 15 epoch · runs 1/1

### Kết quả từng run (%, ECE×100)
|    | method   |   seed |   macro_f1 |   rare3 |   bal_acc |   ece |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|---:|:---------|-------:|-----------:|--------:|----------:|------:|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
|  0 | wce      |     42 |      68.23 |   82.33 |     73.92 |  4.04 |       81.63 |     70.15 |     51.66 |    70.37 |     66.01 |    82.64 |         95 |

### Recall từng lớp (%), trung bình theo seed; lớp hiếm: akiec, vasc, df
| method   |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|:---------|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
| wce      |        81.6 |      70.1 |      51.7 |     70.4 |        66 |     82.6 |         95 |

### Câu mô tả (EN, dán thẳng vào báo cáo)
- **Weighted CE**: Macro-F1 68.2%, Rare-3 recall 82.3% (on val, n=1 seed).

---

## [W2-2] Implement + train Focal Loss
*Tuần 2 · Baseline · 17/11 · TV2 · 2026-11-27 03:38 · git `n/a`*

- Split lesion-level (seed split 42), metric trên **val** · ResNet-50 (timm, pretrained), AdamW lr 0.0001, wd 1e-2, cosine, bs 32, 15 epoch · runs 1/1

### Kết quả từng run (%, ECE×100)
|    | method   |   seed |   macro_f1 |   rare3 |   bal_acc |   ece |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|---:|:---------|-------:|-----------:|--------:|----------:|------:|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
|  0 | focal    |     42 |      63.47 |   54.79 |     61.55 |  6.59 |       63.27 |     67.16 |     58.28 |    11.11 |     46.41 |    94.59 |         90 |

### Recall từng lớp (%), trung bình theo seed; lớp hiếm: akiec, vasc, df
| method   |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|:---------|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
| focal    |        63.3 |      67.2 |      58.3 |     11.1 |      46.4 |     94.6 |         90 |

### Câu mô tả (EN, dán thẳng vào báo cáo)
- **Focal (γ=2)**: Macro-F1 63.5%, Rare-3 recall 54.8% (on val, n=1 seed).

---

## [W2-3] Implement + train Logit Adjustment
*Tuần 2 · Baseline · 18/11 · TV2 · 2026-11-27 03:38 · git `n/a`*

- Split lesion-level (seed split 42), metric trên **val** · ResNet-50 (timm, pretrained), AdamW lr 0.0001, wd 1e-2, cosine, bs 32, 15 epoch · runs 1/1

### Kết quả từng run (%, ECE×100)
|    | method    |   seed |   macro_f1 |   rare3 |   bal_acc |   ece |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|---:|:----------|-------:|-----------:|--------:|----------:|------:|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
|  0 | logit_adj |     42 |      61.12 |   74.17 |     70.51 |  2.04 |       63.27 |     71.64 |     58.28 |    59.26 |     55.56 |    85.55 |        100 |

### Recall từng lớp (%), trung bình theo seed; lớp hiếm: akiec, vasc, df
| method    |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|:----------|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
| logit_adj |        63.3 |      71.6 |      58.3 |     59.3 |      55.6 |     85.6 |        100 |

### Câu mô tả (EN, dán thẳng vào báo cáo)
- **LA**: Macro-F1 61.1%, Rare-3 recall 74.2% (on val, n=1 seed).

---

## [W2-4] Implement + train LDAM-style DRW (linear head, s=1)
*Tuần 2 · Baseline · 19/11 · TV2 · 2026-11-27 03:38 · git `n/a`*

- Split lesion-level (seed split 42), metric trên **val** · ResNet-50 (timm, pretrained), AdamW lr 0.0001, wd 1e-2, cosine, bs 32, 15 epoch · runs 1/1

### Kết quả từng run (%, ECE×100)
|    | method   |   seed |   macro_f1 |   rare3 |   bal_acc |   ece |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|---:|:---------|-------:|-----------:|--------:|----------:|------:|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
|  0 | ldam_drw |     42 |      62.15 |   60.29 |     65.25 |  4.55 |       67.35 |     74.63 |     55.63 |    18.52 |     56.21 |     89.4 |         95 |

### Recall từng lớp (%), trung bình theo seed; lớp hiếm: akiec, vasc, df
| method   |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|:---------|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
| ldam_drw |        67.3 |      74.6 |      55.6 |     18.5 |      56.2 |     89.4 |         95 |

### Câu mô tả (EN, dán thẳng vào báo cáo)
- **LDAM-style DRW (linear)**: Macro-F1 62.1%, Rare-3 recall 60.3% (on val, n=1 seed).

---

## [W2-5] Tính Macro-F1 + Per-class Recall (df, vasc, akiec)
*Tuần 2 · Metric · 20/11 · TV2 · 2026-11-27 03:38 · git `n/a`*

- Split lesion-level (seed split 42), metric trên **val** · ResNet-50 (timm, pretrained), AdamW lr 0.0001, wd 1e-2, cosine, bs 32, 15 epoch · runs 5/5

### Kết quả từng run (%, ECE×100)
|    | method    |   seed |   macro_f1 |   rare3 |   bal_acc |   ece |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|---:|:----------|-------:|-----------:|--------:|----------:|------:|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
|  0 | ce        |     42 |      58.32 |   42.99 |     58.2  |  5.25 |       48.98 |     73.13 |     62.25 |     0    |     49.67 |    93.35 |         80 |
|  1 | wce       |     42 |      68.23 |   82.33 |     73.92 |  4.04 |       81.63 |     70.15 |     51.66 |    70.37 |     66.01 |    82.64 |         95 |
|  2 | focal     |     42 |      63.47 |   54.79 |     61.55 |  6.59 |       63.27 |     67.16 |     58.28 |    11.11 |     46.41 |    94.59 |         90 |
|  3 | logit_adj |     42 |      61.12 |   74.17 |     70.51 |  2.04 |       63.27 |     71.64 |     58.28 |    59.26 |     55.56 |    85.55 |        100 |
|  4 | ldam_drw  |     42 |      62.15 |   60.29 |     65.25 |  4.55 |       67.35 |     74.63 |     55.63 |    18.52 |     56.21 |    89.4  |         95 |

### Recall từng lớp (%), trung bình theo seed; lớp hiếm: akiec, vasc, df
| method    |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|:----------|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
| ce        |        49   |      73.1 |      62.3 |      0   |      49.7 |     93.3 |         80 |
| focal     |        63.3 |      67.2 |      58.3 |     11.1 |      46.4 |     94.6 |         90 |
| ldam_drw  |        67.3 |      74.6 |      55.6 |     18.5 |      56.2 |     89.4 |         95 |
| logit_adj |        63.3 |      71.6 |      58.3 |     59.3 |      55.6 |     85.6 |        100 |
| wce       |        81.6 |      70.1 |      51.7 |     70.4 |      66   |     82.6 |         95 |

### Câu mô tả (EN, dán thẳng vào báo cáo)
- **CE**: Macro-F1 58.3%, Rare-3 recall 43.0% (on val, n=1 seed).
- **Weighted CE**: Macro-F1 68.2%, Rare-3 recall 82.3% (on val, n=1 seed).
- **Focal (γ=2)**: Macro-F1 63.5%, Rare-3 recall 54.8% (on val, n=1 seed).
- **LA**: Macro-F1 61.1%, Rare-3 recall 74.2% (on val, n=1 seed).
- **LDAM-style DRW (linear)**: Macro-F1 62.1%, Rare-3 recall 60.3% (on val, n=1 seed).

---

## [W2-6] Bảng so sánh baseline dưới lesion split
*Tuần 2 · Deliverable · 21–22/11 · TV2 · 2026-11-27 03:38 · git `n/a`*

- Split lesion-level (seed split 42), metric trên **val** · ResNet-50 (timm, pretrained), AdamW lr 0.0001, wd 1e-2, cosine, bs 32, 15 epoch · runs 10/10

### Kết quả từng run (%, ECE×100)
|    | method    |   seed |   macro_f1 |   rare3 |   bal_acc |   ece |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|---:|:----------|-------:|-----------:|--------:|----------:|------:|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
|  0 | ce        |     42 |      58.32 |   42.99 |     58.2  |  5.25 |       48.98 |     73.13 |     62.25 |     0    |     49.67 |    93.35 |         80 |
|  1 | ce        |     43 |      59.95 |   46.7  |     58.09 |  5.4  |       55.1  |     71.64 |     52.98 |     0    |     46.41 |    95.53 |         85 |
|  2 | wce       |     42 |      68.23 |   82.33 |     73.92 |  4.04 |       81.63 |     70.15 |     51.66 |    70.37 |     66.01 |    82.64 |         95 |
|  3 | wce       |     43 |      67.13 |   78.5  |     73.64 |  2.58 |       77.55 |     77.61 |     58.94 |    62.96 |     63.4  |    80.04 |         95 |
|  4 | focal     |     42 |      63.47 |   54.79 |     61.55 |  6.59 |       63.27 |     67.16 |     58.28 |    11.11 |     46.41 |    94.59 |         90 |
|  5 | focal     |     43 |      64.42 |   58.37 |     62.42 |  6.01 |       65.31 |     76.12 |     54.3  |    14.81 |     36.6  |    94.8  |         95 |
|  6 | logit_adj |     42 |      61.12 |   74.17 |     70.51 |  2.04 |       63.27 |     71.64 |     58.28 |    59.26 |     55.56 |    85.55 |        100 |
|  7 | logit_adj |     43 |      64.03 |   72.08 |     71.82 |  2.48 |       69.39 |     85.07 |     56.95 |    51.85 |     58.17 |    86.28 |         95 |
|  8 | ldam_drw  |     42 |      62.15 |   60.29 |     65.25 |  4.55 |       67.35 |     74.63 |     55.63 |    18.52 |     56.21 |    89.4  |         95 |
|  9 | ldam_drw  |     43 |      63.21 |   60.16 |     65.43 |  4.1  |       63.27 |     71.64 |     59.6  |    22.22 |     56.86 |    89.4  |         95 |

### Mean ± std theo seed
|                         | macro_f1     | rare3        | bal_acc      | ece         |
|:------------------------|:-------------|:-------------|:-------------|:------------|
| CE                      | 59.13 ± 1.15 | 44.85 ± 2.62 | 58.15 ± 0.07 | 5.32 ± 0.11 |
| Weighted CE             | 67.68 ± 0.77 | 80.42 ± 2.71 | 73.78 ± 0.20 | 3.31 ± 1.03 |
| Focal (γ=2)             | 63.95 ± 0.67 | 56.58 ± 2.53 | 61.98 ± 0.62 | 6.30 ± 0.40 |
| LA                      | 62.58 ± 2.06 | 73.13 ± 1.48 | 71.16 ± 0.93 | 2.26 ± 0.31 |
| LDAM-style DRW (linear) | 62.68 ± 0.75 | 60.23 ± 0.09 | 65.34 ± 0.13 | 4.33 ± 0.32 |

### Recall từng lớp (%), trung bình theo seed; lớp hiếm: akiec, vasc, df
| method    |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|:----------|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
| ce        |        52   |      72.4 |      57.6 |      0   |      48   |     94.4 |       82.5 |
| focal     |        64.3 |      71.6 |      56.3 |     13   |      41.5 |     94.7 |       92.5 |
| ldam_drw  |        65.3 |      73.1 |      57.6 |     20.4 |      56.5 |     89.4 |       95   |
| logit_adj |        66.3 |      78.4 |      57.6 |     55.6 |      56.9 |     85.9 |       97.5 |
| wce       |        79.6 |      73.9 |      55.3 |     66.7 |      64.7 |     81.3 |       95   |

### Câu mô tả (EN, dán thẳng vào báo cáo)
- **CE**: Macro-F1 59.1%, Rare-3 recall 44.8% (on val, n=2 seeds).
- **Weighted CE**: Macro-F1 67.7%, Rare-3 recall 80.4% (on val, n=2 seeds).
- **Focal (γ=2)**: Macro-F1 63.9%, Rare-3 recall 56.6% (on val, n=2 seeds).
- **LA**: Macro-F1 62.6%, Rare-3 recall 73.1% (on val, n=2 seeds).
- **LDAM-style DRW (linear)**: Macro-F1 62.7%, Rare-3 recall 60.2% (on val, n=2 seeds).

---

## [W3-1] Implement DH-LA (Logit Adj + hardness weight động)
*Tuần 3 · Method · 24/11 · TV2 · 2026-11-27 03:38 · git `n/a`*

- Split lesion-level (seed split 42), metric trên **val** · ResNet-50 (timm, pretrained), AdamW lr 0.0001, wd 1e-2, cosine, bs 32, 15 epoch · runs 1/1

### Kết quả từng run (%, ECE×100)
|    | method        |   seed |   macro_f1 |   rare3 |   bal_acc |   ece |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|---:|:--------------|-------:|-----------:|--------:|----------:|------:|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
|  0 | dhla_conf_dyn |     42 |       60.7 |   78.13 |     71.98 |     4 |       71.43 |     71.64 |      59.6 |    62.96 |     55.56 |    82.64 |        100 |

### Recall từng lớp (%), trung bình theo seed; lớp hiếm: akiec, vasc, df
| method        |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|:--------------|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
| dhla_conf_dyn |        71.4 |      71.6 |      59.6 |       63 |      55.6 |     82.6 |        100 |

### Câu mô tả (EN, dán thẳng vào báo cáo)
- **DH-LA (ours)**: Macro-F1 60.7%, Rare-3 recall 78.1% (on val, n=1 seed).

---

## [W3-2] Ablation: bỏ hardness weight (= Logit Adjustment thuần)
*Tuần 3 · Ablation · 25/11 · TV2 · 2026-11-27 03:38 · git `n/a`*

- Split lesion-level (seed split 42), metric trên **val** · ResNet-50 (timm, pretrained), AdamW lr 0.0001, wd 1e-2, cosine, bs 32, 15 epoch · runs 1/1

### Kết quả từng run (%, ECE×100)
|    | method    |   seed |   macro_f1 |   rare3 |   bal_acc |   ece |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|---:|:----------|-------:|-----------:|--------:|----------:|------:|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
|  0 | logit_adj |     42 |      61.12 |   74.17 |     70.51 |  2.04 |       63.27 |     71.64 |     58.28 |    59.26 |     55.56 |    85.55 |        100 |

### Recall từng lớp (%), trung bình theo seed; lớp hiếm: akiec, vasc, df
| method    |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|:----------|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
| logit_adj |        63.3 |      71.6 |      58.3 |     59.3 |      55.6 |     85.6 |        100 |

### Câu mô tả (EN, dán thẳng vào báo cáo)
- **LA**: Macro-F1 61.1%, Rare-3 recall 74.2% (on val, n=1 seed).

---

## [W3-3] Ablation: static vs dynamic weight
*Tuần 3 · Ablation · 26/11 · TV2 · 2026-11-27 03:38 · git `n/a`*

- Split lesion-level (seed split 42), metric trên **val** · ResNet-50 (timm, pretrained), AdamW lr 0.0001, wd 1e-2, cosine, bs 32, 15 epoch · runs 1/1

### Kết quả từng run (%, ECE×100)
|    | method           |   seed |   macro_f1 |   rare3 |   bal_acc |   ece |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|---:|:-----------------|-------:|-----------:|--------:|----------:|------:|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
|  0 | dhla_conf_static |     42 |      61.91 |   79.92 |     73.15 |  1.99 |       69.39 |     73.13 |     60.26 |    70.37 |     56.86 |    82.02 |        100 |

### Recall từng lớp (%), trung bình theo seed; lớp hiếm: akiec, vasc, df
| method           |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|:-----------------|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
| dhla_conf_static |        69.4 |      73.1 |      60.3 |     70.4 |      56.9 |       82 |        100 |

### Câu mô tả (EN, dán thẳng vào báo cáo)
- **DH-LA static**: Macro-F1 61.9%, Rare-3 recall 79.9% (on val, n=1 seed).

---

## [W3-4] Ablation: confidence vs loss-based hardness
*Tuần 3 · Ablation · 26/11 · TV2 · 2026-11-27 03:38 · git `n/a`*

- Split lesion-level (seed split 42), metric trên **val** · ResNet-50 (timm, pretrained), AdamW lr 0.0001, wd 1e-2, cosine, bs 32, 15 epoch · runs 1/1

### Kết quả từng run (%, ECE×100)
|    | method        |   seed |   macro_f1 |   rare3 |   bal_acc |   ece |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|---:|:--------------|-------:|-----------:|--------:|----------:|------:|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
|  0 | dhla_loss_dyn |     42 |      57.72 |   83.75 |     74.61 |  5.31 |       73.47 |     82.09 |     57.62 |    77.78 |     57.52 |     73.8 |        100 |

### Recall từng lớp (%), trung bình theo seed; lớp hiếm: akiec, vasc, df
| method        |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|:--------------|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
| dhla_loss_dyn |        73.5 |      82.1 |      57.6 |     77.8 |      57.5 |     73.8 |        100 |

### Câu mô tả (EN, dán thẳng vào báo cáo)
- **DH-LA loss-hard**: Macro-F1 57.7%, Rare-3 recall 83.7% (on val, n=1 seed).

---

## [W3-5] DH-LA vs tất cả baseline (Macro-F1 + mean recall 3 lớp hiếm)
*Tuần 3 · So sánh · 27/11 · TV2 · 2026-11-27 03:38 · git `n/a`*

- Split lesion-level (seed split 42), metric trên **val** · ResNet-50 (timm, pretrained), AdamW lr 0.0001, wd 1e-2, cosine, bs 32, 15 epoch · runs 6/6

### Kết quả từng run (%, ECE×100)
|    | method        |   seed |   macro_f1 |   rare3 |   bal_acc |   ece |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|---:|:--------------|-------:|-----------:|--------:|----------:|------:|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
|  0 | ce            |     42 |      58.32 |   42.99 |     58.2  |  5.25 |       48.98 |     73.13 |     62.25 |     0    |     49.67 |    93.35 |         80 |
|  1 | wce           |     42 |      68.23 |   82.33 |     73.92 |  4.04 |       81.63 |     70.15 |     51.66 |    70.37 |     66.01 |    82.64 |         95 |
|  2 | focal         |     42 |      63.47 |   54.79 |     61.55 |  6.59 |       63.27 |     67.16 |     58.28 |    11.11 |     46.41 |    94.59 |         90 |
|  3 | logit_adj     |     42 |      61.12 |   74.17 |     70.51 |  2.04 |       63.27 |     71.64 |     58.28 |    59.26 |     55.56 |    85.55 |        100 |
|  4 | ldam_drw      |     42 |      62.15 |   60.29 |     65.25 |  4.55 |       67.35 |     74.63 |     55.63 |    18.52 |     56.21 |    89.4  |         95 |
|  5 | dhla_conf_dyn |     42 |      60.7  |   78.13 |     71.98 |  4    |       71.43 |     71.64 |     59.6  |    62.96 |     55.56 |    82.64 |        100 |

### Recall từng lớp (%), trung bình theo seed; lớp hiếm: akiec, vasc, df
| method        |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|:--------------|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
| ce            |        49   |      73.1 |      62.3 |      0   |      49.7 |     93.3 |         80 |
| dhla_conf_dyn |        71.4 |      71.6 |      59.6 |     63   |      55.6 |     82.6 |        100 |
| focal         |        63.3 |      67.2 |      58.3 |     11.1 |      46.4 |     94.6 |         90 |
| ldam_drw      |        67.3 |      74.6 |      55.6 |     18.5 |      56.2 |     89.4 |         95 |
| logit_adj     |        63.3 |      71.6 |      58.3 |     59.3 |      55.6 |     85.6 |        100 |
| wce           |        81.6 |      70.1 |      51.7 |     70.4 |      66   |     82.6 |         95 |

### Câu mô tả (EN, dán thẳng vào báo cáo)
- **CE**: Macro-F1 58.3%, Rare-3 recall 43.0% (on val, n=1 seed).
- **Weighted CE**: Macro-F1 68.2%, Rare-3 recall 82.3% (on val, n=1 seed).
- **Focal (γ=2)**: Macro-F1 63.5%, Rare-3 recall 54.8% (on val, n=1 seed).
- **LA**: Macro-F1 61.1%, Rare-3 recall 74.2% (on val, n=1 seed).
- **LDAM-style DRW (linear)**: Macro-F1 62.1%, Rare-3 recall 60.3% (on val, n=1 seed).
- **DH-LA (ours)**: Macro-F1 60.7%, Rare-3 recall 78.1% (on val, n=1 seed).

---

## [W3-6] Quyết định giữ/sửa method (27/11/2026)

- **Quyết định:** Tiếp tục giữ DH-LA, chưa chốt Dynamic là cấu hình cuối
- **Lý do:** Trên validation seed 42, DH-LA confidence dynamic đạt Macro-F1 60.70% và Rare-3 Recall 78.13%. Phương pháp cải thiện Rare-3 Recall so với Logit Adjustment (74.17%), nhưng chưa vượt Weighted CE (Macro-F1 68.23%, Rare-3 82.33%). Ablation Static đạt Macro-F1 61.91% và Rare-3 Recall 79.92%, nhỉnh hơn Dynamic trên seed hiện tại. Tuy nhiên, mỗi biến thể mới có một seed nên chưa đủ bằng chứng để kết luận cấu hình nào ổn định và tốt hơn.
- **Việc tiếp theo:** Hoàn tất ablation Confidence vs Loss; chạy robustness với 3 seeds cho các phương pháp chính và 2 seeds cho ablation. So sánh mean ± std trên validation trước khi khóa phương pháp và đánh giá test.
- **Người quyết định:** TV2


---

## [W3-6] Bảng kết quả + quyết định giữ/sửa method
*Tuần 3 · Deliverable · 28–29/11 · TV2 · 2026-11-27 03:40 · git `n/a`*

- Split lesion-level (seed split 42), metric trên **val** · ResNet-50 (timm, pretrained), AdamW lr 0.0001, wd 1e-2, cosine, bs 32, 15 epoch · runs 8/8

### Kết quả từng run (%, ECE×100)
|    | method           |   seed |   macro_f1 |   rare3 |   bal_acc |   ece |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|---:|:-----------------|-------:|-----------:|--------:|----------:|------:|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
|  0 | ce               |     42 |      58.32 |   42.99 |     58.2  |  5.25 |       48.98 |     73.13 |     62.25 |     0    |     49.67 |    93.35 |         80 |
|  1 | wce              |     42 |      68.23 |   82.33 |     73.92 |  4.04 |       81.63 |     70.15 |     51.66 |    70.37 |     66.01 |    82.64 |         95 |
|  2 | focal            |     42 |      63.47 |   54.79 |     61.55 |  6.59 |       63.27 |     67.16 |     58.28 |    11.11 |     46.41 |    94.59 |         90 |
|  3 | logit_adj        |     42 |      61.12 |   74.17 |     70.51 |  2.04 |       63.27 |     71.64 |     58.28 |    59.26 |     55.56 |    85.55 |        100 |
|  4 | ldam_drw         |     42 |      62.15 |   60.29 |     65.25 |  4.55 |       67.35 |     74.63 |     55.63 |    18.52 |     56.21 |    89.4  |         95 |
|  5 | dhla_conf_dyn    |     42 |      60.7  |   78.13 |     71.98 |  4    |       71.43 |     71.64 |     59.6  |    62.96 |     55.56 |    82.64 |        100 |
|  6 | dhla_conf_static |     42 |      61.91 |   79.92 |     73.15 |  1.99 |       69.39 |     73.13 |     60.26 |    70.37 |     56.86 |    82.02 |        100 |
|  7 | dhla_loss_dyn    |     42 |      57.72 |   83.75 |     74.61 |  5.31 |       73.47 |     82.09 |     57.62 |    77.78 |     57.52 |    73.8  |        100 |

### Recall từng lớp (%), trung bình theo seed; lớp hiếm: akiec, vasc, df
| method           |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|:-----------------|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
| ce               |        49   |      73.1 |      62.3 |      0   |      49.7 |     93.3 |         80 |
| dhla_conf_dyn    |        71.4 |      71.6 |      59.6 |     63   |      55.6 |     82.6 |        100 |
| dhla_conf_static |        69.4 |      73.1 |      60.3 |     70.4 |      56.9 |     82   |        100 |
| dhla_loss_dyn    |        73.5 |      82.1 |      57.6 |     77.8 |      57.5 |     73.8 |        100 |
| focal            |        63.3 |      67.2 |      58.3 |     11.1 |      46.4 |     94.6 |         90 |
| ldam_drw         |        67.3 |      74.6 |      55.6 |     18.5 |      56.2 |     89.4 |         95 |
| logit_adj        |        63.3 |      71.6 |      58.3 |     59.3 |      55.6 |     85.6 |        100 |
| wce              |        81.6 |      70.1 |      51.7 |     70.4 |      66   |     82.6 |         95 |

### Câu mô tả (EN, dán thẳng vào báo cáo)
- **CE**: Macro-F1 58.3%, Rare-3 recall 43.0% (on val, n=1 seed).
- **Weighted CE**: Macro-F1 68.2%, Rare-3 recall 82.3% (on val, n=1 seed).
- **Focal (γ=2)**: Macro-F1 63.5%, Rare-3 recall 54.8% (on val, n=1 seed).
- **LA**: Macro-F1 61.1%, Rare-3 recall 74.2% (on val, n=1 seed).
- **LDAM-style DRW (linear)**: Macro-F1 62.1%, Rare-3 recall 60.3% (on val, n=1 seed).
- **DH-LA (ours)**: Macro-F1 60.7%, Rare-3 recall 78.1% (on val, n=1 seed).
- **DH-LA static**: Macro-F1 61.9%, Rare-3 recall 79.9% (on val, n=1 seed).
- **DH-LA loss-hard**: Macro-F1 57.7%, Rare-3 recall 83.7% (on val, n=1 seed).

---

## [W2-1] Implement + train Class-weighted CE
*Tuần 2 · Baseline · 17/11 · TV2 · 2026-11-27 03:40 · git `n/a`*

- Split lesion-level (seed split 42), metric trên **val** · ResNet-50 (timm, pretrained), AdamW lr 0.0001, wd 1e-2, cosine, bs 32, 15 epoch · runs 1/1

### Kết quả từng run (%, ECE×100)
|    | method   |   seed |   macro_f1 |   rare3 |   bal_acc |   ece |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|---:|:---------|-------:|-----------:|--------:|----------:|------:|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
|  0 | wce      |     42 |      68.23 |   82.33 |     73.92 |  4.04 |       81.63 |     70.15 |     51.66 |    70.37 |     66.01 |    82.64 |         95 |

### Recall từng lớp (%), trung bình theo seed; lớp hiếm: akiec, vasc, df
| method   |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|:---------|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
| wce      |        81.6 |      70.1 |      51.7 |     70.4 |        66 |     82.6 |         95 |

### Câu mô tả (EN, dán thẳng vào báo cáo)
- **Weighted CE**: Macro-F1 68.2%, Rare-3 recall 82.3% (on val, n=1 seed).

---

## [W2-2] Implement + train Focal Loss
*Tuần 2 · Baseline · 17/11 · TV2 · 2026-11-27 03:40 · git `n/a`*

- Split lesion-level (seed split 42), metric trên **val** · ResNet-50 (timm, pretrained), AdamW lr 0.0001, wd 1e-2, cosine, bs 32, 15 epoch · runs 1/1

### Kết quả từng run (%, ECE×100)
|    | method   |   seed |   macro_f1 |   rare3 |   bal_acc |   ece |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|---:|:---------|-------:|-----------:|--------:|----------:|------:|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
|  0 | focal    |     42 |      63.47 |   54.79 |     61.55 |  6.59 |       63.27 |     67.16 |     58.28 |    11.11 |     46.41 |    94.59 |         90 |

### Recall từng lớp (%), trung bình theo seed; lớp hiếm: akiec, vasc, df
| method   |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|:---------|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
| focal    |        63.3 |      67.2 |      58.3 |     11.1 |      46.4 |     94.6 |         90 |

### Câu mô tả (EN, dán thẳng vào báo cáo)
- **Focal (γ=2)**: Macro-F1 63.5%, Rare-3 recall 54.8% (on val, n=1 seed).

---

## [W2-3] Implement + train Logit Adjustment
*Tuần 2 · Baseline · 18/11 · TV2 · 2026-11-27 03:40 · git `n/a`*

- Split lesion-level (seed split 42), metric trên **val** · ResNet-50 (timm, pretrained), AdamW lr 0.0001, wd 1e-2, cosine, bs 32, 15 epoch · runs 1/1

### Kết quả từng run (%, ECE×100)
|    | method    |   seed |   macro_f1 |   rare3 |   bal_acc |   ece |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|---:|:----------|-------:|-----------:|--------:|----------:|------:|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
|  0 | logit_adj |     42 |      61.12 |   74.17 |     70.51 |  2.04 |       63.27 |     71.64 |     58.28 |    59.26 |     55.56 |    85.55 |        100 |

### Recall từng lớp (%), trung bình theo seed; lớp hiếm: akiec, vasc, df
| method    |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|:----------|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
| logit_adj |        63.3 |      71.6 |      58.3 |     59.3 |      55.6 |     85.6 |        100 |

### Câu mô tả (EN, dán thẳng vào báo cáo)
- **LA**: Macro-F1 61.1%, Rare-3 recall 74.2% (on val, n=1 seed).

---

## [W2-4] Implement + train LDAM-style DRW (linear head, s=1)
*Tuần 2 · Baseline · 19/11 · TV2 · 2026-11-27 03:40 · git `n/a`*

- Split lesion-level (seed split 42), metric trên **val** · ResNet-50 (timm, pretrained), AdamW lr 0.0001, wd 1e-2, cosine, bs 32, 15 epoch · runs 1/1

### Kết quả từng run (%, ECE×100)
|    | method   |   seed |   macro_f1 |   rare3 |   bal_acc |   ece |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|---:|:---------|-------:|-----------:|--------:|----------:|------:|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
|  0 | ldam_drw |     42 |      62.15 |   60.29 |     65.25 |  4.55 |       67.35 |     74.63 |     55.63 |    18.52 |     56.21 |     89.4 |         95 |

### Recall từng lớp (%), trung bình theo seed; lớp hiếm: akiec, vasc, df
| method   |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|:---------|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
| ldam_drw |        67.3 |      74.6 |      55.6 |     18.5 |      56.2 |     89.4 |         95 |

### Câu mô tả (EN, dán thẳng vào báo cáo)
- **LDAM-style DRW (linear)**: Macro-F1 62.1%, Rare-3 recall 60.3% (on val, n=1 seed).

---

## [W2-5] Tính Macro-F1 + Per-class Recall (df, vasc, akiec)
*Tuần 2 · Metric · 20/11 · TV2 · 2026-11-27 03:40 · git `n/a`*

- Split lesion-level (seed split 42), metric trên **val** · ResNet-50 (timm, pretrained), AdamW lr 0.0001, wd 1e-2, cosine, bs 32, 15 epoch · runs 5/5

### Kết quả từng run (%, ECE×100)
|    | method    |   seed |   macro_f1 |   rare3 |   bal_acc |   ece |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|---:|:----------|-------:|-----------:|--------:|----------:|------:|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
|  0 | ce        |     42 |      58.32 |   42.99 |     58.2  |  5.25 |       48.98 |     73.13 |     62.25 |     0    |     49.67 |    93.35 |         80 |
|  1 | wce       |     42 |      68.23 |   82.33 |     73.92 |  4.04 |       81.63 |     70.15 |     51.66 |    70.37 |     66.01 |    82.64 |         95 |
|  2 | focal     |     42 |      63.47 |   54.79 |     61.55 |  6.59 |       63.27 |     67.16 |     58.28 |    11.11 |     46.41 |    94.59 |         90 |
|  3 | logit_adj |     42 |      61.12 |   74.17 |     70.51 |  2.04 |       63.27 |     71.64 |     58.28 |    59.26 |     55.56 |    85.55 |        100 |
|  4 | ldam_drw  |     42 |      62.15 |   60.29 |     65.25 |  4.55 |       67.35 |     74.63 |     55.63 |    18.52 |     56.21 |    89.4  |         95 |

### Recall từng lớp (%), trung bình theo seed; lớp hiếm: akiec, vasc, df
| method    |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|:----------|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
| ce        |        49   |      73.1 |      62.3 |      0   |      49.7 |     93.3 |         80 |
| focal     |        63.3 |      67.2 |      58.3 |     11.1 |      46.4 |     94.6 |         90 |
| ldam_drw  |        67.3 |      74.6 |      55.6 |     18.5 |      56.2 |     89.4 |         95 |
| logit_adj |        63.3 |      71.6 |      58.3 |     59.3 |      55.6 |     85.6 |        100 |
| wce       |        81.6 |      70.1 |      51.7 |     70.4 |      66   |     82.6 |         95 |

### Câu mô tả (EN, dán thẳng vào báo cáo)
- **CE**: Macro-F1 58.3%, Rare-3 recall 43.0% (on val, n=1 seed).
- **Weighted CE**: Macro-F1 68.2%, Rare-3 recall 82.3% (on val, n=1 seed).
- **Focal (γ=2)**: Macro-F1 63.5%, Rare-3 recall 54.8% (on val, n=1 seed).
- **LA**: Macro-F1 61.1%, Rare-3 recall 74.2% (on val, n=1 seed).
- **LDAM-style DRW (linear)**: Macro-F1 62.1%, Rare-3 recall 60.3% (on val, n=1 seed).

---

## [W2-6] Bảng so sánh baseline dưới lesion split
*Tuần 2 · Deliverable · 21–22/11 · TV2 · 2026-11-27 03:40 · git `n/a`*

- Split lesion-level (seed split 42), metric trên **val** · ResNet-50 (timm, pretrained), AdamW lr 0.0001, wd 1e-2, cosine, bs 32, 15 epoch · runs 10/10

### Kết quả từng run (%, ECE×100)
|    | method    |   seed |   macro_f1 |   rare3 |   bal_acc |   ece |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|---:|:----------|-------:|-----------:|--------:|----------:|------:|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
|  0 | ce        |     42 |      58.32 |   42.99 |     58.2  |  5.25 |       48.98 |     73.13 |     62.25 |     0    |     49.67 |    93.35 |         80 |
|  1 | ce        |     43 |      59.95 |   46.7  |     58.09 |  5.4  |       55.1  |     71.64 |     52.98 |     0    |     46.41 |    95.53 |         85 |
|  2 | wce       |     42 |      68.23 |   82.33 |     73.92 |  4.04 |       81.63 |     70.15 |     51.66 |    70.37 |     66.01 |    82.64 |         95 |
|  3 | wce       |     43 |      67.13 |   78.5  |     73.64 |  2.58 |       77.55 |     77.61 |     58.94 |    62.96 |     63.4  |    80.04 |         95 |
|  4 | focal     |     42 |      63.47 |   54.79 |     61.55 |  6.59 |       63.27 |     67.16 |     58.28 |    11.11 |     46.41 |    94.59 |         90 |
|  5 | focal     |     43 |      64.42 |   58.37 |     62.42 |  6.01 |       65.31 |     76.12 |     54.3  |    14.81 |     36.6  |    94.8  |         95 |
|  6 | logit_adj |     42 |      61.12 |   74.17 |     70.51 |  2.04 |       63.27 |     71.64 |     58.28 |    59.26 |     55.56 |    85.55 |        100 |
|  7 | logit_adj |     43 |      64.03 |   72.08 |     71.82 |  2.48 |       69.39 |     85.07 |     56.95 |    51.85 |     58.17 |    86.28 |         95 |
|  8 | ldam_drw  |     42 |      62.15 |   60.29 |     65.25 |  4.55 |       67.35 |     74.63 |     55.63 |    18.52 |     56.21 |    89.4  |         95 |
|  9 | ldam_drw  |     43 |      63.21 |   60.16 |     65.43 |  4.1  |       63.27 |     71.64 |     59.6  |    22.22 |     56.86 |    89.4  |         95 |

### Mean ± std theo seed
|                         | macro_f1     | rare3        | bal_acc      | ece         |
|:------------------------|:-------------|:-------------|:-------------|:------------|
| CE                      | 59.13 ± 1.15 | 44.85 ± 2.62 | 58.15 ± 0.07 | 5.32 ± 0.11 |
| Weighted CE             | 67.68 ± 0.77 | 80.42 ± 2.71 | 73.78 ± 0.20 | 3.31 ± 1.03 |
| Focal (γ=2)             | 63.95 ± 0.67 | 56.58 ± 2.53 | 61.98 ± 0.62 | 6.30 ± 0.40 |
| LA                      | 62.58 ± 2.06 | 73.13 ± 1.48 | 71.16 ± 0.93 | 2.26 ± 0.31 |
| LDAM-style DRW (linear) | 62.68 ± 0.75 | 60.23 ± 0.09 | 65.34 ± 0.13 | 4.33 ± 0.32 |

### Recall từng lớp (%), trung bình theo seed; lớp hiếm: akiec, vasc, df
| method    |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|:----------|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
| ce        |        52   |      72.4 |      57.6 |      0   |      48   |     94.4 |       82.5 |
| focal     |        64.3 |      71.6 |      56.3 |     13   |      41.5 |     94.7 |       92.5 |
| ldam_drw  |        65.3 |      73.1 |      57.6 |     20.4 |      56.5 |     89.4 |       95   |
| logit_adj |        66.3 |      78.4 |      57.6 |     55.6 |      56.9 |     85.9 |       97.5 |
| wce       |        79.6 |      73.9 |      55.3 |     66.7 |      64.7 |     81.3 |       95   |

### Câu mô tả (EN, dán thẳng vào báo cáo)
- **CE**: Macro-F1 59.1%, Rare-3 recall 44.8% (on val, n=2 seeds).
- **Weighted CE**: Macro-F1 67.7%, Rare-3 recall 80.4% (on val, n=2 seeds).
- **Focal (γ=2)**: Macro-F1 63.9%, Rare-3 recall 56.6% (on val, n=2 seeds).
- **LA**: Macro-F1 62.6%, Rare-3 recall 73.1% (on val, n=2 seeds).
- **LDAM-style DRW (linear)**: Macro-F1 62.7%, Rare-3 recall 60.2% (on val, n=2 seeds).

---

## [W3-1] Implement DH-LA (Logit Adj + hardness weight động)
*Tuần 3 · Method · 24/11 · TV2 · 2026-11-27 03:40 · git `n/a`*

- Split lesion-level (seed split 42), metric trên **val** · ResNet-50 (timm, pretrained), AdamW lr 0.0001, wd 1e-2, cosine, bs 32, 15 epoch · runs 1/1

### Kết quả từng run (%, ECE×100)
|    | method        |   seed |   macro_f1 |   rare3 |   bal_acc |   ece |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|---:|:--------------|-------:|-----------:|--------:|----------:|------:|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
|  0 | dhla_conf_dyn |     42 |       60.7 |   78.13 |     71.98 |     4 |       71.43 |     71.64 |      59.6 |    62.96 |     55.56 |    82.64 |        100 |

### Recall từng lớp (%), trung bình theo seed; lớp hiếm: akiec, vasc, df
| method        |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|:--------------|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
| dhla_conf_dyn |        71.4 |      71.6 |      59.6 |       63 |      55.6 |     82.6 |        100 |

### Câu mô tả (EN, dán thẳng vào báo cáo)
- **DH-LA (ours)**: Macro-F1 60.7%, Rare-3 recall 78.1% (on val, n=1 seed).

---

## [W3-2] Ablation: bỏ hardness weight (= Logit Adjustment thuần)
*Tuần 3 · Ablation · 25/11 · TV2 · 2026-11-27 03:40 · git `n/a`*

- Split lesion-level (seed split 42), metric trên **val** · ResNet-50 (timm, pretrained), AdamW lr 0.0001, wd 1e-2, cosine, bs 32, 15 epoch · runs 1/1

### Kết quả từng run (%, ECE×100)
|    | method    |   seed |   macro_f1 |   rare3 |   bal_acc |   ece |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|---:|:----------|-------:|-----------:|--------:|----------:|------:|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
|  0 | logit_adj |     42 |      61.12 |   74.17 |     70.51 |  2.04 |       63.27 |     71.64 |     58.28 |    59.26 |     55.56 |    85.55 |        100 |

### Recall từng lớp (%), trung bình theo seed; lớp hiếm: akiec, vasc, df
| method    |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|:----------|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
| logit_adj |        63.3 |      71.6 |      58.3 |     59.3 |      55.6 |     85.6 |        100 |

### Câu mô tả (EN, dán thẳng vào báo cáo)
- **LA**: Macro-F1 61.1%, Rare-3 recall 74.2% (on val, n=1 seed).

---

## [W3-3] Ablation: static vs dynamic weight
*Tuần 3 · Ablation · 26/11 · TV2 · 2026-11-27 03:40 · git `n/a`*

- Split lesion-level (seed split 42), metric trên **val** · ResNet-50 (timm, pretrained), AdamW lr 0.0001, wd 1e-2, cosine, bs 32, 15 epoch · runs 1/1

### Kết quả từng run (%, ECE×100)
|    | method           |   seed |   macro_f1 |   rare3 |   bal_acc |   ece |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|---:|:-----------------|-------:|-----------:|--------:|----------:|------:|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
|  0 | dhla_conf_static |     42 |      61.91 |   79.92 |     73.15 |  1.99 |       69.39 |     73.13 |     60.26 |    70.37 |     56.86 |    82.02 |        100 |

### Recall từng lớp (%), trung bình theo seed; lớp hiếm: akiec, vasc, df
| method           |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|:-----------------|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
| dhla_conf_static |        69.4 |      73.1 |      60.3 |     70.4 |      56.9 |       82 |        100 |

### Câu mô tả (EN, dán thẳng vào báo cáo)
- **DH-LA static**: Macro-F1 61.9%, Rare-3 recall 79.9% (on val, n=1 seed).

---

## [W3-4] Ablation: confidence vs loss-based hardness
*Tuần 3 · Ablation · 26/11 · TV2 · 2026-11-27 03:40 · git `n/a`*

- Split lesion-level (seed split 42), metric trên **val** · ResNet-50 (timm, pretrained), AdamW lr 0.0001, wd 1e-2, cosine, bs 32, 15 epoch · runs 1/1

### Kết quả từng run (%, ECE×100)
|    | method        |   seed |   macro_f1 |   rare3 |   bal_acc |   ece |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|---:|:--------------|-------:|-----------:|--------:|----------:|------:|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
|  0 | dhla_loss_dyn |     42 |      57.72 |   83.75 |     74.61 |  5.31 |       73.47 |     82.09 |     57.62 |    77.78 |     57.52 |     73.8 |        100 |

### Recall từng lớp (%), trung bình theo seed; lớp hiếm: akiec, vasc, df
| method        |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|:--------------|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
| dhla_loss_dyn |        73.5 |      82.1 |      57.6 |     77.8 |      57.5 |     73.8 |        100 |

### Câu mô tả (EN, dán thẳng vào báo cáo)
- **DH-LA loss-hard**: Macro-F1 57.7%, Rare-3 recall 83.7% (on val, n=1 seed).

---

## [W3-5] DH-LA vs tất cả baseline (Macro-F1 + mean recall 3 lớp hiếm)
*Tuần 3 · So sánh · 27/11 · TV2 · 2026-11-27 03:40 · git `n/a`*

- Split lesion-level (seed split 42), metric trên **val** · ResNet-50 (timm, pretrained), AdamW lr 0.0001, wd 1e-2, cosine, bs 32, 15 epoch · runs 6/6

### Kết quả từng run (%, ECE×100)
|    | method        |   seed |   macro_f1 |   rare3 |   bal_acc |   ece |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|---:|:--------------|-------:|-----------:|--------:|----------:|------:|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
|  0 | ce            |     42 |      58.32 |   42.99 |     58.2  |  5.25 |       48.98 |     73.13 |     62.25 |     0    |     49.67 |    93.35 |         80 |
|  1 | wce           |     42 |      68.23 |   82.33 |     73.92 |  4.04 |       81.63 |     70.15 |     51.66 |    70.37 |     66.01 |    82.64 |         95 |
|  2 | focal         |     42 |      63.47 |   54.79 |     61.55 |  6.59 |       63.27 |     67.16 |     58.28 |    11.11 |     46.41 |    94.59 |         90 |
|  3 | logit_adj     |     42 |      61.12 |   74.17 |     70.51 |  2.04 |       63.27 |     71.64 |     58.28 |    59.26 |     55.56 |    85.55 |        100 |
|  4 | ldam_drw      |     42 |      62.15 |   60.29 |     65.25 |  4.55 |       67.35 |     74.63 |     55.63 |    18.52 |     56.21 |    89.4  |         95 |
|  5 | dhla_conf_dyn |     42 |      60.7  |   78.13 |     71.98 |  4    |       71.43 |     71.64 |     59.6  |    62.96 |     55.56 |    82.64 |        100 |

### Recall từng lớp (%), trung bình theo seed; lớp hiếm: akiec, vasc, df
| method        |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|:--------------|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
| ce            |        49   |      73.1 |      62.3 |      0   |      49.7 |     93.3 |         80 |
| dhla_conf_dyn |        71.4 |      71.6 |      59.6 |     63   |      55.6 |     82.6 |        100 |
| focal         |        63.3 |      67.2 |      58.3 |     11.1 |      46.4 |     94.6 |         90 |
| ldam_drw      |        67.3 |      74.6 |      55.6 |     18.5 |      56.2 |     89.4 |         95 |
| logit_adj     |        63.3 |      71.6 |      58.3 |     59.3 |      55.6 |     85.6 |        100 |
| wce           |        81.6 |      70.1 |      51.7 |     70.4 |      66   |     82.6 |         95 |

### Câu mô tả (EN, dán thẳng vào báo cáo)
- **CE**: Macro-F1 58.3%, Rare-3 recall 43.0% (on val, n=1 seed).
- **Weighted CE**: Macro-F1 68.2%, Rare-3 recall 82.3% (on val, n=1 seed).
- **Focal (γ=2)**: Macro-F1 63.5%, Rare-3 recall 54.8% (on val, n=1 seed).
- **LA**: Macro-F1 61.1%, Rare-3 recall 74.2% (on val, n=1 seed).
- **LDAM-style DRW (linear)**: Macro-F1 62.1%, Rare-3 recall 60.3% (on val, n=1 seed).
- **DH-LA (ours)**: Macro-F1 60.7%, Rare-3 recall 78.1% (on val, n=1 seed).

---

## [W3-6] Quyết định giữ/sửa method (27/11/2026)

- **Quyết định:** Tiếp tục giữ DH-LA, chưa chốt Dynamic là cấu hình cuối
- **Lý do:** Trên validation seed 42, DH-LA confidence dynamic đạt Macro-F1 60.70% và Rare-3 Recall 78.13%. Phương pháp cải thiện Rare-3 Recall so với Logit Adjustment (74.17%), nhưng chưa vượt Weighted CE (Macro-F1 68.23%, Rare-3 82.33%). Ablation Static đạt Macro-F1 61.91% và Rare-3 Recall 79.92%, nhỉnh hơn Dynamic trên seed hiện tại. Tuy nhiên, mỗi biến thể mới có một seed nên chưa đủ bằng chứng để kết luận cấu hình nào ổn định và tốt hơn.
- **Việc tiếp theo:** Hoàn tất ablation Confidence vs Loss; chạy robustness với 3 seeds cho các phương pháp chính và 2 seeds cho ablation. So sánh mean ± std trên validation trước khi khóa phương pháp và đánh giá test.
- **Người quyết định:** TV2


---

## [W3-6] Bảng kết quả + quyết định giữ/sửa method
*Tuần 3 · Deliverable · 28–29/11 · TV2 · 2026-11-27 03:40 · git `n/a`*

- Split lesion-level (seed split 42), metric trên **val** · ResNet-50 (timm, pretrained), AdamW lr 0.0001, wd 1e-2, cosine, bs 32, 15 epoch · runs 8/8

### Kết quả từng run (%, ECE×100)
|    | method           |   seed |   macro_f1 |   rare3 |   bal_acc |   ece |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|---:|:-----------------|-------:|-----------:|--------:|----------:|------:|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
|  0 | ce               |     42 |      58.32 |   42.99 |     58.2  |  5.25 |       48.98 |     73.13 |     62.25 |     0    |     49.67 |    93.35 |         80 |
|  1 | wce              |     42 |      68.23 |   82.33 |     73.92 |  4.04 |       81.63 |     70.15 |     51.66 |    70.37 |     66.01 |    82.64 |         95 |
|  2 | focal            |     42 |      63.47 |   54.79 |     61.55 |  6.59 |       63.27 |     67.16 |     58.28 |    11.11 |     46.41 |    94.59 |         90 |
|  3 | logit_adj        |     42 |      61.12 |   74.17 |     70.51 |  2.04 |       63.27 |     71.64 |     58.28 |    59.26 |     55.56 |    85.55 |        100 |
|  4 | ldam_drw         |     42 |      62.15 |   60.29 |     65.25 |  4.55 |       67.35 |     74.63 |     55.63 |    18.52 |     56.21 |    89.4  |         95 |
|  5 | dhla_conf_dyn    |     42 |      60.7  |   78.13 |     71.98 |  4    |       71.43 |     71.64 |     59.6  |    62.96 |     55.56 |    82.64 |        100 |
|  6 | dhla_conf_static |     42 |      61.91 |   79.92 |     73.15 |  1.99 |       69.39 |     73.13 |     60.26 |    70.37 |     56.86 |    82.02 |        100 |
|  7 | dhla_loss_dyn    |     42 |      57.72 |   83.75 |     74.61 |  5.31 |       73.47 |     82.09 |     57.62 |    77.78 |     57.52 |    73.8  |        100 |

### Recall từng lớp (%), trung bình theo seed; lớp hiếm: akiec, vasc, df
| method           |   rec_akiec |   rec_bcc |   rec_bkl |   rec_df |   rec_mel |   rec_nv |   rec_vasc |
|:-----------------|------------:|----------:|----------:|---------:|----------:|---------:|-----------:|
| ce               |        49   |      73.1 |      62.3 |      0   |      49.7 |     93.3 |         80 |
| dhla_conf_dyn    |        71.4 |      71.6 |      59.6 |     63   |      55.6 |     82.6 |        100 |
| dhla_conf_static |        69.4 |      73.1 |      60.3 |     70.4 |      56.9 |     82   |        100 |
| dhla_loss_dyn    |        73.5 |      82.1 |      57.6 |     77.8 |      57.5 |     73.8 |        100 |
| focal            |        63.3 |      67.2 |      58.3 |     11.1 |      46.4 |     94.6 |         90 |
| ldam_drw         |        67.3 |      74.6 |      55.6 |     18.5 |      56.2 |     89.4 |         95 |
| logit_adj        |        63.3 |      71.6 |      58.3 |     59.3 |      55.6 |     85.6 |        100 |
| wce              |        81.6 |      70.1 |      51.7 |     70.4 |      66   |     82.6 |         95 |

### Câu mô tả (EN, dán thẳng vào báo cáo)
- **CE**: Macro-F1 58.3%, Rare-3 recall 43.0% (on val, n=1 seed).
- **Weighted CE**: Macro-F1 68.2%, Rare-3 recall 82.3% (on val, n=1 seed).
- **Focal (γ=2)**: Macro-F1 63.5%, Rare-3 recall 54.8% (on val, n=1 seed).
- **LA**: Macro-F1 61.1%, Rare-3 recall 74.2% (on val, n=1 seed).
- **LDAM-style DRW (linear)**: Macro-F1 62.1%, Rare-3 recall 60.3% (on val, n=1 seed).
- **DH-LA (ours)**: Macro-F1 60.7%, Rare-3 recall 78.1% (on val, n=1 seed).
- **DH-LA static**: Macro-F1 61.9%, Rare-3 recall 79.9% (on val, n=1 seed).
- **DH-LA loss-hard**: Macro-F1 57.7%, Rare-3 recall 83.7% (on val, n=1 seed).