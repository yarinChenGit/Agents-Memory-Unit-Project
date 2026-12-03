# Generated tables (python -m hybrid_memory.make_tables)

## Tuned settings

| dataset / setting | n_pop | pop_k | group_norm | gains entity / concept / population | theta | BM25 k1, b | RRF weight of SNN |
|---|---|---|---|---|---|---|---|
| limit_small / limit | 16384 | 512 | False | 0.01 / 0.0 / 1.0 | 0.3 | 0.9, 0.4 | 2.0 |
| locomo / per_conversation | 16384 | 1024 | True | 0.0 / 0.0 / 1.0 | 0.3 | 0.9, 0.4 | 1.0 |
| locomo / pooled | 32768 | 1024 | True | 0.25 / 0.15 / 1.0 | 0.01 | 0.9, 0.4 | 0.5 |
| limit / limit | 65536 | 1024 | False | 0.01 / 0.0 / 1.0 | 0.3 | 1.2, 0.75 | 2.0 |

## limit_small

**limit_small / limit, REPORT questions** (800 questions; mean ± std over SNN seeds where the method is random)

| method | recall@2 | recall@10 | recall@100 | recall@2 + rerank | recall@10 + rerank | recall@100 + rerank |
|---|---|---|---|---|---|---|
| BM25 | 0.991 | 1.000 | 1.000 | 0.981 | 1.000 | 1.000 |
| dense | 0.166 | 0.487 | 1.000 | 0.981 | 1.000 | 1.000 |
| BM25 + dense (RRF) | 0.477 | 0.899 | 1.000 | 0.981 | 1.000 | 1.000 |
| **BM25 + dense + SNN (RRF), proposed** | 0.993 ± 0.000 | 0.999 ± 0.000 | 1.000 ± 0.000 | 0.981 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| SNN all groups | 0.999 ± 0.000 | 0.999 ± 0.000 | 1.000 ± 0.000 | 0.996 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| SNN population only (capacity test) | 0.145 ± 0.004 | 0.432 ± 0.003 | 1.000 ± 0.000 | 0.981 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| SNN population + concept | 0.100 ± 0.005 | 0.346 ± 0.007 | 0.911 ± 0.004 | 0.897 ± 0.006 | 0.911 ± 0.004 | 0.911 ± 0.004 |
| SNN entity only (keyword-like) | 0.999 ± 0.000 | 0.999 ± 0.000 | 0.999 ± 0.000 | 0.986 ± 0.000 | 0.999 ± 0.000 | 0.999 ± 0.000 |
| SNN entity + word | 0.999 ± 0.000 | 0.999 ± 0.000 | 0.999 ± 0.000 | 0.986 ± 0.000 | 0.999 ± 0.000 | 0.999 ± 0.000 |

**limit_small / limit, tuning questions (for comparison)** (200 questions; mean ± std over SNN seeds where the method is random)

| method | recall@2 | recall@10 | recall@100 | recall@2 + rerank | recall@10 + rerank | recall@100 + rerank |
|---|---|---|---|---|---|---|
| BM25 | 0.988 | 1.000 | 1.000 | 0.968 | 1.000 | 1.000 |
| dense | 0.172 | 0.492 | 1.000 | 0.968 | 1.000 | 1.000 |
| BM25 + dense (RRF) | 0.482 | 0.890 | 1.000 | 0.968 | 1.000 | 1.000 |
| **BM25 + dense + SNN (RRF), proposed** | 0.995 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.967 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| SNN all groups | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.995 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| SNN population only (capacity test) | 0.154 ± 0.012 | 0.432 ± 0.022 | 1.000 ± 0.000 | 0.967 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| SNN population + concept | 0.109 ± 0.006 | 0.352 ± 0.010 | 0.910 ± 0.000 | 0.881 ± 0.001 | 0.910 ± 0.000 | 0.910 ± 0.000 |
| SNN entity only (keyword-like) | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.990 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| SNN entity + word | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.990 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |

### Paired tests (report questions)

| setting | A | B | metric | A | B | A − B | 95% interval | p |
|---|---|---|---|---|---|---|---|---|
| limit | BM25 + dense + SNN (RRF) + rerank | BM25 + dense (RRF) + rerank | recall@2 | 0.981 | 0.981 | +0.000 | [+0.000, +0.000] | 1.000 |
| limit | BM25 + dense + SNN (RRF) + rerank | BM25 + dense (RRF) + rerank | recall@10 | 1.000 | 1.000 | +0.000 | [+0.000, +0.000] | 1.000 |
| limit | BM25 + dense + SNN (RRF) + rerank | BM25 + dense (RRF) + rerank | recall@100 | 1.000 | 1.000 | +0.000 | [+0.000, +0.000] | 1.000 |
| limit | BM25 + dense + SNN (RRF) | BM25 + dense (RRF) | recall@2 | 0.993 | 0.477 | +0.516 | [+0.494, +0.539] | 0.000 |
| limit | BM25 + dense + SNN (RRF) | BM25 + dense (RRF) | recall@10 | 0.999 | 0.899 | +0.100 | [+0.085, +0.116] | 0.000 |
| limit | BM25 + dense + SNN (RRF) | BM25 + dense (RRF) | recall@100 | 1.000 | 1.000 | +0.000 | [+0.000, +0.000] | 1.000 |
| limit | SNN population only | dense | recall@2 | 0.145 | 0.166 | -0.020 | [-0.035, -0.006] | 0.007 |
| limit | SNN population only | dense | recall@10 | 0.432 | 0.487 | -0.055 | [-0.074, -0.036] | 0.000 |
| limit | SNN population only | dense | recall@100 | 1.000 | 1.000 | +0.000 | [+0.000, +0.000] | 1.000 |
| limit | SNN population only + rerank | dense + rerank | recall@2 | 0.981 | 0.981 | +0.000 | [+0.000, +0.000] | 1.000 |
| limit | SNN population only + rerank | dense + rerank | recall@10 | 1.000 | 1.000 | +0.000 | [+0.000, +0.000] | 1.000 |
| limit | SNN population only + rerank | dense + rerank | recall@100 | 1.000 | 1.000 | +0.000 | [+0.000, +0.000] | 1.000 |
| limit | SNN all groups | dense | recall@2 | 0.999 | 0.166 | +0.833 | [+0.814, +0.851] | 0.000 |
| limit | SNN all groups | dense | recall@10 | 0.999 | 0.487 | +0.512 | [+0.488, +0.537] | 0.000 |
| limit | SNN all groups | dense | recall@100 | 1.000 | 1.000 | +0.000 | [+0.000, +0.000] | 1.000 |

### Learning: limit_small_learning_untuned_wg1_eta0.5.json

Feedback half A = 400 questions, test half B = 400; 3 seeds; values are means over seeds, before → after one feedback pass over A.

| reward | half | method | recall@2 | recall@10 | recall@100 |
|---|---|---|---|---|---|
| reranker | A | SNN all groups | 0.998 → 0.905 | 0.998 → 0.943 | 1.000 → 0.943 |
| reranker | A | system (fused, before rerank) | 0.993 → 0.899 | 0.998 → 0.986 | 1.000 → 1.000 |
| reranker | A | system + rerank | 0.984 → 0.984 | 1.000 → 1.000 | 1.000 → 1.000 |
| reranker | B | SNN all groups | 1.000 → 0.802 | 1.000 → 0.816 | 1.000 → 0.816 |
| reranker | B | system (fused, before rerank) | 0.994 → 0.809 | 1.000 → 0.959 | 1.000 → 1.000 |
| reranker | B | system + rerank | 0.978 → 0.978 | 1.000 → 1.000 | 1.000 → 1.000 |
| reranker | A reworded ('which') | SNN all groups | 0.998 → 0.905 | 0.998 → 0.943 | 1.000 → 0.943 |
| reranker | A reworded ('which') | system (fused, before rerank) | 0.993 → 0.925 | 0.999 → 1.000 | 1.000 → 1.000 |
| reranker | A reworded ('fond') | SNN all groups | 0.998 → 0.905 | 0.998 → 0.943 | 1.000 → 0.943 |
| reranker | A reworded ('fond') | system (fused, before rerank) | 0.994 → 0.923 | 0.999 → 1.000 | 1.000 → 1.000 |
| oracle (gold labels, upper bound) | A | SNN all groups | 0.998 → 0.953 | 0.998 → 0.991 | 1.000 → 0.991 |
| oracle (gold labels, upper bound) | A | system (fused, before rerank) | 0.993 → 0.959 | 0.998 → 1.000 | 1.000 → 1.000 |
| oracle (gold labels, upper bound) | A | system + rerank | 0.984 → 0.984 | 1.000 → 1.000 | 1.000 → 1.000 |
| oracle (gold labels, upper bound) | B | SNN all groups | 1.000 → 0.801 | 1.000 → 0.801 | 1.000 → 0.801 |
| oracle (gold labels, upper bound) | B | system (fused, before rerank) | 0.994 → 0.799 | 1.000 → 0.975 | 1.000 → 1.000 |
| oracle (gold labels, upper bound) | B | system + rerank | 0.978 → 0.978 | 1.000 → 1.000 | 1.000 → 1.000 |
| oracle (gold labels, upper bound) | A reworded ('which') | SNN all groups | 0.998 → 0.953 | 0.998 → 0.991 | 1.000 → 0.991 |
| oracle (gold labels, upper bound) | A reworded ('which') | system (fused, before rerank) | 0.993 → 0.961 | 0.999 → 1.000 | 1.000 → 1.000 |
| oracle (gold labels, upper bound) | A reworded ('fond') | SNN all groups | 0.998 → 0.953 | 0.998 → 0.991 | 1.000 → 0.991 |
| oracle (gold labels, upper bound) | A reworded ('fond') | system (fused, before rerank) | 0.994 → 0.955 | 0.999 → 1.000 | 1.000 → 1.000 |

Settings: word gain 1.0, eta 0.5 (draft defaults, NOT tuned).


Reward errors (per seed, mean):

| reward | +1 given | +1 on non-evidence | −1 given | −1 on evidence | synapse updates |
|---|---|---|---|---|---|
| reranker | 762 | 38 (5.0%) | 9 | 0 (0.0%) | 1200 |
| oracle (gold labels, upper bound) | 800 | 0 (0.0%) | 118 | 0 (0.0%) | 1451 |

### Learning: limit_small_learning_wg0.01_eta0.02.json

Feedback half A = 400 questions, test half B = 400; 3 seeds; values are means over seeds, before → after one feedback pass over A.

| reward | half | method | recall@2 | recall@10 | recall@100 |
|---|---|---|---|---|---|
| reranker | A | SNN all groups | 0.998 → 0.998 | 0.998 → 1.000 | 1.000 → 1.000 |
| reranker | A | system (fused, before rerank) | 0.993 → 0.993 | 0.998 → 1.000 | 1.000 → 1.000 |
| reranker | A | system + rerank | 0.984 → 0.984 | 1.000 → 1.000 | 1.000 → 1.000 |
| reranker | B | SNN all groups | 1.000 → 1.000 | 1.000 → 1.000 | 1.000 → 1.000 |
| reranker | B | system (fused, before rerank) | 0.994 → 0.994 | 1.000 → 1.000 | 1.000 → 1.000 |
| reranker | B | system + rerank | 0.978 → 0.978 | 1.000 → 1.000 | 1.000 → 1.000 |
| reranker | A reworded ('which') | SNN all groups | 0.998 → 0.998 | 0.998 → 1.000 | 1.000 → 1.000 |
| reranker | A reworded ('which') | system (fused, before rerank) | 0.993 → 0.992 | 0.999 → 1.000 | 1.000 → 1.000 |
| reranker | A reworded ('fond') | SNN all groups | 0.998 → 0.998 | 0.998 → 1.000 | 1.000 → 1.000 |
| reranker | A reworded ('fond') | system (fused, before rerank) | 0.994 → 0.995 | 0.999 → 1.000 | 1.000 → 1.000 |
| oracle (gold labels, upper bound) | A | SNN all groups | 0.998 → 1.000 | 0.998 → 1.000 | 1.000 → 1.000 |
| oracle (gold labels, upper bound) | A | system (fused, before rerank) | 0.993 → 0.994 | 0.998 → 1.000 | 1.000 → 1.000 |
| oracle (gold labels, upper bound) | A | system + rerank | 0.984 → 0.984 | 1.000 → 1.000 | 1.000 → 1.000 |
| oracle (gold labels, upper bound) | B | SNN all groups | 1.000 → 1.000 | 1.000 → 1.000 | 1.000 → 1.000 |
| oracle (gold labels, upper bound) | B | system (fused, before rerank) | 0.994 → 0.994 | 1.000 → 1.000 | 1.000 → 1.000 |
| oracle (gold labels, upper bound) | B | system + rerank | 0.978 → 0.978 | 1.000 → 1.000 | 1.000 → 1.000 |
| oracle (gold labels, upper bound) | A reworded ('which') | SNN all groups | 0.998 → 1.000 | 0.998 → 1.000 | 1.000 → 1.000 |
| oracle (gold labels, upper bound) | A reworded ('which') | system (fused, before rerank) | 0.993 → 0.995 | 0.999 → 1.000 | 1.000 → 1.000 |
| oracle (gold labels, upper bound) | A reworded ('fond') | SNN all groups | 0.998 → 1.000 | 0.998 → 1.000 | 1.000 → 1.000 |
| oracle (gold labels, upper bound) | A reworded ('fond') | system (fused, before rerank) | 0.994 → 0.995 | 0.999 → 1.000 | 1.000 → 1.000 |

Settings: word gain 0.01, eta 0.02.


Reward errors (per seed, mean):

| reward | +1 given | +1 on non-evidence | −1 given | −1 on evidence | synapse updates |
|---|---|---|---|---|---|
| reranker | 762 | 38 (5.0%) | 3 | 0 (0.0%) | 1186 |
| oracle (gold labels, upper bound) | 800 | 0 (0.0%) | 21 | 0 (0.0%) | 1246 |

## limit

**limit / limit, REPORT questions** (800 questions; mean ± std over SNN seeds where the method is random)

| method | recall@2 | recall@10 | recall@100 | recall@2 + rerank | recall@10 + rerank | recall@100 + rerank |
|---|---|---|---|---|---|---|
| BM25 | 0.925 | 0.947 | 0.963 | 0.875 | 0.946 | 0.963 |
| dense | 0.005 | 0.016 | 0.034 | 0.032 | 0.034 | 0.034 |
| BM25 + dense (RRF) | 0.419 | 0.931 | 0.958 | 0.720 | 0.914 | 0.958 |
| **BM25 + dense + SNN (RRF), proposed** | 0.966 ± 0.001 | 0.988 ± 0.000 | 0.999 ± 0.000 | 0.726 ± 0.000 | 0.929 ± 0.000 | 0.999 ± 0.000 |
| SNN all groups | 0.995 ± 0.000 | 0.995 ± 0.000 | 0.996 ± 0.000 | 0.964 ± 0.000 | 0.987 ± 0.000 | 0.996 ± 0.000 |
| SNN population only (capacity test) | 0.004 ± 0.001 | 0.010 ± 0.000 | 0.032 ± 0.002 | 0.030 ± 0.002 | 0.032 ± 0.002 | 0.032 ± 0.002 |
| SNN population + concept | 0.000 ± 0.000 | 0.001 ± 0.000 | 0.003 ± 0.000 | 0.003 ± 0.000 | 0.003 ± 0.000 | 0.003 ± 0.000 |
| SNN entity only (keyword-like) | 0.996 ± 0.000 | 0.996 ± 0.000 | 0.996 ± 0.000 | 0.911 ± 0.000 | 0.963 ± 0.000 | 0.996 ± 0.000 |
| SNN entity + word | 0.996 ± 0.000 | 0.996 ± 0.000 | 0.996 ± 0.000 | 0.911 ± 0.000 | 0.963 ± 0.000 | 0.996 ± 0.000 |

**limit / limit, tuning questions (for comparison)** (200 questions; mean ± std over SNN seeds where the method is random)

| method | recall@2 | recall@10 | recall@100 | recall@2 + rerank | recall@10 + rerank | recall@100 + rerank |
|---|---|---|---|---|---|---|
| BM25 | 0.932 | 0.948 | 0.970 | 0.897 | 0.958 | 0.970 |
| dense | 0.003 | 0.022 | 0.048 | 0.045 | 0.048 | 0.048 |
| BM25 + dense (RRF) | 0.427 | 0.948 | 0.968 | 0.770 | 0.930 | 0.968 |
| **BM25 + dense + SNN (RRF), proposed** | 0.988 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.783 ± 0.000 | 0.944 ± 0.001 | 1.000 ± 0.000 |
| SNN all groups | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.988 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| SNN population only (capacity test) | 0.010 ± 0.000 | 0.018 ± 0.004 | 0.041 ± 0.004 | 0.038 ± 0.001 | 0.041 ± 0.004 | 0.041 ± 0.004 |
| SNN population + concept | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.001 ± 0.001 | 0.001 ± 0.001 | 0.001 ± 0.001 | 0.001 ± 0.001 |
| SNN entity only (keyword-like) | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.932 ± 0.000 | 0.973 ± 0.000 | 1.000 ± 0.000 |
| SNN entity + word | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.932 ± 0.000 | 0.973 ± 0.000 | 1.000 ± 0.000 |

### Paired tests (report questions)

| setting | A | B | metric | A | B | A − B | 95% interval | p |
|---|---|---|---|---|---|---|---|---|
| limit | BM25 + dense + SNN (RRF) + rerank | BM25 + dense (RRF) + rerank | recall@2 | 0.726 | 0.720 | +0.006 | [+0.003, +0.011] | 0.008 |
| limit | BM25 + dense + SNN (RRF) + rerank | BM25 + dense (RRF) + rerank | recall@10 | 0.929 | 0.914 | +0.015 | [+0.007, +0.023] | 0.000 |
| limit | BM25 + dense + SNN (RRF) + rerank | BM25 + dense (RRF) + rerank | recall@100 | 0.999 | 0.958 | +0.041 | [+0.029, +0.055] | 0.000 |
| limit | BM25 + dense + SNN (RRF) | BM25 + dense (RRF) | recall@2 | 0.966 | 0.419 | +0.547 | [+0.531, +0.564] | 0.000 |
| limit | BM25 + dense + SNN (RRF) | BM25 + dense (RRF) | recall@10 | 0.988 | 0.931 | +0.057 | [+0.041, +0.074] | 0.000 |
| limit | BM25 + dense + SNN (RRF) | BM25 + dense (RRF) | recall@100 | 0.999 | 0.958 | +0.041 | [+0.029, +0.055] | 0.000 |
| limit | SNN population only | dense | recall@2 | 0.004 | 0.005 | -0.001 | [-0.003, +0.002] | 0.759 |
| limit | SNN population only | dense | recall@10 | 0.010 | 0.016 | -0.006 | [-0.011, -0.002] | 0.013 |
| limit | SNN population only | dense | recall@100 | 0.032 | 0.034 | -0.001 | [-0.007, +0.004] | 0.653 |
| limit | SNN population only + rerank | dense + rerank | recall@2 | 0.030 | 0.032 | -0.002 | [-0.008, +0.003] | 0.487 |
| limit | SNN population only + rerank | dense + rerank | recall@10 | 0.032 | 0.034 | -0.002 | [-0.007, +0.004] | 0.602 |
| limit | SNN population only + rerank | dense + rerank | recall@100 | 0.032 | 0.034 | -0.001 | [-0.007, +0.004] | 0.653 |
| limit | SNN all groups | dense | recall@2 | 0.995 | 0.005 | +0.990 | [+0.984, +0.996] | 0.000 |
| limit | SNN all groups | dense | recall@10 | 0.995 | 0.016 | +0.980 | [+0.972, +0.987] | 0.000 |
| limit | SNN all groups | dense | recall@100 | 0.996 | 0.034 | +0.963 | [+0.952, +0.973] | 0.000 |

### Learning: limit_learning.json

Feedback half A = 400 questions, test half B = 400; 3 seeds; values are means over seeds, before → after one feedback pass over A.

| reward | half | method | recall@2 | recall@10 | recall@100 |
|---|---|---|---|---|---|
| reranker | A | SNN all groups | 0.993 → 0.993 | 0.993 → 0.993 | 0.995 → 0.995 |
| reranker | A | system (fused, before rerank) | 0.957 → 0.957 | 0.988 → 0.988 | 1.000 → 1.000 |
| reranker | A | system + rerank | 0.713 → 0.713 | 0.921 → 0.921 | 1.000 → 1.000 |
| reranker | B | SNN all groups | 0.998 → 0.998 | 0.998 → 0.998 | 0.998 → 0.998 |
| reranker | B | system (fused, before rerank) | 0.976 → 0.976 | 0.988 → 0.988 | 0.998 → 0.998 |
| reranker | B | system + rerank | 0.740 → 0.740 | 0.936 → 0.936 | 0.998 → 0.998 |
| reranker | A reworded ('which') | SNN all groups | 0.993 → 0.993 | 0.993 → 0.993 | 0.995 → 0.995 |
| reranker | A reworded ('which') | system (fused, before rerank) | 0.957 → 0.957 | 0.987 → 0.987 | 1.000 → 1.000 |
| reranker | A reworded ('fond') | SNN all groups | 0.993 → 0.993 | 0.994 → 0.994 | 0.995 → 0.995 |
| reranker | A reworded ('fond') | system (fused, before rerank) | 0.955 → 0.955 | 0.989 → 0.989 | 1.000 → 1.000 |
| oracle (gold labels, upper bound) | A | SNN all groups | 0.993 → 0.993 | 0.993 → 0.993 | 0.995 → 0.995 |
| oracle (gold labels, upper bound) | A | system (fused, before rerank) | 0.957 → 0.957 | 0.988 → 0.988 | 1.000 → 1.000 |
| oracle (gold labels, upper bound) | A | system + rerank | 0.713 → 0.713 | 0.921 → 0.921 | 1.000 → 1.000 |
| oracle (gold labels, upper bound) | B | SNN all groups | 0.998 → 0.998 | 0.998 → 0.998 | 0.998 → 0.998 |
| oracle (gold labels, upper bound) | B | system (fused, before rerank) | 0.976 → 0.976 | 0.988 → 0.988 | 0.998 → 0.998 |
| oracle (gold labels, upper bound) | B | system + rerank | 0.740 → 0.740 | 0.936 → 0.936 | 0.998 → 0.998 |
| oracle (gold labels, upper bound) | A reworded ('which') | SNN all groups | 0.993 → 0.993 | 0.993 → 0.993 | 0.995 → 0.995 |
| oracle (gold labels, upper bound) | A reworded ('which') | system (fused, before rerank) | 0.957 → 0.957 | 0.987 → 0.987 | 1.000 → 1.000 |
| oracle (gold labels, upper bound) | A reworded ('fond') | SNN all groups | 0.993 → 0.993 | 0.994 → 0.994 | 0.995 → 0.995 |
| oracle (gold labels, upper bound) | A reworded ('fond') | system (fused, before rerank) | 0.955 → 0.955 | 0.989 → 0.989 | 1.000 → 1.000 |

Settings: word gain 0.0, eta 0.5.


Reward errors (per seed, mean):

| reward | +1 given | +1 on non-evidence | −1 given | −1 on evidence | synapse updates |
|---|---|---|---|---|---|
| reranker | 990 | 396 (40.0%) | 42 | 8 (19.1%) | 1563 |
| oracle (gold labels, upper bound) | 800 | 0 (0.0%) | 131 | 0 (0.0%) | 1391 |

### Learning: limit_learning_wg0.01_eta0.5.json

Feedback half A = 400 questions, test half B = 400; 3 seeds; values are means over seeds, before → after one feedback pass over A.

| reward | half | method | recall@2 | recall@10 | recall@100 |
|---|---|---|---|---|---|
| reranker | A | SNN all groups | 0.993 → 0.992 | 0.993 → 1.000 | 0.995 → 1.000 |
| reranker | A | system (fused, before rerank) | 0.957 → 0.948 | 0.988 → 0.993 | 1.000 → 1.000 |
| reranker | A | system + rerank | 0.713 → 0.713 | 0.921 → 0.921 | 1.000 → 1.000 |
| reranker | B | SNN all groups | 0.998 → 0.998 | 0.998 → 0.998 | 0.998 → 0.998 |
| reranker | B | system (fused, before rerank) | 0.976 → 0.976 | 0.988 → 0.988 | 0.998 → 0.998 |
| reranker | B | system + rerank | 0.740 → 0.740 | 0.936 → 0.936 | 0.998 → 0.998 |
| reranker | A reworded ('which') | SNN all groups | 0.993 → 0.992 | 0.993 → 1.000 | 0.995 → 1.000 |
| reranker | A reworded ('which') | system (fused, before rerank) | 0.957 → 0.948 | 0.987 → 0.993 | 1.000 → 1.000 |
| reranker | A reworded ('fond') | SNN all groups | 0.993 → 0.992 | 0.994 → 1.000 | 0.995 → 1.000 |
| reranker | A reworded ('fond') | system (fused, before rerank) | 0.955 → 0.949 | 0.989 → 0.993 | 1.000 → 1.000 |
| oracle (gold labels, upper bound) | A | SNN all groups | 0.993 → 1.000 | 0.993 → 1.000 | 0.995 → 1.000 |
| oracle (gold labels, upper bound) | A | system (fused, before rerank) | 0.957 → 0.987 | 0.988 → 0.999 | 1.000 → 1.000 |
| oracle (gold labels, upper bound) | A | system + rerank | 0.713 → 0.713 | 0.921 → 0.921 | 1.000 → 1.000 |
| oracle (gold labels, upper bound) | B | SNN all groups | 0.998 → 0.998 | 0.998 → 0.998 | 0.998 → 0.998 |
| oracle (gold labels, upper bound) | B | system (fused, before rerank) | 0.976 → 0.976 | 0.988 → 0.988 | 0.998 → 0.998 |
| oracle (gold labels, upper bound) | B | system + rerank | 0.740 → 0.740 | 0.936 → 0.936 | 0.998 → 0.998 |
| oracle (gold labels, upper bound) | A reworded ('which') | SNN all groups | 0.993 → 1.000 | 0.993 → 1.000 | 0.995 → 1.000 |
| oracle (gold labels, upper bound) | A reworded ('which') | system (fused, before rerank) | 0.957 → 0.987 | 0.987 → 1.000 | 1.000 → 1.000 |
| oracle (gold labels, upper bound) | A reworded ('fond') | SNN all groups | 0.993 → 1.000 | 0.994 → 1.000 | 0.995 → 1.000 |
| oracle (gold labels, upper bound) | A reworded ('fond') | system (fused, before rerank) | 0.955 → 0.985 | 0.989 → 0.998 | 1.000 → 1.000 |

Settings: word gain 0.01, eta 0.5.


Reward errors (per seed, mean):

| reward | +1 given | +1 on non-evidence | −1 given | −1 on evidence | synapse updates |
|---|---|---|---|---|---|
| reranker | 990 | 396 (40.0%) | 51 | 8 (15.6%) | 1583 |
| oracle (gold labels, upper bound) | 800 | 0 (0.0%) | 153 | 0 (0.0%) | 1436 |

## locomo

**locomo / per_conversation, REPORT questions** (1152 questions; mean ± std over SNN seeds where the method is random)

| method | hit@1 | recall@5 | recall@10 | hit@1 + rerank | recall@5 + rerank | recall@10 + rerank |
|---|---|---|---|---|---|---|
| BM25 | 0.319 | 0.480 | 0.547 | 0.501 | 0.577 | 0.608 |
| dense | 0.365 | 0.568 | 0.661 | 0.512 | 0.654 | 0.714 |
| BM25 + dense (RRF) | 0.364 | 0.547 | 0.636 | 0.532 | 0.672 | 0.738 |
| **BM25 + dense + SNN (RRF), proposed** | 0.363 ± 0.004 | 0.551 ± 0.002 | 0.656 ± 0.001 | 0.521 ± 0.001 | 0.669 ± 0.003 | 0.732 ± 0.003 |
| SNN all groups | 0.312 ± 0.001 | 0.508 ± 0.004 | 0.616 ± 0.008 | 0.492 ± 0.004 | 0.629 ± 0.003 | 0.688 ± 0.002 |
| SNN population only (capacity test) | 0.312 ± 0.001 | 0.508 ± 0.004 | 0.616 ± 0.008 | 0.492 ± 0.004 | 0.629 ± 0.003 | 0.688 ± 0.002 |
| SNN population + concept | 0.287 ± 0.013 | 0.467 ± 0.007 | 0.567 ± 0.007 | 0.474 ± 0.004 | 0.598 ± 0.002 | 0.650 ± 0.005 |
| SNN entity only (keyword-like) | 0.072 ± 0.000 | 0.103 ± 0.000 | 0.122 ± 0.000 | 0.156 ± 0.000 | 0.156 ± 0.000 | 0.163 ± 0.000 |
| SNN entity + word | 0.072 ± 0.000 | 0.103 ± 0.000 | 0.122 ± 0.000 | 0.156 ± 0.000 | 0.156 ± 0.000 | 0.163 ± 0.000 |

**locomo / per_conversation, tuning questions (for comparison)** (383 questions; mean ± std over SNN seeds where the method is random)

| method | hit@1 | recall@5 | recall@10 | hit@1 + rerank | recall@5 + rerank | recall@10 + rerank |
|---|---|---|---|---|---|---|
| BM25 | 0.334 | 0.517 | 0.580 | 0.504 | 0.600 | 0.636 |
| dense | 0.381 | 0.587 | 0.708 | 0.530 | 0.704 | 0.767 |
| BM25 + dense (RRF) | 0.410 | 0.584 | 0.690 | 0.535 | 0.702 | 0.770 |
| **BM25 + dense + SNN (RRF), proposed** | 0.385 ± 0.006 | 0.561 ± 0.006 | 0.690 ± 0.004 | 0.538 ± 0.000 | 0.715 ± 0.006 | 0.783 ± 0.005 |
| SNN all groups | 0.333 ± 0.002 | 0.545 ± 0.017 | 0.650 ± 0.013 | 0.508 ± 0.004 | 0.661 ± 0.003 | 0.717 ± 0.004 |
| SNN population only (capacity test) | 0.333 ± 0.002 | 0.545 ± 0.017 | 0.650 ± 0.013 | 0.508 ± 0.004 | 0.661 ± 0.003 | 0.717 ± 0.004 |
| SNN population + concept | 0.311 ± 0.007 | 0.518 ± 0.005 | 0.626 ± 0.011 | 0.504 ± 0.012 | 0.662 ± 0.007 | 0.717 ± 0.009 |
| SNN entity only (keyword-like) | 0.055 ± 0.000 | 0.072 ± 0.000 | 0.086 ± 0.000 | 0.117 ± 0.000 | 0.136 ± 0.000 | 0.141 ± 0.000 |
| SNN entity + word | 0.055 ± 0.000 | 0.072 ± 0.000 | 0.086 ± 0.000 | 0.117 ± 0.000 | 0.136 ± 0.000 | 0.141 ± 0.000 |

Reference rows from the existing TPAM run (`work/locomo_results_new_rerank_1024d_ridge3_link0.3_pooled-ridge100-link0_seeds5.json`, not rerun), on the same held-out conversations 4-10:

| method | hit@1 | recall@5 | recall@10 |
|---|---|---|---|
| TPAM N=8000 + links + TF-IDF + rerank (old best, 5 seeds) | 0.530 | 0.681 | 0.746 |
| TPAM N=8000 + TF-IDF + rerank (5 seeds) | 0.527 | 0.675 | 0.735 |
| cosine + TF-IDF + rerank (old pipeline) | 0.528 | 0.667 | 0.735 |
| cosine + rerank (old pipeline) | 0.512 | 0.654 | 0.714 |

**locomo / pooled, REPORT questions** (1152 questions; mean ± std over SNN seeds where the method is random)

| method | hit@1 | recall@5 | recall@10 | hit@1 + rerank | recall@5 + rerank | recall@10 + rerank |
|---|---|---|---|---|---|---|
| BM25 | 0.310 | 0.459 | 0.524 | 0.487 | 0.558 | 0.587 |
| dense | 0.359 | 0.550 | 0.642 | 0.506 | 0.648 | 0.703 |
| BM25 + dense (RRF) | 0.358 | 0.533 | 0.640 | 0.527 | 0.667 | 0.731 |
| **BM25 + dense + SNN (RRF), proposed** | 0.360 ± 0.003 | 0.543 ± 0.001 | 0.645 ± 0.001 | 0.518 ± 0.001 | 0.665 ± 0.002 | 0.727 ± 0.004 |
| SNN all groups | 0.302 ± 0.002 | 0.484 ± 0.009 | 0.584 ± 0.006 | 0.485 ± 0.004 | 0.610 ± 0.004 | 0.662 ± 0.006 |
| SNN population only (capacity test) | 0.298 ± 0.007 | 0.499 ± 0.006 | 0.593 ± 0.002 | 0.488 ± 0.006 | 0.617 ± 0.005 | 0.669 ± 0.003 |
| SNN population + concept | 0.291 ± 0.006 | 0.475 ± 0.010 | 0.576 ± 0.004 | 0.481 ± 0.007 | 0.606 ± 0.005 | 0.658 ± 0.005 |
| SNN entity only (keyword-like) | 0.072 ± 0.000 | 0.099 ± 0.000 | 0.118 ± 0.000 | 0.148 ± 0.000 | 0.148 ± 0.000 | 0.154 ± 0.000 |
| SNN entity + word | 0.072 ± 0.000 | 0.099 ± 0.000 | 0.118 ± 0.000 | 0.148 ± 0.000 | 0.148 ± 0.000 | 0.154 ± 0.000 |

**locomo / pooled, tuning questions (for comparison)** (383 questions; mean ± std over SNN seeds where the method is random)

| method | hit@1 | recall@5 | recall@10 | hit@1 + rerank | recall@5 + rerank | recall@10 + rerank |
|---|---|---|---|---|---|---|
| BM25 | 0.285 | 0.453 | 0.512 | 0.491 | 0.588 | 0.619 |
| dense | 0.363 | 0.566 | 0.672 | 0.525 | 0.682 | 0.736 |
| BM25 + dense (RRF) | 0.368 | 0.569 | 0.661 | 0.533 | 0.682 | 0.744 |
| **BM25 + dense + SNN (RRF), proposed** | 0.374 ± 0.010 | 0.572 ± 0.002 | 0.672 ± 0.002 | 0.539 ± 0.002 | 0.700 ± 0.003 | 0.764 ± 0.004 |
| SNN all groups | 0.327 ± 0.017 | 0.516 ± 0.012 | 0.624 ± 0.016 | 0.511 ± 0.004 | 0.643 ± 0.002 | 0.703 ± 0.011 |
| SNN population only (capacity test) | 0.315 ± 0.020 | 0.510 ± 0.013 | 0.619 ± 0.010 | 0.514 ± 0.005 | 0.649 ± 0.002 | 0.708 ± 0.007 |
| SNN population + concept | 0.305 ± 0.015 | 0.502 ± 0.012 | 0.609 ± 0.013 | 0.510 ± 0.008 | 0.633 ± 0.009 | 0.694 ± 0.014 |
| SNN entity only (keyword-like) | 0.055 ± 0.000 | 0.072 ± 0.000 | 0.086 ± 0.000 | 0.117 ± 0.000 | 0.136 ± 0.000 | 0.141 ± 0.000 |
| SNN entity + word | 0.055 ± 0.000 | 0.072 ± 0.000 | 0.086 ± 0.000 | 0.117 ± 0.000 | 0.136 ± 0.000 | 0.141 ± 0.000 |

Reference rows from the existing TPAM run (`work/locomo_results_new_rerank_1024d_ridge3_link0.3_pooled-ridge100-link0_seeds5.json`, not rerun), on the same held-out conversations 4-10:

| method | hit@1 | recall@5 | recall@10 |
|---|---|---|---|
| TPAM N=8000 + TF-IDF + rerank (5 seeds) | 0.510 | 0.641 | 0.687 |
| cosine + TF-IDF + rerank (old pipeline) | 0.518 | 0.655 | 0.719 |
| cosine + rerank (old pipeline) | 0.506 | 0.648 | 0.703 |

### Paired tests (report questions)

| setting | A | B | metric | A | B | A − B | 95% interval | p |
|---|---|---|---|---|---|---|---|---|
| per_conversation | BM25 + dense + SNN (RRF) + rerank | BM25 + dense (RRF) + rerank | hit@1 | 0.521 | 0.532 | -0.011 | [-0.019, -0.004] | 0.005 |
| per_conversation | BM25 + dense + SNN (RRF) + rerank | BM25 + dense (RRF) + rerank | recall@5 | 0.669 | 0.672 | -0.003 | [-0.011, +0.005] | 0.487 |
| per_conversation | BM25 + dense + SNN (RRF) + rerank | BM25 + dense (RRF) + rerank | recall@10 | 0.732 | 0.738 | -0.006 | [-0.016, +0.003] | 0.216 |
| pooled | BM25 + dense + SNN (RRF) + rerank | BM25 + dense (RRF) + rerank | hit@1 | 0.518 | 0.527 | -0.009 | [-0.016, -0.001] | 0.029 |
| pooled | BM25 + dense + SNN (RRF) + rerank | BM25 + dense (RRF) + rerank | recall@5 | 0.665 | 0.667 | -0.002 | [-0.011, +0.007] | 0.605 |
| pooled | BM25 + dense + SNN (RRF) + rerank | BM25 + dense (RRF) + rerank | recall@10 | 0.727 | 0.731 | -0.004 | [-0.015, +0.006] | 0.410 |
| per_conversation | BM25 + dense + SNN (RRF) | BM25 + dense (RRF) | hit@1 | 0.363 | 0.364 | -0.001 | [-0.016, +0.015] | 0.970 |
| per_conversation | BM25 + dense + SNN (RRF) | BM25 + dense (RRF) | recall@5 | 0.551 | 0.547 | +0.004 | [-0.008, +0.016] | 0.526 |
| per_conversation | BM25 + dense + SNN (RRF) | BM25 + dense (RRF) | recall@10 | 0.656 | 0.636 | +0.020 | [+0.006, +0.034] | 0.004 |
| pooled | BM25 + dense + SNN (RRF) | BM25 + dense (RRF) | hit@1 | 0.360 | 0.358 | +0.003 | [-0.011, +0.016] | 0.730 |
| pooled | BM25 + dense + SNN (RRF) | BM25 + dense (RRF) | recall@5 | 0.543 | 0.533 | +0.010 | [-0.001, +0.021] | 0.063 |
| pooled | BM25 + dense + SNN (RRF) | BM25 + dense (RRF) | recall@10 | 0.645 | 0.640 | +0.005 | [-0.005, +0.016] | 0.328 |
| per_conversation | SNN population only | dense | hit@1 | 0.312 | 0.365 | -0.052 | [-0.070, -0.034] | 0.000 |
| per_conversation | SNN population only | dense | recall@5 | 0.508 | 0.568 | -0.060 | [-0.079, -0.042] | 0.000 |
| per_conversation | SNN population only | dense | recall@10 | 0.616 | 0.661 | -0.045 | [-0.063, -0.028] | 0.000 |
| pooled | SNN population only | dense | hit@1 | 0.298 | 0.359 | -0.061 | [-0.078, -0.045] | 0.000 |
| pooled | SNN population only | dense | recall@5 | 0.499 | 0.550 | -0.051 | [-0.066, -0.036] | 0.000 |
| pooled | SNN population only | dense | recall@10 | 0.593 | 0.642 | -0.049 | [-0.065, -0.033] | 0.000 |
| per_conversation | SNN population only + rerank | dense + rerank | hit@1 | 0.492 | 0.512 | -0.021 | [-0.032, -0.010] | 0.000 |
| per_conversation | SNN population only + rerank | dense + rerank | recall@5 | 0.629 | 0.654 | -0.025 | [-0.038, -0.012] | 0.000 |
| per_conversation | SNN population only + rerank | dense + rerank | recall@10 | 0.688 | 0.714 | -0.027 | [-0.041, -0.012] | 0.000 |
| pooled | SNN population only + rerank | dense + rerank | hit@1 | 0.488 | 0.506 | -0.019 | [-0.030, -0.008] | 0.001 |
| pooled | SNN population only + rerank | dense + rerank | recall@5 | 0.617 | 0.648 | -0.031 | [-0.045, -0.018] | 0.000 |
| pooled | SNN population only + rerank | dense + rerank | recall@10 | 0.669 | 0.703 | -0.034 | [-0.048, -0.020] | 0.000 |
| per_conversation | SNN all groups | dense | hit@1 | 0.312 | 0.365 | -0.052 | [-0.070, -0.034] | 0.000 |
| per_conversation | SNN all groups | dense | recall@5 | 0.508 | 0.568 | -0.060 | [-0.079, -0.042] | 0.000 |
| per_conversation | SNN all groups | dense | recall@10 | 0.616 | 0.661 | -0.045 | [-0.063, -0.028] | 0.000 |
| pooled | SNN all groups | dense | hit@1 | 0.302 | 0.359 | -0.058 | [-0.075, -0.041] | 0.000 |
| pooled | SNN all groups | dense | recall@5 | 0.484 | 0.550 | -0.066 | [-0.082, -0.051] | 0.000 |
| pooled | SNN all groups | dense | recall@10 | 0.584 | 0.642 | -0.058 | [-0.074, -0.041] | 0.000 |

### Learning: locomo_learning.json

Feedback half A = 383 questions, test half B = 1152; 3 seeds; values are means over seeds, before → after one feedback pass over A.

| reward | half | method | hit@1 | recall@5 | recall@10 |
|---|---|---|---|---|---|
| reranker | A | SNN all groups | 0.327 → 0.364 | 0.516 → 0.571 | 0.624 → 0.673 |
| reranker | A | system (fused, before rerank) | 0.374 → 0.369 | 0.572 → 0.580 | 0.672 → 0.677 |
| reranker | A | system + rerank | 0.539 → 0.539 | 0.700 → 0.698 | 0.764 → 0.761 |
| reranker | B | SNN all groups | 0.302 → 0.302 | 0.484 → 0.484 | 0.584 → 0.585 |
| reranker | B | system (fused, before rerank) | 0.360 → 0.361 | 0.543 → 0.542 | 0.645 → 0.645 |
| reranker | B | system + rerank | 0.518 → 0.518 | 0.665 → 0.665 | 0.727 → 0.727 |
| oracle (gold labels, upper bound) | A | SNN all groups | 0.327 → 0.613 | 0.516 → 0.758 | 0.624 → 0.797 |
| oracle (gold labels, upper bound) | A | system (fused, before rerank) | 0.374 → 0.423 | 0.572 → 0.605 | 0.672 → 0.711 |
| oracle (gold labels, upper bound) | A | system + rerank | 0.539 → 0.542 | 0.700 → 0.708 | 0.764 → 0.774 |
| oracle (gold labels, upper bound) | B | SNN all groups | 0.302 → 0.304 | 0.484 → 0.487 | 0.584 → 0.585 |
| oracle (gold labels, upper bound) | B | system (fused, before rerank) | 0.360 → 0.361 | 0.543 → 0.543 | 0.645 → 0.646 |
| oracle (gold labels, upper bound) | B | system + rerank | 0.518 → 0.519 | 0.665 → 0.665 | 0.727 → 0.727 |

Settings: word gain 0.1, eta 0.5.


Reward errors (per seed, mean):

| reward | +1 given | +1 on non-evidence | −1 given | −1 on evidence | synapse updates |
|---|---|---|---|---|---|
| reranker | 728 | 491 (67.4%) | 716 | 3 (0.4%) | 6810 |
| oracle (gold labels, upper bound) | 519 | 0 (0.0%) | 3531 | 0 (0.0%) | 19202 |
