### limit-small (46 documents, 800 report queries)

| method | θ | recall@2 | recall@10 | recall@100 |
|---|---|---|---|---|
| SNN all groups | 0.2 | 0.999 ± 0.000 | 0.999 ± 0.000 | 1.000 ± 0.000 |
| SNN all groups | **0.3 (tuned)** | 0.999 ± 0.000 | 0.999 ± 0.000 | 1.000 ± 0.000 |
| SNN all groups | 0.4 | 0.999 ± 0.000 | 0.999 ± 0.000 | 1.000 ± 0.000 |
| BM25 + dense + SNN (RRF) | 0.2 | 0.979 ± 0.000 | 0.999 ± 0.000 | 1.000 ± 0.000 |
| BM25 + dense + SNN (RRF) | **0.3 (tuned)** | 0.993 ± 0.000 | 0.999 ± 0.000 | 1.000 ± 0.000 |
| BM25 + dense + SNN (RRF) | 0.4 | 0.996 ± 0.000 | 0.999 ± 0.000 | 1.000 ± 0.000 |
| SNN all groups + rerank | 0.2 | 0.991 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| SNN all groups + rerank | **0.3 (tuned)** | 0.996 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| SNN all groups + rerank | 0.4 | 0.996 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| BM25 + dense + SNN (RRF) + rerank | 0.2 | 0.981 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| BM25 + dense + SNN (RRF) + rerank | **0.3 (tuned)** | 0.981 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| BM25 + dense + SNN (RRF) + rerank | 0.4 | 0.981 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| BM25 + dense (RRF) (reference, no SNN) | – | 0.477 | 0.899 | 1.000 |
| BM25 + dense (RRF) + rerank (reference, no SNN) | – | 0.981 | 1.000 | 1.000 |

| θ | address neurons above θ, mean (median) | listed (fired before the inhibition stop), mean | list length set by the inhibition, not θ |
|---|---|---|---|
| 0.2 | 2.2 (2) | 2.2 of max 100 | 0.0% |
| **0.3 (tuned)** | 2.1 (2) | 2.1 of max 100 | 0.0% |
| 0.4 | 2.1 (2) | 2.1 of max 100 | 0.0% |

Significance, θ 0.4 vs tuned θ 0.3 (report questions; A − B, 95% interval, p):

| method | recall@2 | recall@10 | recall@100 | McNemar (recall@2 = 1) |
|---|---|---|---|---|
| SNN all groups | +0.000 [+0.000, +0.000] p 1.000 | +0.000 [+0.000, +0.000] p 1.000 | -0.000 [-0.001, +0.000] p 1.000 | only θ 0.4: 0, only tuned: 0, p 1.000 |
| BM25 + dense + SNN (RRF) | +0.003 [+0.001, +0.005] p 0.126 | +0.000 [+0.000, +0.000] p 1.000 | +0.000 [+0.000, +0.000] p 1.000 | only θ 0.4: 4, only tuned: 0, p 0.125 |
| SNN all groups + rerank | +0.001 [-0.001, +0.003] p 0.507 | -0.000 [-0.001, +0.000] p 1.000 | -0.000 [-0.001, +0.000] p 1.000 | only θ 0.4: 2, only tuned: 1, p 1.000 |
| BM25 + dense + SNN (RRF) + rerank | +0.000 [+0.000, +0.000] p 1.000 | +0.000 [+0.000, +0.000] p 1.000 | +0.000 [+0.000, +0.000] p 1.000 | only θ 0.4: 0, only tuned: 0, p 1.000 |

### full LIMIT (50,000 documents, 800 report queries)

| method | θ | recall@2 | recall@10 | recall@100 |
|---|---|---|---|---|
| SNN all groups | 0.2 | 0.995 ± 0.000 | 0.995 ± 0.000 | 0.996 ± 0.000 |
| SNN all groups | **0.3 (tuned)** | 0.995 ± 0.000 | 0.995 ± 0.000 | 0.996 ± 0.000 |
| SNN all groups | 0.4 | 0.995 ± 0.000 | 0.995 ± 0.000 | 0.996 ± 0.000 |
| BM25 + dense + SNN (RRF) | 0.2 | 0.959 ± 0.001 | 0.988 ± 0.000 | 0.999 ± 0.000 |
| BM25 + dense + SNN (RRF) | **0.3 (tuned)** | 0.966 ± 0.001 | 0.988 ± 0.000 | 0.999 ± 0.000 |
| BM25 + dense + SNN (RRF) | 0.4 | 0.967 ± 0.001 | 0.988 ± 0.000 | 0.999 ± 0.000 |
| SNN all groups + rerank | 0.2 | 0.963 ± 0.000 | 0.987 ± 0.000 | 0.996 ± 0.000 |
| SNN all groups + rerank | **0.3 (tuned)** | 0.964 ± 0.000 | 0.987 ± 0.000 | 0.996 ± 0.000 |
| SNN all groups + rerank | 0.4 | 0.965 ± 0.000 | 0.987 ± 0.000 | 0.996 ± 0.000 |
| BM25 + dense + SNN (RRF) + rerank | 0.2 | 0.726 ± 0.000 | 0.929 ± 0.000 | 0.999 ± 0.000 |
| BM25 + dense + SNN (RRF) + rerank | **0.3 (tuned)** | 0.726 ± 0.000 | 0.929 ± 0.000 | 0.999 ± 0.000 |
| BM25 + dense + SNN (RRF) + rerank | 0.4 | 0.726 ± 0.000 | 0.929 ± 0.000 | 0.999 ± 0.000 |
| BM25 + dense (RRF) (reference, no SNN) | – | 0.419 | 0.931 | 0.958 |
| BM25 + dense (RRF) + rerank (reference, no SNN) | – | 0.720 | 0.914 | 0.958 |

| θ | address neurons above θ, mean (median) | listed (fired before the inhibition stop), mean | list length set by the inhibition, not θ |
|---|---|---|---|
| 0.2 | 133.7 (2) | 4.3 of max 100 | 2.2% |
| **0.3 (tuned)** | 73.2 (2) | 3.7 of max 100 | 1.6% |
| 0.4 | 57.2 (2) | 3.7 of max 100 | 1.6% |

Significance, θ 0.4 vs tuned θ 0.3 (report questions; A − B, 95% interval, p):

| method | recall@2 | recall@10 | recall@100 | McNemar (recall@2 = 1) |
|---|---|---|---|---|
| SNN all groups | +0.000 [+0.000, +0.000] p 1.000 | +0.000 [+0.000, +0.000] p 1.000 | +0.000 [+0.000, +0.000] p 1.000 | only θ 0.4: 0, only tuned: 0, p 1.000 |
| BM25 + dense + SNN (RRF) | +0.001 [+0.000, +0.002] p 1.000 | +0.000 [+0.000, +0.000] p 1.000 | +0.000 [+0.000, +0.000] p 1.000 | only θ 0.4: 1, only tuned: 0, p 1.000 |
| SNN all groups + rerank | +0.001 [+0.000, +0.004] p 1.000 | +0.000 [+0.000, +0.000] p 1.000 | +0.000 [+0.000, +0.000] p 1.000 | only θ 0.4: 1, only tuned: 0, p 1.000 |
| BM25 + dense + SNN (RRF) + rerank | +0.000 [+0.000, +0.000] p 1.000 | +0.000 [+0.000, +0.000] p 1.000 | +0.000 [+0.000, +0.000] p 1.000 | only θ 0.4: 0, only tuned: 0, p 1.000 |

### LoCoMo (1,152 report questions, conversations 4-10)

**per conversation** (tuned θ = 0.3)

| method | θ | hit@1 | recall@5 | recall@10 |
|---|---|---|---|---|
| SNN all groups | 0.2 | 0.312 ± 0.001 | 0.508 ± 0.004 | 0.616 ± 0.008 |
| SNN all groups | **0.3 (tuned)** | 0.312 ± 0.001 | 0.508 ± 0.004 | 0.616 ± 0.008 |
| SNN all groups | 0.4 | 0.312 ± 0.001 | 0.508 ± 0.004 | 0.616 ± 0.008 |
| BM25 + dense + SNN (RRF) | 0.2 | 0.363 ± 0.004 | 0.551 ± 0.002 | 0.656 ± 0.001 |
| BM25 + dense + SNN (RRF) | **0.3 (tuned)** | 0.363 ± 0.004 | 0.551 ± 0.002 | 0.656 ± 0.001 |
| BM25 + dense + SNN (RRF) | 0.4 | 0.363 ± 0.004 | 0.554 ± 0.003 | 0.659 ± 0.002 |
| SNN all groups + rerank | 0.2 | 0.492 ± 0.004 | 0.629 ± 0.003 | 0.688 ± 0.002 |
| SNN all groups + rerank | **0.3 (tuned)** | 0.492 ± 0.004 | 0.629 ± 0.003 | 0.688 ± 0.002 |
| SNN all groups + rerank | 0.4 | 0.492 ± 0.004 | 0.630 ± 0.003 | 0.688 ± 0.004 |
| BM25 + dense + SNN (RRF) + rerank | 0.2 | 0.521 ± 0.001 | 0.669 ± 0.003 | 0.732 ± 0.003 |
| BM25 + dense + SNN (RRF) + rerank | **0.3 (tuned)** | 0.521 ± 0.001 | 0.669 ± 0.003 | 0.732 ± 0.003 |
| BM25 + dense + SNN (RRF) + rerank | 0.4 | 0.521 ± 0.001 | 0.668 ± 0.003 | 0.732 ± 0.004 |
| BM25 + dense (RRF) (reference, no SNN) | – | 0.364 | 0.547 | 0.636 |
| BM25 + dense (RRF) + rerank (reference, no SNN) | – | 0.532 | 0.672 | 0.738 |

| θ | address neurons above θ, mean (median) | listed (fired before the inhibition stop), mean | list length set by the inhibition, not θ |
|---|---|---|---|
| 0.2 | 335.6 (338) | 50.0 of max 50 | 100.0% |
| **0.3 (tuned)** | 179.2 (172) | 49.4 of max 50 | 95.8% |
| 0.4 | 89.1 (80) | 44.2 of max 50 | 71.1% |

Significance, θ 0.4 vs tuned θ 0.3 (report questions; A − B, 95% interval, p):

| method | hit@1 | recall@5 | recall@10 | McNemar (hit@1) |
|---|---|---|---|---|
| SNN all groups | +0.000 [+0.000, +0.000] p 1.000 | +0.000 [+0.000, +0.000] p 1.000 | -0.000 [-0.000, +0.000] p 1.000 | only θ 0.4: 0, only tuned: 0, p 1.000 |
| BM25 + dense + SNN (RRF) | +0.000 [+0.000, +0.000] p 1.000 | +0.003 [+0.001, +0.006] p 0.009 | +0.003 [+0.000, +0.006] p 0.054 | only θ 0.4: 0, only tuned: 0, p 1.000 |
| SNN all groups + rerank | +0.000 [+0.000, +0.000] p 1.000 | +0.001 [-0.000, +0.003] p 0.128 | +0.000 [-0.001, +0.002] p 0.565 | only θ 0.4: 0, only tuned: 0, p 1.000 |
| BM25 + dense + SNN (RRF) + rerank | +0.000 [+0.000, +0.000] p 1.000 | -0.001 [-0.003, +0.000] p 0.510 | -0.000 [-0.001, +0.000] p 0.490 | only θ 0.4: 0, only tuned: 0, p 1.000 |

**pooled** (tuned θ = 0.01)

| method | θ | hit@1 | recall@5 | recall@10 |
|---|---|---|---|---|
| SNN all groups | **0.01 (tuned)** | 0.302 ± 0.002 | 0.484 ± 0.009 | 0.584 ± 0.006 |
| SNN all groups | 0.2 | 0.302 ± 0.002 | 0.484 ± 0.009 | 0.584 ± 0.006 |
| SNN all groups | 0.4 | 0.302 ± 0.002 | 0.484 ± 0.009 | 0.584 ± 0.006 |
| BM25 + dense + SNN (RRF) | **0.01 (tuned)** | 0.360 ± 0.003 | 0.543 ± 0.001 | 0.645 ± 0.001 |
| BM25 + dense + SNN (RRF) | 0.2 | 0.360 ± 0.003 | 0.543 ± 0.001 | 0.645 ± 0.001 |
| BM25 + dense + SNN (RRF) | 0.4 | 0.360 ± 0.003 | 0.543 ± 0.001 | 0.647 ± 0.001 |
| SNN all groups + rerank | **0.01 (tuned)** | 0.485 ± 0.004 | 0.610 ± 0.004 | 0.662 ± 0.006 |
| SNN all groups + rerank | 0.2 | 0.485 ± 0.004 | 0.610 ± 0.004 | 0.662 ± 0.006 |
| SNN all groups + rerank | 0.4 | 0.485 ± 0.004 | 0.611 ± 0.004 | 0.662 ± 0.005 |
| BM25 + dense + SNN (RRF) + rerank | **0.01 (tuned)** | 0.518 ± 0.001 | 0.665 ± 0.002 | 0.727 ± 0.004 |
| BM25 + dense + SNN (RRF) + rerank | 0.2 | 0.518 ± 0.001 | 0.665 ± 0.002 | 0.727 ± 0.004 |
| BM25 + dense + SNN (RRF) + rerank | 0.4 | 0.518 ± 0.001 | 0.665 ± 0.002 | 0.727 ± 0.004 |
| BM25 + dense (RRF) (reference, no SNN) | – | 0.358 | 0.533 | 0.640 |
| BM25 + dense (RRF) + rerank (reference, no SNN) | – | 0.527 | 0.667 | 0.731 |

| θ | address neurons above θ, mean (median) | listed (fired before the inhibition stop), mean | list length set by the inhibition, not θ |
|---|---|---|---|
| **0.01 (tuned)** | 5,871.6 (5,878) | 50.0 of max 50 | 100.0% |
| 0.2 | 811.8 (622) | 50.0 of max 50 | 100.0% |
| 0.4 | 210.8 (202) | 47.8 of max 50 | 90.2% |

Significance, θ 0.4 vs tuned θ 0.01 (report questions; A − B, 95% interval, p):

| method | hit@1 | recall@5 | recall@10 | McNemar (hit@1) |
|---|---|---|---|---|
| SNN all groups | +0.000 [+0.000, +0.000] p 1.000 | +0.000 [+0.000, +0.000] p 1.000 | +0.000 [+0.000, +0.000] p 1.000 | only θ 0.4: 0, only tuned: 0, p 1.000 |
| BM25 + dense + SNN (RRF) | +0.000 [+0.000, +0.000] p 1.000 | +0.000 [+0.000, +0.001] p 1.000 | +0.001 [+0.000, +0.003] p 0.498 | only θ 0.4: 0, only tuned: 0, p 1.000 |
| SNN all groups + rerank | +0.000 [+0.000, +0.000] p 1.000 | +0.001 [+0.000, +0.001] p 0.249 | +0.001 [-0.001, +0.003] p 0.560 | only θ 0.4: 0, only tuned: 0, p 1.000 |
| BM25 + dense + SNN (RRF) + rerank | +0.000 [+0.000, +0.000] p 1.000 | +0.000 [+0.000, +0.000] p 1.000 | +0.000 [+0.000, +0.001] p 1.000 | only θ 0.4: 0, only tuned: 0, p 1.000 |

