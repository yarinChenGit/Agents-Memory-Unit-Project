# The benchmarks, explained

This document is for presenting the project to advisors. It covers every benchmark the project uses: what it
is, where it comes from, how we run it, and how hard it is to pass. Each section starts in plain language, and
the details follow.

**Where the numbers come from:**

| Label | Source |
|---|---|
| **[T n]** | line *n* of `docs/HYBRID_TABLES.md`. That file is generated from `results/<dataset>_results.json` and `results/<dataset>_perq_tests.json` by `python -m hybrid_memory.make_tables`. |
| **[perq]** | one row of `results/<dataset>_perq.csv`: one question, one method, one seed. |
| **[data]** | counted directly in `work/` (LoCoMo), `work_limit/` or `work_limit_small/`, with the snippet in the appendix (run 2026-12-03). |
| **[PDF p]** | page *p* of `TPAM_SNN_project_summary.pdf`. |
| **[diag]** | `python -m hybrid_memory.embed_diag cos <dataset>`; see `docs/EMBEDDER_EXPLAINED.md`. |

Paper details (authors, aims) come from the papers named. They were checked against the project summary's
reference list [PDF 9], not re-read in this session.

**"Our best system"** means the proposed pipeline: BM25 + dense + SNN, merged by RRF, optionally followed
by the cross-encoder reranker. Where another configuration scored higher, the tables say so.

---

## In plain language

The project builds a **memory for an LLM agent**. It stores many small pieces of text and, given a question,
must return the few pieces that contain the answer. We test it on four benchmarks, plus one synthetic test
from the earlier TPAM phase.

| benchmark | in one sentence | what makes it hard |
|---|---|---|
| **LoCoMo, one memory per conversation** | Ten long chat histories between two people. Given a question about one of them ("Where did Deborah get her cats?"), find the exact turn that answers it among about 600 turns. | The answer is often worded differently, depends on the turn before it, or depends on a date that the turn never mentions. |
| **LoCoMo, pooled** | The same questions, but all 5,882 turns sit in one memory. | Ten times as many candidates, and other conversations contain similar small talk. |
| **LIMIT (50,000 documents)** | Every document is "Name likes A, B, C, … (45 things)". Given "Who likes Holland Lops?", return the two people who like it. | Trivial for word matching, nearly impossible for a single embedding vector per document: one vector cannot hold 45 separate facts. |
| **limit-small (46 documents)** | The same task with only the 46 documents that are ever right. | It isolates the "combinations" problem without the haystack. |
| **TPAM capacity test (synthetic)** | Store N random patterns and recall each from a noisy copy. | Too many memories per neuron makes recall collapse. |

**Main results:**
- **LIMIT.** Our SNN memory passes LIMIT almost perfectly: R@2 0.966 for the full pipeline and 0.995 for the
  SNN alone, against 0.005 for embedding search [T 143–146]. That success comes from its *keyword-like*
  entity neurons, not from going beyond the embedding.
- **LoCoMo.** The memory ties the strongest simple baseline: hit@1 0.521 vs 0.532 after reranking
  [T 268–269]. No method we tried gets much past about 0.53 hit@1.

---

## 1. LoCoMo, one memory per conversation

### A. Where it comes from

**Paper:** Maharana, A., Lee, D.-H., Tulyakov, S., Bansal, M., Barbieri, F. & Fang, Y. (2024). *Evaluating
Very Long-Term Conversational Memory of LLM Agents.* ACL 2024. arXiv:2402.17753,
https://arxiv.org/abs/2402.17753. Data: `locomo10.json` from github.com/snap-research/locomo [PDF 7].

**Why it was built.** Chat assistants and agents are usually tested on short dialogues of a few sessions.
The authors generated very long two-person conversations: LLM agents with personas and a timeline of
life events, edited by humans, over dozens of sessions spanning months. Their aim was to show that LLMs and
standard retrieval-augmented (RAG) systems struggle to remember and reason over long histories, especially:
- *when* things happened (temporal reasoning);
- facts spread over several sessions (multi-hop).

The paper also has summarisation and dialogue-generation tasks. We use only its question answering, and
within that only the **evidence labels**: which turns contain the answer.

### B. What it checks

Given a question about a long conversation, can the memory find the turn (or turns) that contain the answer,
ranked first or within the top 5 or top 10? It tests **retrieval**, not answer generation: no LLM writes an
answer in our runs.

### C. What the data looks like

| | count | source |
|---|---|---|
| conversations | 10 | [data] |
| turns (chunks) | 5,882; per conversation 369–689 (conv 1: 419, 2: 369, 3: 663, 4: 629, 5: 680, 6: 675, 7: 689, 8: 681, 9: 509, 10: 568) | [data] |
| sessions | 272 (on average 27.2 per conversation) | [data] |
| questions in our files | 1,536 (categories 1–4) | [data] |
| questions scored | 1,535 (one has unreadable evidence, see D) | [data] |
| right turns (evidence) per question, report split | mean 1.598; max 19; 321 of 1,152 have ≥ 2; 22 have > 5; 4 have > 10 | [data] |

Each turn is stored as `"Speaker: text"`, plus `" [shares a photo: caption]"` when the speaker shared an
image (`Embed_modeles/V2/prepare_locomo.py:13-15`). **The session date is not stored in any turn.**

**Question categories** (LoCoMo's own numeric labels; counts are our 1,536 questions [data]):

| category | type | all | tuning | report |
|---|---|---|---|---|
| 1 | multi-hop (the answer combines several turns) | 282 | 74 | 208 |
| 2 | temporal ("When did…") | 321 | 90 | 230 |
| 3 | open-domain / commonsense | 92 | 19 | 73 |
| 4 | single-hop (one turn answers it) | 841 | 200 | 641 |
| 5 | **adversarial**: skipped | – | – | – |

**Why category 5 is skipped.** Adversarial questions ask about things that never happened in the
conversation, so the correct reply is "not mentioned". There is no evidence turn to retrieve, so the question
cannot be scored as retrieval. `prepare_locomo.py:18` drops them ("adversarial / unanswerable: skip"), so their
number is not in our files.

**Two real examples** (the wrong answers are what dense retrieval actually returned first [diag]):

1. *q 1095, conversation 8, category 4:* **"Where did Deborah get her cats?"**
   - Right, two turns:
     - D22:23 *"Deborah: Max is my mother's cat, I took him when my mother passed away. [shares a photo: a
       photo of a car with a fan and a mesh bag]"*
     - D22:25 *"Deborah: I took Luna from the shelter."*
   - Plausible wrong: D14:5 *"Deborah: Where'd you get it? I'm always drawn to animals, they bring so much
     joy. What's its story?"* It matches the question's form and topic, but it is Deborah *asking*, not
     answering.
2. *q 1315, conversation 9, category 4:* **"What did Sam agree to try instead of soda and candy?"**
   - Right: D3:6 *"Sam: Yeah, good idea! I'll give it a try."* What Sam agreed to try ("flavored seltzer
     water") is only in the previous turn, said by Evan.
   - Plausible wrong: D4:7 *"Sam: Yep, I'm reducing my soda and candy intake. It's tough, but I'm determined
     to make a change."* It has the question's exact words and the wrong content.

### D. How it's run and scored in our code

**From question to retrieval task.**
- `hybrid_memory/bench_data.py:64` `locomo()` loads `work/chunks.json`, `work/questions.json` and
  `work/emb.f32`.
- It maps each question's evidence ids (such as `"D22:23"`) to chunk_ids through the key
  (conversation, dia_id) (lines 66–68). The gold set is the set of chunk_ids found.
- A question with no evidence found is dropped (line 69): only q 1447, whose evidence `"D30:05"` is
  zero-padded and matches no turn.
- Two report questions lose one of their evidence ids the same way (q 441, q 921). They are scored against
  the turns that were found.
- **Per conversation**, there are 10 memories, each holding only its own conversation's turns (lines 76–78).
  A question is asked only of its own conversation's memory.

**Tuning / report split** (`bench_data.py:21, 73`):
- Conversations 1–3 (0-based conv 0–2: 383 questions, 1,451 turns) are **tuning**.
- Conversations 4–10 (1,152 questions, 4,431 turns) are **report**.

All settings were chosen on tuning questions only (`tune_snn.py`, `learning.py tune`). Every number in this
document is from the report split unless it says otherwise. Splitting by whole conversations means the
reported questions come from people and histories the tuning never saw. The same split was used in the TPAM
phase [PDF 4].

**Metrics** (`bench_data.py:105` `metrics`):
- **hit@1** = 1 if the first result is any right turn, else 0.
- **recall@k** = (right turns in the top k) / (number of right turns), for k = 5 and 10.
- Each is averaged over questions.

*Worked example*, q 1095 above: proposed pipeline + rerank, per conversation, seed 1 [perq].
- Returned top 10: chunk_ids 4610, **4614**, 4460, 4417, 4618, **4616**, 4509, 4637, 4751, 4238.
- Gold = {4614 (D22:23), 4616 (D22:25)}.
- hit@1 = 0, because 4610 is not right.
- recall@5 = 1/2 = **0.5**: 4614 is in the top 5 and 4616 is not.
- recall@10 = 2/2 = **1.0**.

**With and without the reranker.**
- Each retriever contributes its top 50 to RRF (`n_each`, `bench_data.py:81`; used at
  `hybrid_benchmark.py:54`).
- The fused list's top **30** (`rerank_depth`) go to the cross-encoder `ms-marco-MiniLM-L-6-v2`
  (max_length 256).
- The reranker reorders them, and metrics are computed on its order. Every table has both columns.
- In the live API (`memory_unit.query`) the SNN's own top 10 is also added to the reranker's input; the
  benchmark does not do this.

**Seeds and significance.**
- Methods with randomness (the SNN's random projection and k-means) run with **3 seeds**
  (`results/locomo_results.json` → `seeds`: 3); the tables show mean ± std over seeds. BM25 and dense are
  deterministic and run once.
- `hybrid_memory/hybrid_compare.py` compares two methods question by question, using the mean over seeds per
  question:
  - paired bootstrap, 10,000 resamples (`compare.N_RESAMPLES`), with a 95 % interval;
  - sign-flip permutation test;
  - exact McNemar on seed 1 (`hybrid_compare.py:15`).
- Caveat: questions from the same conversation are treated as independent, so intervals are somewhat too
  narrow (`docs/HYBRID_RESULTS.md`, limitations).

### E. How hard it is to pass

| reference point | hit@1 | R@5 | R@10 | source |
|---|---|---|---|---|
| random chance (pick turns at random from the conversation) | 0.0026 | 0.0080 | 0.0160 | [data]: mean over report questions of \|gold\|/n and k/n |
| BM25 | 0.319 | 0.480 | 0.547 | [T 266] |
| dense (BGE-large cosine) | 0.365 | 0.568 | 0.661 | [T 267] |
| BM25 + dense (RRF) | 0.364 | 0.547 | 0.636 | [T 268] |
| **ours: BM25 + dense + SNN (RRF), no reranker** | 0.363 ± 0.004 | 0.551 ± 0.002 | 0.656 ± 0.001 | [T 269] |
| **ours + reranker (top 30)** | **0.521** ± 0.001 | 0.669 ± 0.003 | 0.732 ± 0.003 | [T 269] |
| BM25 + dense + reranker (best new-pipeline row) | 0.532 | 0.672 | 0.738 | [T 268] |
| old TPAM + links + TF-IDF + reranker (reference, 5 seeds, not rerun) | 0.530 | 0.681 | 0.746 | [T 294] |
| best possible | 1.000 | 0.9933 | 0.9991 | [data]: a question with g > k right turns can reach at most k/g |

Paired tests, report split:
- Ours + reranker vs BM25 + dense + reranker: hit@1 −0.011 [−0.019, −0.004], p = 0.005; R@5 −0.003
  (p = 0.49); R@10 −0.006 (p = 0.22) [T 339–341].
- Without the reranker, ours vs BM25 + dense: R@10 +0.020 [+0.006, +0.034], p = 0.004 [T 347].

**What makes it hard.** Here are the traps, with the share of the 732 report questions on which dense
missed hit@1, from the failure classifier in `docs/EMBEDDER_EXPLAINED.md` B3 [diag]:

1. **The answer is in other words.** "What is something Nate gave to Joanna that brings her a lot of
   joy?" → *"Looky here, I got this new pup for you! [photo of a stuffed animal]"*. The answer shares no
   content word with the question. 29.0 % of the failures share no content word with the question.
2. **Dates only in session headers.** "When did Joanna hike with her buddies?" → *"I'm hiking with some
   buddies this weekend"*. The date that answers the question belongs to the session, which no turn
   contains. Of the failures, 18.4 % are "when"/temporal questions.
3. **The previous turn carries the meaning.** "Yeah, good idea! I'll give it a try." (example 2 above).
   10.8 % of the failures have a gold turn with no content word in common with the question while its
   neighbour has one.
4. **Speaker names in every turn.** Every turn starts with a speaker name, and questions name people
   ("…Tim give to John…"). Any turn by those two people matches the names. Short, chatty turns such as
   *"Thanks, Nate!"* or *"Yeah, Tim!"* rank high on names alone.
5. **The detail is buried in a long turn.** In 33.2 % of the failures the right turn has ≥ 30 spoken
   words, and one vector for a whole turn averages its topics.
6. **Multi-hop.** 30.1 % of the failures need ≥ 2 turns. Category 1 has the lowest dense hit@1 after
   open-domain: 0.293, against 0.381 for single-hop [diag].

**Verdict: hard for every kind of retriever, hard for keyword matching.**
- BM25 alone reaches hit@1 0.319.
- Dense retrieval alone is not much better (0.365).
- The reranker is what lifts any pipeline to about 0.52–0.53.

What counts as passing, on our report split (this is my judgment, anchored on our own baselines; I have not
compared with published LoCoMo retrieval numbers):

| level | hit@1 after reranking | R@10 after reranking |
|---|---|---|
| weak | below dense + reranker: < 0.51 | < 0.71 |
| typical | 0.52–0.54: every hybrid we built lands here | 0.73–0.75 |
| strong | ≥ 0.60 | ≥ 0.80 |

None of our systems reaches "strong".

---

## 2. LoCoMo, pooled (all 5,882 turns in one memory)

### A. Where it comes from

The same paper and data as section 1. Pooling is **our** variant, not the paper's. An agent's memory holds
everything it has ever seen, not one conversation at a time. Pooling tests whether retrieval survives
distractors from other conversations and a memory ten times as large. In the TPAM phase it also stressed
capacity: more memories per neuron [PDF 3–4].

### B. What it checks

The same as section 1, but the right turn must be found among **all 5,882 turns** of all ten conversations.

### C. What the data looks like

The same turns, questions, categories and evidence as section 1, held in one memory (`bench_data.py:79`). The
right answers are the same; there are only more wrong candidates.

**Two real examples:**

1. *q 416, conversation 4, category 2:* **"When did someone write Joanna a touching letter?"**
   - Right: D18:5 *"Joanna: Yep. Last week, someone wrote me a letter after reading an online blog post I
     made about a hard moment in my life. Their words touched me…"*
   - Plausible wrong, **from a different conversation** (conversation 8): *"Jolene: What touching words!
     Who is this letter from?"* This is what pooled dense ranks first [data].
2. *q 408, conversation 4, category 2:* **"When did Joanna hike with her buddies?"**
   - Right: D14:19 *"Joanna: Yep, I'm hiking with some buddies this weekend…"*
   - Plausible wrong: D11:3 *"Joanna: I went hiking and found some more amazing trails in my town…"*
   - In the pooled dense top 10, turns from other conversations appear at places 6 and 8 (chunks 1302 and
     2967) [perq].

### D. How it's run and scored

The same as section 1: same split, metrics, reranker depth (30), seeds (3) and tests. There is one memory
(`setting = "pooled"`), and its SNN settings were tuned separately on the tuning questions
(`tuning/locomo.json`; group_norm on, gains entity 0.25 / concept 0.15 / population 1, θ = 0.01, SNN RRF
weight 0.5 [T 9]).

### E. How hard it is to pass

| reference point | hit@1 | R@5 | R@10 | source |
|---|---|---|---|---|
| random chance (pick from 5,882 turns) | 0.00027 | 0.00085 | 0.00170 | [data] |
| BM25 | 0.310 | 0.459 | 0.524 | [T 303] |
| dense | 0.359 | 0.550 | 0.642 | [T 304] |
| BM25 + dense (RRF) | 0.358 | 0.533 | 0.640 | [T 305] |
| **ours, no reranker** | 0.360 ± 0.003 | 0.543 ± 0.001 | 0.645 ± 0.001 | [T 306] |
| **ours + reranker (top 30)** | **0.518** ± 0.001 | 0.665 ± 0.002 | 0.727 ± 0.004 | [T 306] |
| BM25 + dense + reranker | 0.527 | 0.667 | 0.731 | [T 305] |
| old TPAM + TF-IDF + reranker (reference) | 0.510 | 0.641 | 0.687 | [T 331] |
| best possible | 1.000 | 0.9933 | 0.9991 | [data] |

Ours + reranker vs BM25 + dense + reranker: hit@1 −0.009 [−0.016, −0.001], p = 0.029; R@5 and R@10 ties
(p 0.61 and 0.41) [T 342–344].

**What makes it hard.** All the traps of section 1, plus small talk that sounds alike across
conversations ("What touching words! Who is this letter from?"). In practice pooling adds little difficulty
for dense retrieval. Its #1 result comes from the wrong conversation for only **33 of 1,152** report
questions [data], and dense hit@1 drops just 0.365 → 0.359 [T 267, 304]. Each conversation's names and
topics keep it mostly apart from the others. Pooling hurt the **old TPAM** far more: 0.510 vs 0.530 hit@1
after reranking [T 294, 331], because its index degrades as more memories share it.

**Verdict: hard, and about as hard as per conversation for BM25 and dense.** It is harder for a
capacity-limited associative memory. Passing levels are the same as section 1, about 0.01 lower.

---

## 3. Full LIMIT (50,000 documents)

### A. Where it comes from

**Paper:** Weller, O., Boratko, M., Naim, I. & Lee, J. *On the Theoretical Limitations of Embedding-Based
Retrieval.* ICLR 2026. arXiv:2508.21038, https://arxiv.org/abs/2508.21038. Data:
github.com/google-deepmind/limit (`data/limit`) [PDF 7, 9].

**Why it was built.** A single-vector retriever scores a document by the dot product u·v. So the matrix of
all query–document scores has rank at most the embedding dimension d. The authors connect this to sign-rank:
for a fixed d, only a limited number of distinct top-k *combinations* of documents can be returned at all.
Even vectors optimised directly on the test set run out of room beyond some number of documents [PDF 7].

LIMIT turns this into a task that is trivially easy in language but needs many combinations:
- every query has exactly two relevant documents;
- the relevant pairs cover almost every pair of a small set of documents.

It is meant to show that state-of-the-art embedding models score very low while a keyword method (BM25)
does well. A follow-up (Archish S et al. 2026, arXiv:2603.29519) argues that dimension alone does not
explain all of it. Domain shift and the mismatch between embedding similarity and relevance also matter.
We treat the cause as an open question [PDF 7].

### B. What it checks

Can the retriever return **exactly the right pair of documents** for a simple attribute query ("Who likes
X?"), when the right pairs form nearly every possible combination of 46 documents, hidden among 49,954
distractors?

### C. What the data looks like

| | count | source |
|---|---|---|
| documents | 50,000; mean 74.9 words (56–97); 45 liked items each | [data] |
| queries | 1,000: "Who likes ⟨item⟩?" | [data] |
| right documents per query | exactly 2 (all 1,000 queries) | [data] |
| documents that are ever right | **46** (chunk_ids 0–45); the other 49,954 are never right | [data] |
| distinct right pairs | 1,000 of the C(46, 2) = 1,035 possible pairs, none repeated | [data] |
| documents listing the query's exact item | exactly the 2 right ones, for all 800 report queries | [data] |

**Two real examples:**

1. *q 3:* **"Who likes Holland Lops?"**
   - Right: *Julia Matsil* and *Olinda Posso*: two of the 46 documents, each listing "Holland Lops" among
     45 items.
   - Plausible wrong: *Raegan Lops* or *Holland Cap*, people whose **names** contain a word of the item.
     Dense returns Holland Cap, Lorna Croegaert, Holland Shagoury, Holland Capuchino first [perq].
2. *q 515:* **"Who likes Cinnamon Rolls?"**
   - Right: *Kanye Goehner* (Cinnamon Rolls is item 1 of 45) and *Saniyah Jankowski*.
   - Plausible wrong: **Cinnamon Mickles**, whose name is "Cinnamon" and whose list has Swiss Rolls,
     Pancakes and Shortbread, but not Cinnamon Rolls. Dense ranks it first with cosine 0.616; Kanye Goehner
     is at rank 1,032 (0.536) [diag].

### D. How it's run and scored

**From query to retrieval task.**
- `hybrid_memory/bench_data.py:84` `limit()` loads `work_limit/`. These are made by
  `hybrid_memory/prepare_sources.py` from the downloaded `data/limit`; one chunk is one document, and its
  dia_id is the person's name.
- The evidence of a query (two names) becomes two chunk_ids (lines 88–91).
- There is one memory with all 50,000 documents.

**Tuning / report split.**
- `work_limit/split.json`: 200 random tuning queries (seed 0) and 800 report queries.
- The report queries are also split into halves learn_A / learn_B (seed 1) for the learning test.
- Random rather than structured, because LIMIT's queries are interchangeable.

**Metrics** (`ks = (2, 10, 100)`, `bench_data.py:96`):
- **recall@k** = right documents in the top k / 2.
- **recall@2 is the headline**: a perfect system puts both right people in the first two places.

*Worked example*, q 3 [perq]:

| method | top 4 | recall@2 | recall@10 | recall@100 |
|---|---|---|---|---|
| BM25 | **Olinda Posso, Julia Matsil**, Raegan Lops, Holland Cap | 2/2 = **1.0** | 1.0 | 1.0 |
| dense | Holland Cap, Lorna Croegaert, Holland Shagoury, Holland Capuchino; neither right person in the top 100 | **0** | 0 | 0 |
| ours, no reranker | **Julia Matsil, Olinda Posso**, Holland Cap, Holland Shagoury | **1.0** | 1.0 | 1.0 |
| ours + reranker | Raegan Lops, **Julia Matsil**, Holland Cap, Holland Campochiaro | 1/2 = **0.5** | 1.0 | 1.0 |

In the last row the reranker moved a person *named* "Lops" above a right answer.

**With and without the reranker.**
- Each retriever contributes its top 100 to RRF (`n_each = 100`).
- The top **100** go to the cross-encoder, with max_length 512 because LIMIT documents are long.
- 345,485 of the 607,629 full-LIMIT reranker scores were computed on a Colab GPU with the same model and
  checked against the laptop on 500 pairs: max difference 1.5e-5 (`docs/HYBRID_RESULTS.md` §10).

**Seeds and significance.** 3 SNN seeds (`results/limit_results.json`) and the same three tests as LoCoMo
(`results/limit_perq_tests.json`).

### E. How hard it is to pass

| reference point | R@2 | R@10 | R@100 | source |
|---|---|---|---|---|
| random chance (pick from 50,000) | 0.00004 | 0.0002 | 0.002 | [data]: k / 50,000 |
| BM25 | 0.925 | 0.947 | 0.963 | [T 142] |
| dense (BGE-large) | 0.005 | 0.016 | 0.034 | [T 143] |
| BM25 + dense (RRF) | 0.419 | 0.931 | 0.958 | [T 144] |
| **ours, no reranker** | **0.966** ± 0.001 | 0.988 ± 0.000 | 0.999 ± 0.000 | [T 145] |
| **ours + reranker (top 100)** | 0.726 ± 0.000 | 0.929 ± 0.000 | 0.999 ± 0.000 | [T 145] |
| BM25 + dense + reranker | 0.720 | 0.914 | 0.958 | [T 144] |
| SNN alone, all groups | 0.995 | 0.995 | 0.996 | [T 146] |
| SNN entity group only (keyword-like) | 0.996 | 0.996 | 0.996 | [T 149] |
| SNN population group only (sees only the embedding) | 0.004 ± 0.001 | 0.010 | 0.032 ± 0.002 | [T 147] |
| best possible | 1.000 | 1.000 | 1.000 | every right document exists and lists the item |

Paired tests, report split:
- Ours + reranker vs BM25 + dense + reranker: R@2 +0.006 [+0.003, +0.011], p = 0.008; R@10 +0.015; R@100
  +0.041 (both p < 0.001) [T 170–172].
- Without the reranker: R@2 +0.547 [T 173].
- Population-only vs dense: R@2 −0.001 (p = 0.76), R@100 −0.001 (p = 0.65), a tie [T 176, 178].

**What makes it hard:**

1. **One vector must hold about 45 items.** For Geneva Durben (LIMIT-small, 45 items), her document
   embedding scores 0.501 on average against "Who likes ⟨one of her items⟩?" and 0.481 against items she
   lacks: a gap of 0.020. A one-item version of the same document has a gap of 0.352
   (`docs/EMBEDDER_EXPLAINED.md` B5).
   - On full LIMIT the right document's median dense rank is **5,445** [diag].
   - Only 0.037 separates the right document from an average one in cosine (0.508 vs 0.471).
2. **Names that look like attributes.** 883 of the 50,000 people have a name that contains a word used as
   an item somewhere [data]. In 147 of the 800 report queries, a word of the item is also part of some
   person's name ("Holland Lops" → Holland Cap, Raegan Lops) [data].
   - This trap catches dense retrieval (q 3, q 515).
   - It also catches the **cross-encoder**, which is why reranking drops our R@2 from 0.966 to 0.726
     [T 145].
   - It even catches BM25 partly: a two-word item can be half-matched by a name, which is part of BM25's
     7.5 % miss.
3. **Similar items.** Dense prefers a document with a related item to one with the exact item: "Beavers" →
   a list starting with River Otters; "Refrigerators" → Washing Machines [diag].
4. **A haystack.** 49,954 documents are never right, but each looks exactly like the right ones.

**Verdict:**
- **Very hard for single-vector embeddings.** Dense R@100 is 0.034.
- **Easy for keyword matching.** The query's exact item occurs in exactly the two right documents, and BM25
  reaches R@2 0.925.
- **Medium for cross-encoders,** which are fooled by names.

Passing levels for R@2 (my judgment):

| level | R@2 | example |
|---|---|---|
| strong | ≥ 0.95 | ours 0.966, SNN alone 0.995 |
| typical, keyword level | about 0.90 | BM25 0.925 |
| weak | < 0.5 | BM25 + dense with plain RRF, 0.419: adding a bad dense list to a good keyword list halves R@2 |

A system that *only* sees the embedding (dense, or our population-only SNN) should be expected to fail. That
is the paper's point, and our population-only ablation confirms it (0.004).

---

## 4. limit-small (46 documents)

### A. Where it comes from

The same paper and repository as full LIMIT (`data/limit-small`) [PDF 7]. The authors provide it as the
version **without distractors**: only the 46 documents that are ever relevant. It isolates the core
difficulty, fitting nearly every pair of 46 documents into one embedding space, from the needle-in-a-haystack
part.

### B. What it checks

Given "Who likes X?", can the retriever put the two right people **first and second** among 46 documents,
where nearly every pair of those documents is the right answer to some query?

### C. What the data looks like

| | count | source |
|---|---|---|
| documents | 46; mean 73.1 words (63–84); 45 items each | [data] |
| queries | 1,000 (the same queries as full LIMIT, in a different order) | [data] |
| right documents per query | exactly 2; all 46 documents are right for some queries | [data] |

**Two real examples** (question indices of `work_limit_small/questions.json`; wrong answers = dense #1 [diag]):

1. *q 304:* **"Who likes Remote Controls?"**
   - Right: *Bronson Saelee* and *Georgette Cagna*. Both lists contain "Remote Controls"; Georgette Cagna's
     dense rank is 20 of 46.
   - Plausible wrong: *Eustace Comment* (dense #1, cosine 0.504 vs 0.468), whose list has Electrical
     Engineering, Tablets and Desks: gadget-like, but no remote controls.
2. *q 520:* **"Who likes Honeydew Melons?"**
   - Right: *Ruby Gaskin* (dense rank 24) and *Vinie Relford*.
   - Plausible wrong: *Herminia Caranto* (dense #1, 0.549 vs 0.490): Hot Chocolate, Fiddle Leaf Figs,
     Coriander, Donuts. Food-heavy, but no melon.

### D. How it's run and scored

The same code, split sizes (200 tune / 800 report, `work_limit_small/split.json`), metrics, seeds (3) and
tests as full LIMIT (`bench_data.load("limit_small")`).

**Important:**
- **recall@2 is the only meaningful metric here.** With 46 documents, recall@100 is 1.0 for any method,
  even random, and recall@10 is easy (random gets 0.217).
- **The reranker depth (100) is larger than the memory (46).** The reranker therefore always sees all 46
  documents, and its order replaces whatever the retrievers did. That is why every reranked R@2 is the same
  0.981 [T 18–23]: those columns measure the cross-encoder alone, not our system.

### E. How hard it is to pass

| reference point | R@2 | R@10 | R@100 | source |
|---|---|---|---|---|
| random chance (pick from 46) | 0.0435 | 0.217 | 1.000 | [data]: k / 46 |
| BM25 | 0.991 | 1.000 | 1.000 | [T 18] |
| dense | 0.166 | 0.487 | 1.000 | [T 19] |
| BM25 + dense (RRF) | 0.477 | 0.899 | 1.000 | [T 20] |
| **ours, no reranker** | **0.993** ± 0.000 | 0.999 | 1.000 | [T 21] |
| **ours + reranker** (= reranker over all 46) | 0.981 | 1.000 | 1.000 | [T 21] |
| SNN alone, all groups | 0.999 | 0.999 | 1.000 | [T 22] |
| SNN population only | 0.145 ± 0.004 | 0.432 ± 0.003 | 1.000 | [T 23] |
| best possible | 1.000 | 1.000 | 1.000 | |

Paired tests:
- Ours vs BM25 + dense, no reranker: R@2 +0.516 [+0.494, +0.539], p < 0.001 [T 49].
- Population-only vs dense: R@2 −0.020 [−0.035, −0.006], p = 0.007 [T 52].

**What makes it hard.** The same "one vector, 45 items" problem as full LIMIT, without the haystack:
- dense still gets the pair right only 16.6 % of the time;
- in 82.0 % of queries the best right document scores below the best wrong one [diag].

The name trap is weaker here: only 46 names, and the reranker reaches 0.981. Without the BGE query prefix,
dense falls to 0.041 R@2 (`docs/EMBEDDER_EXPLAINED.md` A3).

**Verdict: hard for single-vector embeddings, easy for keyword matching and cross-encoders.**

Passing levels for R@2:

| level | R@2 |
|---|---|
| strong | ≥ 0.98 |
| typical, keyword level | about 0.99 (BM25) |
| weak | < 0.5 |

Anything that sees only the embedding stays near 0.15. This is the clean demonstration of the embedding
limit; full LIMIT adds the haystack.

---

## 5. The synthetic TPAM capacity test (`capacity_experiment.py`)

**Status.** The script is **not in the project folder** (`CLAUDE.md`, "NOT present"). Its results exist only
as a table in the project summary [PDF 2–3]. The numbers below are quoted from there. The noise model,
pattern generator and query construction cannot be checked, so sections C–D are thinner than for the other
benchmarks.

### A. Where it comes from

It is modelled on the **capacity experiment** of Frady, E. P. & Sommer, F. T. (2019). *Robust computation
with rhythmic spike patterns.* PNAS. arXiv:1901.07718, https://arxiv.org/abs/1901.07718 [PDF 1–2]. That
experiment used 400 neurons, 100 random patterns and 10 % active neurons. It showed that sparse TPAM recalls
from partial cues and stores more patterns than classic Hopfield and dense phasor networks [PDF 2].

Capacity tests exist because every associative memory has a load beyond which stored patterns interfere
(crosstalk) and recall collapses. We ran our own version to check that our TPAM implementation behaves as the
paper describes before using it on text.

### B. What it checks

Store M random patterns (keys) in a network of N neurons. From a noisy version of one stored item, can the
memory return that exact item first (hit@1)? And at what load does it break?

### C. What the data looks like

From the summary [PDF 2–3]:
- synthetic **384-dimensional embeddings**;
- 400, 800 or 1,600 stored memories;
- networks of 500, 1,000 or 2,000 neurons;
- **200 noisy queries per point**;
- exactly one right answer per query: the stored original.

Each key has 20 active neurons out of N [PDF 2]. There are no real-language examples; the data is random
vectors.

### D. How it's run and scored

- Metric: hit@1 over the 200 queries per point.
- No tuning / report split, no seeds or significance tests reported.
- Cosine search on the same vectors is the reference.

### E. How hard it is to pass

hit@1 [PDF 3]. The load is memories × 20 / neurons: how many keys share each neuron on average.

| stored memories | 500 neurons | 1,000 neurons | 2,000 neurons | cosine | load at 500 / 1,000 / 2,000 neurons |
|---|---|---|---|---|---|
| 400 | 1.00 | 1.00 | 1.00 | 1.00 | 16 / 8 / 4 |
| 800 | 0.89 | 1.00 | 1.00 | 1.00 | 32 / 16 / 8 |
| 1,600 | 0.21 | 0.92 | 1.00 | 1.00 | 64 / 32 / 16 |

- Random chance is 1/M: 0.0025, 0.00125 and 0.000625.
- The ceiling is 1.0, which cosine reaches everywhere.
- Rule of thumb from these numbers [PDF 3]: accurate up to about 16 keys per neuron, failing around 32,
  collapsed at 64.

**Verdict: easy for cosine search; a stress test for associative memories.** Passing means 1.00 at the
intended load. It says nothing about language: it showed the implementation was sound, and that real-text
failures later had other causes (embeddings, the index) [PDF 3–4].

---

## Comparison of all benchmarks

| benchmark | size | what it tests | hardest part | our best score (report split) | difficulty for dense | difficulty for keyword |
|---|---|---|---|---|---|---|
| LoCoMo, per conversation | 10 memories of 369–689 turns; 1,152 report questions | find the answering turn in a long chat | other wording, dates in session headers, meaning in the previous turn | hit@1 0.521 / R@10 0.732 with reranker (BM25 + dense + reranker: 0.532 / 0.738) [T 268–269] | hard (hit@1 0.365) | hard (0.319) |
| LoCoMo, pooled | 1 memory of 5,882 turns | the same, among all conversations | the same, plus cross-conversation look-alikes | hit@1 0.518 / R@10 0.727 with reranker [T 306] | hard (0.359) | hard (0.310) |
| Full LIMIT | 50,000 documents; 800 report queries; 2 right each | return the exact right pair | 45 items per vector; names that look like items; haystack | R@2 0.966 without reranker; SNN alone 0.995 [T 145–146] | very hard (R@2 0.005, R@100 0.034) | easy (0.925) |
| limit-small | 46 documents; 800 report queries | the same, without distractors | 45 items per vector; almost every pair is an answer | R@2 0.993 without reranker; SNN alone 0.999 [T 21–22] | hard (0.166) | easy (0.991) |
| TPAM capacity test | 400–1,600 random patterns; 500–2,000 neurons | associative-memory capacity | crosstalk at > 16 keys per neuron | TPAM 1.00 up to load 16, 0.21 at load 64 [PDF 3] | easy (cosine 1.00) | not applicable |

**What the benchmarks say together about the hybrid SNN memory:**
- **LIMIT.** The SNN memory solves LIMIT, where single-vector embeddings fail completely: R@2 0.995 alone,
  0.966 in the pipeline, against 0.005 for dense. But the ablations show the gain comes entirely from its
  entity neurons (0.996), which act like exact keyword matching. The part that sees only the embedding (the
  population code) ties or trails dense on every benchmark (0.004 vs 0.005 on LIMIT; significantly worse on
  limit-small and LoCoMo). So the results do not show an escape from the embedding limit through the spiking
  code itself.
- **LoCoMo.** Questions there need wording-, context- and date-aware matching, which neither keywords nor
  embeddings provide. The SNN adds nothing after reranking (hit@1 −0.011, p = 0.005), and every pipeline we
  built stops near 0.53 hit@1.
- **Overall.** The memory is a sound, pointer-based retrieval unit that is robust on combination-heavy,
  keyword-friendly data. The next real gains on conversational memory must come from what is put into each
  chunk (dates, speaker, previous turn) rather than from the retriever's architecture.

---

## Appendix: how the [data] numbers were computed

Run from the project folder (Python). These are not saved as a project file; the formulas are short enough
to recheck.

```python
from hybrid_memory import bench_data
ds = bench_data.load("locomo")                      # or "limit", "limit_small"
for s in ds.settings["per_conversation"]:           # "pooled" / "limit" for the others
    n = len(s.chunk_ids)
    for q in s.q_index:
        if s.split[q] != "report": continue
        g = len(s.gold[q])
        random_hit1 = g / n                         # chance that a random first pick is right
        random_recall_k = min(k, n) / n             # expected share of the gold in a random top k
        ceiling_recall_k = min(k, g) / g            # the best any ranking can score
# averaged over questions
```

- **Pooled #1 from another conversation:** argmax of the cosine over all 5,882 turns, compared with the
  question's conversation.
- **LIMIT structure:** gold pairs counted from the evidence lists. The documents listing an item were found
  by parsing "Name likes A, B, … and Z." For names that look like items, a word of a person's name was
  matched against the words of all items.
