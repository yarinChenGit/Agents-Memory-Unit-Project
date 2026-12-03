# The embedder, explained and measured

How BGE-large-en-v1.5 turns our texts into vectors, why dense retrieval does badly on our questions, and
what could make it better. This document only explains and measures. It changes no code except that it
adds one read-only script, `hybrid_memory/embed_diag.py`.

**Where the numbers come from.** Every measured number comes from one of these commands, run on
2026-12-03 on the laptop CPU (encoder limited to 2 threads). The printouts are not saved in the project,
so rerun the command to see the full output.

| Command | What it measures | Time |
|---|---|---|
| `python -m hybrid_memory.embed_diag model` | architecture, tokens, pooling check, token lengths | 16 s |
| `python -m hybrid_memory.embed_diag cos locomo` | cosine distributions, 10 failures, failure types | 2 s |
| `python -m hybrid_memory.embed_diag cos limit_small` | the same for LIMIT-small (46 documents) | 2 s |
| `python -m hybrid_memory.embed_diag cos limit` | the same for full LIMIT (50,000 documents), 5 failures | ~5 s |
| `python -m hybrid_memory.embed_diag prefix locomo` | questions re-encoded **without** the query prefix | 135 s |
| `python -m hybrid_memory.embed_diag prefix limit` | the same, scored on full LIMIT and LIMIT-small | 69 s |
| `python -m hybrid_memory.embed_diag limitdoc` | one LIMIT document against the questions for its own items | 18 s |
| `python -m hybrid_memory.embed_diag ideas` | cheap fixes that change only the vectors, tuned on conversations 1–3 | 2 s |

Model facts that are not measured come from the model's own files in the local Hugging Face cache
(`~/.cache/huggingface/hub/models--BAAI--bge-large-en-v1.5/snapshots/d4aa69…/`): `config.json`,
`1_Pooling/config.json`, `modules.json`, `sentence_bert_config.json`, `tokenizer_config.json` and
`README.md`. Line numbers below refer to that README.

**Sanity check.** The script reproduces the benchmark's dense numbers exactly:
- LoCoMo per conversation: hit@1 0.365, R@10 0.661 (`docs/HYBRID_TABLES.md` line 267);
- LIMIT-small: R@2 0.166 (line 19);
- full LIMIT: R@2 0.005 (line 143).

It also re-encodes texts and compares them with the stored vectors:
- one LoCoMo turn: max difference 5.96e-08;
- 32 LoCoMo questions: 7.45e-08;
- 32 LIMIT questions: 2.98e-07;
- the Geneva Durben document: 4.94e-08.

So every stored vector used here is exactly what this model, with these settings, produces now.

---

## In plain language

**What the embedder does.** It reads a piece of text and writes down 1,024 numbers that describe what the
text is *about*. It is a large neural network (335 million learned numbers). It was trained on hundreds of
millions of pairs such as "a question and the passage that answers it". During training it was rewarded for
giving the two texts of a pair similar numbers, and for giving texts that do not belong together different
numbers. After enough of this, texts about the same thing end up with similar numbers, even when they use
different words.

**How dense retrieval uses it.** Every stored chunk has its 1,024 numbers. A question gets its own 1,024
numbers. We return the chunks whose numbers are most similar to the question's. "Most similar" is measured
by cosine similarity, a score from −1 to 1.

**Why it often fails on our data:**

1. **The scores are bunched together.**
   - LoCoMo: a question scores about 0.49 against a random turn of the conversation, 0.67 against the right
     turn, and 0.69 against the best *wrong* turn.
   - The winner is decided by differences of about 0.02. In 63.5 % of LoCoMo questions, some wrong turn
     beats every right one.
2. **One vector holds one topic, not one fact.** The embedder captures what a turn is *about*: hiking,
   books, dogs. Many of our questions ask for a *detail*: which book, which day, what exactly was agreed.
   Several turns of a conversation share the topic, and the one with the most on-topic wording wins.
3. **The answer is often not in the turn at all:**
   - The date is in the session header, which our turns never contain.
   - The meaning can be in the previous turn. "Yeah, good idea! I'll give it a try." only makes sense
     after the suggestion it answers.
4. **On LIMIT, one vector cannot hold "this person likes 45 things".**
   - A document that lists one liked item scores 0.743 against "Who likes Quokkas?" and 0.391 against
     questions about items it does not contain.
   - With all 45 items in the list, the same two numbers are 0.501 and 0.481. The gap shrinks from 0.352 to
     0.020: the vector becomes "a person who likes lots of things", which is about equally close to every
     "Who likes X?".
   - Among 50,000 such documents, the right one ranks around 5,000th (median 5,445).

**What could help** (section B6):
- **Keep the query prefix.** It matters a lot on LIMIT-small (R@2 0.166 with it, 0.041 without) and makes
  no difference on LoCoMo.
- **Mix each turn's vector with its neighbours' vectors.** On the held-out conversations this raises
  R@10 from 0.661 to 0.690 but lowers hit@1 from 0.365 to 0.342.
- **Things that need re-embedding** (not run here, because of the "nothing long" rule):
  - put the session date, the speaker and the previous turn into each chunk's text;
  - embed long turns sentence by sentence;
  - keep photo captions apart;
  - for LIMIT-style lists, give each item its own vector (the SNN's entity group already does this).

---

# Part A: how the embedder works, step by step

## A1. What BGE-large-en-v1.5 is

**Architecture** (measured by `embed_diag model`; agrees with `config.json`):

| | value |
|---|---|
| network | `BertModel` (BERT-large shape), encoder only |
| layers | 24 transformer layers |
| hidden size | 1,024 numbers per token |
| attention heads | 16 per layer (64 numbers each) |
| feed-forward size | 4,096 |
| vocabulary | 30,522 WordPiece tokens, lowercased (`do_lower_case: true`) |
| maximum length | 512 tokens (`max_position_embeddings`, `max_seq_length`) |
| parameters | **335,141,888** (counted by the script) |
| weights file | `model.safetensors`, 1,340,616,616 bytes (float32: 4 bytes per parameter) |
| pipeline | `modules.json`: Transformer → Pooling → Normalize |
| pooling | **CLS** (`1_Pooling/config.json`: `pooling_mode_cls_token: true`, mean pooling off) |
| output | 1,024 numbers, unit length |

**How it was trained.** The model card (README) says:
- "We pre-train the models using retromae and train them on large-scale pairs data using contrastive
  learning" (lines 3029–3032).
- The fine-tuning temperature was 0.01 (line 2720).
- v1.5 was released "to alleviate the issue of the similarity distribution, and enhance its retrieval
  ability without instruction" (line 2651).

The fuller recipe is in the BGE paper (Xiao et al. 2023, *C-Pack*, arXiv:2309.07597). It is summarised here
from that paper, not checked in this session:

1. **Pre-training (RetroMAE).** The network learns to rebuild a masked sentence from its [CLS] vector. This
   teaches it to squeeze a whole text into that one vector. A pre-trained-only model cannot yet be used
   for similarity (README line 3032).
2. **General contrastive fine-tuning.** It is trained on a very large set of naturally paired texts (title
   and body, question and answer, query and clicked passage), with very large batches.
3. **Task fine-tuning.** It is trained on labelled retrieval data with mined "hard negatives" (wrong
   passages that look right), and with the query instruction added to the queries.

**What contrastive learning means.** Each training step takes a batch of pairs (question qᵢ, right passage
pᵢ). Every other passage in the batch serves as a wrong answer. The loss for question i is

```
loss_i = −log( exp(cos(qᵢ,pᵢ)/T) / Σⱼ exp(cos(qᵢ,pⱼ)/T) ),   T = 0.01
```

In words: give the right passage a much higher cosine than every wrong one. Because T is tiny, a difference
of 0.05 in cosine becomes a factor of e⁵ ≈ 150 in the softmax.

A tiny example. Take one question and three passages with cosines 0.80 (right), 0.75 and 0.60 (wrong):
- the softmax shares are e^80 : e^75 : e^60, or about 0.993 : 0.007 : 0.000;
- the loss is −ln 0.993 ≈ 0.007, which is almost done;
- if the 0.75 passage were the right one, the loss would be −ln 0.007 ≈ 5.0, and the gradient would pull
  that passage's vector towards the question and push the 0.80 one away.

**Why this makes similar meanings close.** The network has to solve this for hundreds of millions of pairs
with one fixed set of weights. The cheapest way to do that is to give the same direction to anything that
tends to answer the same kind of question: "dog", "pup", "puppy" and "a photo of two dogs" all point the
same way. That is why dense retrieval finds matches with different wording, which BM25 cannot do.

**What it does not learn.** It also learns what the training pairs did *not* ask for. Web question–passage
pairs rarely depend on who said something, on a date that is not in the text, or on picking one item out of
a 45-item list. Section B shows these are exactly the cases where it fails here.

## A2. From text to vector, with real examples

Every step below is what `SentenceTransformer.encode` does. The token lists were printed by
`embed_diag model`.

**Step 1: lowercase and split into WordPiece tokens.** Known words stay whole. Rare words are split into
known pieces, and a piece marked `##` continues the previous one. [CLS] is added at the start and [SEP] at
the end.

*LoCoMo turn, chunk 100* (`D6:9`, 171 characters → **40 tokens**):
```
[CLS] caroline : i ' ve got lots of kids ' books - classics , stories from different cultures ,
educational books , all of that . what ' s a favorite book you remember from your childhood ? [SEP]
```

*LoCoMo question 0 with the prefix* (105 characters → **21 tokens**):
```
[CLS] represent this sentence for searching relevant passages : when did caroline go to the lgbt ##q
support group ? [SEP]
```

*LIMIT document "Geneva Durben"* (573 characters → **152 tokens**; shown up to "creativity", the full
list is in the `embed_diag model` output):
```
[CLS] geneva du ##rb ##en likes quo ##kka ##s , river otter ##s , tap ##irs , as ##ym ##metry , snow
leopard ##s , hydra ##nge ##as , cr ##oche ##ting , symphonies , bass ##oons , pang ##olin ##s , lime ##s ,
mosaic , creativity , ... , cards against humanity and elm trees . [SEP]
```
The name becomes `geneva du ##rb ##en` and the animal becomes `quo ##kka ##s`. The model has no word for
these; it has to build their meaning from the pieces.

**Step 2: the 512-token limit.** `max_seq_length` is 512, counting [CLS] and [SEP]. A longer text is
truncated silently: tokens after position 511 are dropped with no warning, and that part of the text has
no effect on the vector. **In our data nothing is cut:**

| texts | tokens: min | median | p99 | max | over 512 |
|---|---|---|---|---|---|
| LoCoMo turns (5,882) | 6 | 33 | 91 | 121 | 0 |
| LoCoMo questions + prefix (1,536) | 14 | 21 | 31 | 40 | 0 |
| LIMIT documents (50,000) | 133 | 161 | 177 | 190 | 0 |

The limit would matter only if we stored long chunks, such as whole sessions or `ingest_file` paragraphs
from long documents.

**Step 3: token vectors.** Each token id is looked up in a 30,522 × 1,024 table. A position vector (for
positions 0–511) and a segment vector are added. The result is one 1,024-number vector per token.

**Step 4: 24 transformer layers.** In each layer, self-attention lets every token's vector take in
information from every other token. Each of the 16 heads learns its own notion of "which tokens matter to
me". A feed-forward network (1,024 → 4,096 → 1,024) then transforms each token's vector on its own. After
24 layers, each token's vector describes that token *in context*.

**Step 5: pooling, one vector per text.** BGE uses **CLS pooling**: it keeps only the final vector of the
[CLS] token and ignores the others. Pre-training and fine-tuning both taught the model to collect the whole
text's meaning in that one position. Measured on chunk 100:
- the [CLS] vector before normalisation has length 18.216;
- the cosine between [CLS]/|[CLS]| and `model.encode` is **1.000000**, so it is exactly what we store;
- mean pooling (the average of all token vectors) would give a different vector (cosine 0.956 with the one
  we store). That would be a different, untrained embedding, so do not swap it in.

**Step 6: normalise.** The `Normalize` module, plus `normalize_embeddings=True` in our scripts, divides the
vector by its length, so every stored vector has length 1. The first six numbers of chunk 100's vector are
−0.0026, −0.0226, 0.0104, 0.0748, 0.0138, −0.0361. Each number means nothing on its own; only directions
and angles between vectors carry meaning.

**Step 7: store.** Vectors are written as float32 rows: chunks first, then questions
(`work*/emb.f32`). Dense scoring converts them to float64 (`hybrid_memory/dense.py:25`) because near-ties
flip order in float32.

## A3. The query prefix

Questions are encoded as `"Represent this sentence for searching relevant passages: " + question`.
Documents get nothing.
- Code: `Embed_modeles/embed_model.py:36-37`, `hybrid_memory/embed_resumable.py:55-56` and `:77`,
  `hybrid_memory/learning.py:85` (paraphrases).
- The model card says to add it to queries and never to passages (README line 2690). Short queries benefit
  most (line 2741). v1.5 needs it less than v1 (lines 2736–2738), and you should "choose the setting that
  achieves better performance on your task" (line 2742).

**Why questions get it.** Retrieval is *asymmetric*: a 6-word question and a 30-word answer are different
kinds of text. Without a marker, the model would place "Who likes Quokkas?" near other short questions
about quokkas. In the third training stage the queries carried this instruction. The model therefore learned
that a text starting with it should be placed where its *answers* are, not where similar questions are.

**What happens without it** (measured, `embed_diag prefix`). Only the report questions were re-encoded; the
chunk vectors are unchanged.

| data (report questions) | metric | with prefix | without | cos(with, without), mean |
|---|---|---|---|---|
| LoCoMo per conversation (1,152) | hit@1 / R@5 / R@10 | 0.365 / 0.568 / 0.661 | 0.361 / 0.570 / 0.662 | 0.969 |
| LIMIT-small (800) | R@2 / R@10 | **0.166 / 0.487** | **0.041 / 0.207** | 0.933 |
| full LIMIT (800) | R@2 / R@10 / R@100 | 0.005 / 0.016 / 0.034 | 0.005 / 0.014 / 0.036 | 0.933 |

On LoCoMo the prefix makes no difference. LoCoMo questions are full sentences that share topic words with
their answers. On LIMIT-small it quadruples R@2. "Who likes Turmeric?" without the prefix is a short
question about turmeric. With the prefix it is a request for a passage in which someone likes turmeric. On
full LIMIT dense is near zero either way (section B5 explains why).

## A4. Cosine similarity: what the number means here

For unit vectors, cosine = dot product = cos(angle between them):
- 1 means the same direction;
- 0 means unrelated in the geometric sense (at right angles);
- −1 means opposite.

**BGE vectors are not spread over all directions.** They all sit in a fairly narrow cone. Two texts that
have nothing to do with each other still score about 0.4–0.5. So on this model **0.5 means "unrelated"**,
not "half related". The model card warns about this: v1 put almost everything in [0.6, 1] (lines 2718–2727),
and v1.5 is "more reasonable" but still not centred on 0.

Measured typical values (`embed_diag cos`; report questions; "random" = 5 random non-gold chunks per
question):

| pair | LoCoMo (per conv) | LIMIT-small | full LIMIT |
|---|---|---|---|
| question vs a random wrong chunk: mean (p10–p90) | 0.486 (0.380–0.584) | 0.475 (0.424–0.525) | 0.471 (0.422–0.518) |
| question vs the right chunk (best of the golds) | 0.666 (0.575–0.752) | 0.513 (0.465–0.559) | 0.508 (0.460–0.555) |
| question vs the best wrong chunk | 0.691 (0.630–0.753) | 0.541 (0.504–0.577) | 0.605 (0.560–0.645) |

Read across the LoCoMo column:
- related pairs score about 0.67, unrelated ones about 0.49;
- the best wrong turn in the conversation scores 0.69, higher than the right one on average.

On LIMIT the right document is barely above a random one (0.51 vs 0.47).

## A5. Where the embeddings are made and used in our code

**Made:**

| file:line | what |
|---|---|
| `Embed_modeles/embed_model.py:28-50` | LoCoMo (`work/`) and LIMIT-small (`work_limit_small/`): `SentenceTransformer(BAAI/bge-large-en-v1.5)`, `batch_size=16`, `normalize_embeddings=True`, prefix on questions (lines 36–37); writes `emb.f32` and `emb_bge-large-en-v1.5.f32` |
| `hybrid_memory/embed_resumable.py:34-94` | full LIMIT (`work_limit/`): the same settings in blocks of 512 with resume; the prefix is added at line 77 |
| Colab | the full-LIMIT file actually used was made on a Colab GPU with the same settings and checked against the laptop: 13,312 rows match to 6.6e-7 (`docs/HYBRID_RESULTS.md` lines 361–363). The Colab cell itself is not saved in the project. |
| `hybrid_memory/learning.py:69-90` | paraphrase questions for the learning test, with the prefix (line 85) → `paraphrases_emb.f32` |
| `hybrid_memory/memory_unit.py:145` | a live query without a vector calls `embed_fn([text], True)`, where `True` means "this is a query, add the prefix" |

**Used:**

| file:line | how |
|---|---|
| `hybrid_memory/bench_data.py:53` `_load` | reads `emb.f32`; rows = chunks, then questions |
| `hybrid_memory/embedding_store.py:16, 37` | `EmbeddingStore`: row = chunk_id; `from_work` loads `emb.f32` |
| `hybrid_memory/dense.py:25` `scores` | **dense retrieval**: cosine in float64 |
| `hybrid_memory/snn_memory.py:155` `_norm` | the SNN subtracts the mean of the stored chunks (*centring*), then renormalises |
| `snn_memory.py:161` `population_code` | **population group**: centred vector → sparse random ±1 projection to `n_pop` neurons → keep the `pop_k` strongest (k-WTA) → scale to [0, 1] |
| `snn_memory.py:175, 189` | **concept group**: spherical k-means prototypes on the chunk vectors; each chunk connects to its 3 nearest |
| `snn_memory.py:293-297` `encode_query` | a question's vector drives the population and concept neurons |
| `hybrid_memory/memory_unit.py:170-174` | **context embedding**: the mean of the returned hits' vectors, weighted by softmax(reranker score), then L2-normalised |
| `locomo_benchmark.py` (root) | TPAM and the cosine baselines (reference rows only) |

The population and concept groups therefore inherit every weakness described in Part B. That is consistent
with the earlier results: the population group never beat dense (`docs/HYBRID_RESULTS.md`).

---

# Part B: why dense retrieval fails on our questions, measured

## B1. Cosine distributions

Dense ranks inside one conversation for LoCoMo, and inside all documents for LIMIT. Only report questions
are used: LoCoMo conversations 4–10, and the 800 LIMIT report queries.
- A **failure** is hit@1 = 0 on LoCoMo, or R@2 < 1 on LIMIT (both golds must be in the top 2).
- "Best right answer" is the gold chunk with the highest cosine.
- p10 and p90 are the 10th and 90th percentiles.

| | LoCoMo | LIMIT-small | full LIMIT |
|---|---|---|---|
| report questions | 1,152 | 800 | 800 |
| failures | 732 (hit@1 0.365) | 771 (R@2 0.166) | 799 (R@2 0.005) |
| cos(question, best right answer): mean / median | 0.666 / 0.669 | 0.513 / 0.513 | 0.508 / 0.507 |
| cos(question, right answers, all golds): mean / median | 0.655 / 0.654 | 0.497 / 0.496 | 0.491 / 0.490 |
| cos(question, dense #1): mean / median | 0.707 / 0.709 | 0.544 / 0.545 | 0.605 / 0.606 |
| cos(question, best wrong chunk): mean / median | 0.691 / 0.692 | 0.541 / 0.541 | 0.605 / 0.605 |
| cos(question, average chunk in the memory): mean | 0.485 | 0.475 | 0.471 |
| **best right answer below the best wrong one** | **0.635** (732 / 1,152) | **0.820** (656 / 800) | **0.994** (795 / 800) |
| share of gold chunks below the best wrong one (averaged over questions) | 0.677 | 0.892 | 0.996 |
| margin (best right − best wrong): mean / median | −0.025 / −0.024 | −0.028 / −0.029 | −0.097 / −0.097 |
| rank of the best right answer: median / mean / share > 10 | 3 / 19.8 / 0.260 | 5 / 8.3 / 0.265 | 5,445 / 9,195.9 / 0.971 |

How to read it:
- On LoCoMo, "right answer below the best wrong one" is the same thing as a hit@1 failure, so 0.635 =
  1 − 0.365.
- The typical failure is narrow. The median best right answer is at rank 3, and it loses by 0.024 in
  cosine. In a quarter of the questions (0.260), the best right answer is not even in the top 10.
- On full LIMIT the right document scores only 0.037 above an *average* document (0.508 vs 0.471), and
  0.097 below the best wrong one.

**LoCoMo dense hit@1 by question category** (LoCoMo's own labels 1–4; the names are LoCoMo's):

| category | hit@1 | questions |
|---|---|---|
| 1 multi-hop | 0.293 | 208 |
| 2 temporal | 0.435 | 230 |
| 3 open-domain | 0.205 | 73 |
| 4 single-hop | 0.381 | 641 |

## B2. Ten LoCoMo failures, explained

The ten failures were picked at random among the 732, with seed 0. For each one:
- the RIGHT row is the best-scoring gold turn, with its dense rank inside the conversation;
- the #1 row is dense's first result, which is wrong;
- the type comes from the classifier in B3.

**1. q 408, "When did Joanna hike with her buddies?"** (temporal)
- RIGHT (rank 2, cos 0.678): *Joanna: Yep, I'm hiking with some buddies this weekend. We're checking out a
  new trail with a rad waterfall…*
- #1 (0.679): *Joanna: I went hiking and found some more amazing trails in my town…*
- Both turns are Joanna talking about hiking. The right one shares "buddies"; the wrong one is in the past
  tense ("I went hiking"), like the question.
- The gap is 0.001: a coin toss. And the actual answer, the date, is in neither turn. It is the session
  date, which our chunks do not contain.
- Type: *date*.

**2. q 433, "What is something Nate gave to Joanna that brings her a lot of joy?"** (multi-hop)
- RIGHT (rank 33, cos 0.671): *Nate: Yep, Joanna. It's great! Looky here, I got this new pup for you!
  [shares a photo: a photo of a stuffed animal laying on a bed]*
- #1 (0.741): *Joanna: Thanks, Nate! It's a mix of drama and romance!*
- The right turn shares no content word with the question: it says "got … for you", not "gave", and has
  no "joy". The gift (a stuffed animal) is named only in the photo caption.
- The wrong turn has both names and "Thanks", which sounds like receiving a gift.
- Type: *different words*.

**3. q 465, "What recipes has Nate made?"** (multi-hop)
- RIGHT (rank 16, cos 0.661): *Nate: I whipped up some chocolate and vanilla swirl. [photo of an ice
  cream cone]*
- #1 (0.709): *Nate: Sure, I know one recipe using coconut milk. Would you like me to send it to you?*
- The wrong turn contains the literal topic word "recipe". The right one says "whipped up" and names a
  dish, so the topic wins over the answer.
- The right turn's meaning also depends on the turn before it (*"What flavor did you make?"*).
- Type: *short reply* (8 spoken words).

**4. q 566, "What game is Nate currently playing and recommends to others on November 7, 2022?"**
(single-hop)
- RIGHT (rank 3, cos 0.682): *Nate: Yep! I'm currently playing this awesome fantasy RPG called
  "Xeonoblade Chronicles"… I highly reccomend it… [photo of two nintendo game covers]*
- #1 (0.695): *Nate: Yeah, I've just been practicing for my next video game tournemant. How about you?*
- The right turn has the words ("currently playing"), but "reccomend" is misspelled. Its vector also
  carries "fantasy", "blast" and the photo caption.
- The short wrong turn is entirely about video games. The date in the question is in no turn.
- Type: *other* (it shares words and still ranks lower).

**5. q 692, "What book recommendation did Tim give to John for the trip?"** (single-hop)
- RIGHT (rank 12, cos 0.675): *Tim: … this fantasy novel by Patrick Rothfuss. It's a book that'll take
  you to a different world. Great for you when you're traveling…*
- #1 (0.760): *John: Yeah, Tim! Books really can shift how we think… Have you come across any that made a
  big impact on you recently?*
- The wrong turn is *about* book recommendations in general (it asks for one) and names Tim.
- The right turn says "novel" and "traveling", not "recommendation" and "trip".
- Type: *other*.

**6. q 738, "What kind of deal did John get in December?"** (single-hop)
- RIGHT (rank 4, cos 0.587): *John: … Last week I got this amazing deal with a renowned outdoor gear
  company…*
- #1 (0.600): *John: Thanks! The Nike and Gatorade deals have me stoked!…*
- Both turns are John talking about deals. "December" is in neither; it is the session date.
- The wrong turn is more "deal"-dense (two brands, a plural), so it wins.
- Type: *other*.

**7. q 952, "How does James plan to make his dog-sitting app unique?"** (single-hop)
- RIGHT (rank 3, cos 0.696): *James: … The personal touch really sets it apart. Users can add their
  pup's preferences/needs… Making it unique for each owner and pup.*
- #1 (0.718): *James: It would be cool! For example, we could write some kind of application for dogs…*
- The wrong turn names the topic ("application for dogs" ≈ "dog app").
- The right turn describes the feature and never says "app" or "dog".
- Type: *detail inside a long turn* (32 spoken words).

**8. q 1095, "Where did Deborah get her cats?"** (single-hop)
- RIGHT (rank 3, cos 0.655): *Deborah: Max is my mother's cat, I took him when my mother passed away.
  [shares a photo: a photo of a car with a fan and a mesh bag]*
- #1 (0.663): *Deborah: Where'd you get it? I'm always drawn to animals…*
- The wrong turn is itself a question of the same form ("where … get"), and question-to-question
  similarity is high.
- The right turn carries an unrelated photo caption (a car and a fan), which pulls its vector away. Its
  context is also in the previous turn (*Jolene: How did you get them?*).
- Type: *other*.

**9. q 1315, "What did Sam agree to try instead of soda and candy?"** (single-hop)
- RIGHT (rank 64, cos 0.573): *Sam: Yeah, good idea! I'll give it a try.*
- #1 (0.756): *Sam: Yep, I'm reducing my soda and candy intake…*
- The right turn has no content of its own. What Sam agreed to ("flavored seltzer water") is in the
  previous turn, said by Evan.
- The wrong turn contains "soda and candy" word for word.
- Type: *short reply*.

**10. q 1348, "What does Evan mention about his progress at the gym to Sam?"** (single-hop)
- RIGHT (rank 200, cos 0.643): *Evan: Definitely, Sam! Hiking is an awesome way to bond with nature…
  It's great to see progress, was just at the gym yesterday. Gaining strength!*
- #1 (0.776): *Sam: Thanks, Evan. I appreciate your support… I'll keep you posted on my progress.*
- Most of the right turn is about hiking, so one vector for the whole turn is a "hiking" vector. The gym
  detail is the last sentence.
- The wrong turn has both names and "progress".
- Type: *detail inside a long turn* (36 spoken words).

**What the right answers share with the question, and what the wrong ones share.**
- In all ten, the wrong #1 shares the **topic and the people**: the same speaker, the other person's name,
  the subject word ("hiking", "deals", "recipe", "books", "dogs", "soda and candy").
- The right answers share the **specific content** the question asks about, but say it in other words
  ("got … for you", "whipped up", "novel"). Sometimes they do not contain it at all: the content is in the
  photo caption, the previous turn, or the session date.
- The embedder is a topic detector. Inside one conversation many turns share the topic, so topic alone
  cannot pick the right one.
- Several wrong winners are short, chatty turns that name both people ("Thanks, Nate!", "Yeah, Tim!",
  "Thanks, Evan."). A short turn has nothing else to dilute its names and topic word.

## B3. LoCoMo failure types, with counts

`_classify` in `embed_diag.py` assigns each of the 732 failures one type. It looks at the best right turn
and dense's #1, and the first rule that matches wins.
- "Content words" are the words left after removing stop words and the two speakers' names, with the
  light stemmer from `bm25.py`.
- "Spoken words" are the turn without the speaker name and without the photo caption.

| # | type (rule) | failures | share |
|---|---|---|---|
| 1 | **detail inside a long turn**: the right turn has ≥ 30 spoken words | 243 | 0.332 |
| 2 | **date**: the question starts with "when", or is category 2 (the date is only in the session header, which no chunk contains) | 135 | 0.184 |
| 3 | **other**: the right turn shares question words, and at least as many as the wrong #1 | 131 | 0.179 |
| 4 | **different words**: the right turn shares no content word with the question | 83 | 0.113 |
| 5 | **context in the neighbouring turn**: the right turn shares no content word, but the turn before or after it does | 79 | 0.108 |
| 6 | **decoy**: the wrong #1 shares more question words than the right turn | 53 | 0.072 |
| 7 | **short reply**: ≤ 8 spoken words ("Yeah, good idea! I'll give it a try.") | 8 | 0.011 |

The table is sorted by count. The code checks the rules in a different order:
1. date
2. short reply
3. context in the neighbouring turn
4. different words
5. detail inside a long turn
6. decoy
7. other

So a long turn that answers a "when" question counts as *date*.

Extra labels, which can overlap with each other and with the types:

| label | failures | share |
|---|---|---|
| the right turn has a photo caption | 303 | 0.414 |
| the question has ≥ 2 gold turns (multi-evidence) | 220 | 0.301 |
| the right turn shares no content word with the question | 212 | 0.290 |
| the right turn was said by the *other* person than the one the question names | 28 | 0.038 |
| the right turn's shared words are only in its photo caption | 24 | 0.033 |

How to read this:
- About a third of the failures are a **detail lost in a long turn**: one vector averages the whole turn's
  topics.
- About a fifth are **date questions**, which no chunk-only vector can answer.
- About a fifth have **no word in common** with the question: different words (11 %) or the meaning sits
  in the neighbouring turn (11 %).

**Limits of this classifier.**
- It is a rule of thumb, not a hand-labelled set. The ten examples above were checked by eye, and the
  labels fit.
- The stemmer is crude: "recipes" → "recip" does not match "recipe". Some *decoy* cases therefore land in
  *different words*.
- The *date* rule takes every "when" question, including ones where dense almost succeeded (example 1 lost
  by 0.001).

## B4. Five LIMIT failures, explained

Full LIMIT, 50,000 documents, five failures picked at random among the 799 with seed 0. Each LIMIT query
has two right documents; the one shown is the better-scoring of the two.

| q | question | right document (cos, dense rank) | dense #1 (cos) | what the #1 shares with the question |
|---|---|---|---|---|
| 266 | Who likes Jeans? | Celie Scherbert (0.465, rank 21,796); Jeans is item 7 of 45 | Merrill Ie (0.573) | clothing: Boots, Duvets, Brooms; no jeans |
| 305 | Who likes Refrigerators? | Latosha Gorthy (0.506, rank 11,167); item 6 | Jared Neve (0.600) | its **first** item is Washing Machines (an appliance), plus Doors and Sponges |
| 515 | Who likes Cinnamon Rolls? | Kanye Goehner (0.536, rank 1,032); item **1** | Cinnamon Mickles (0.616) | the person's **name** is "Cinnamon", and the list has Swiss Rolls, Pancakes and Shortbread |
| 642 | Who likes Capybaras? | Deryl Falsey (0.496, rank 7,933) | Sim Caporale (0.624) | an animal-heavy list starting with Badgers (Maned Wolves, Snails, Toucans, Jellyfish); no capybaras |
| 841 | Who likes Beavers? | Lea Hatz (0.505, rank 6,788) | Newt Carbonara (0.602) | its **first** item is River Otters (another river mammal), plus Swans and Betta Fish |

The pattern:
- The right document *contains the exact item*, but as 1 of 45, so the item contributes about 1/45 of the
  vector.
- The wrong #1 contains *something like* the item, often near the start of the list, or even in the name
  ("Cinnamon Mickles"). Among 50,000 documents there is almost always one whose general flavour is closer
  than a document that mentions the item once.
- Even q 515, where the item is first in the right document's list, ranks 1,032nd.

LIMIT-small shows the same pattern with only 46 documents. For example, q 304 "Who likes Remote
Controls?": the right document is rank 20 of 46, at 0.468 vs 0.504.

## B5. Why one vector cannot hold "this person likes these 45 things"

`embed_diag limitdoc` takes the LIMIT-small document **Geneva Durben** (45 liked items: Quokkas, River
Otters, Tapirs, …, Elm Trees) and builds:
- the question "Who likes ⟨item⟩?" for each of her 45 items (with the prefix);
- the same question for 45 items she does not like, drawn at random (seed 0) from the other LIMIT-small
  documents.

It then compares her stored vector with all 90 questions.

| | her 45 items | 45 items she lacks |
|---|---|---|
| cos(doc, "Who likes X?"): mean | **0.501** | **0.481** |
| min – max | 0.419 – 0.590 | 0.383 – 0.552 |

- 40 of her 45 items score *below* the best absent item (Milky Quartz, 0.552).
- AUC (how often a liked item beats an absent one) is **0.616**, where 0.5 would be chance.
- Among the 46 LIMIT-small documents she ranks **#1 for only 4** of her own items and in the top 2 for 9;
  her median rank is 13.
- Position matters: the Spearman correlation between list position and cosine is −0.268. Her first 10
  items average 0.534, the last 10 average 0.506. Quokkas, item 1, scores 0.590, her highest.

**The dilution test.** The same sentence is re-encoded with only her first *k* items ("Geneva Durben
likes Quokkas, River Otters and Tapirs."). The k = 45 sentence is the stored document; the re-encoding
matches it to 4.94e-08.

| items in the document (k) | cos with "Who likes Quokkas?" | mean cos with her k items | mean cos with the 45 absent items | gap |
|---|---|---|---|---|
| 1 | 0.743 | 0.743 | 0.391 | **+0.352** |
| 2 | 0.638 | 0.654 | 0.379 | +0.276 |
| 3 | 0.612 | 0.599 | 0.386 | +0.213 |
| 5 | 0.572 | 0.551 | 0.396 | +0.154 |
| 10 | 0.553 | 0.506 | 0.407 | +0.100 |
| 20 | 0.578 | 0.508 | 0.463 | +0.046 |
| 45 | 0.590 | 0.501 | 0.481 | **+0.020** |

**In words.** With one item, the vector *is* "Geneva likes quokkas". It is far closer to that question
(0.743) than to questions about other things (0.391). Every added item moves the one vector towards the
average of all items:
- the liked items lose closeness (0.743 → 0.501);
- the absent items gain it (0.391 → 0.481), because a long list of hobbies, animals and foods resembles
  *any* "Who likes X?".

At 45 items the vector mostly says "a person with a long list of likes", and the difference between "in
the list" and "not in the list" is 0.020. That is smaller than the spread between documents (p10–p90 of a
random document's cosine is 0.424–0.525 on LIMIT-small). So the right document is found only by luck: 4
times out of 45 among 46 documents, and almost never among 50,000.

This is the practical face of the LIMIT paper's argument (Weller et al.). A single d-dimensional vector per
document can realise only a limited set of "which documents are the top k" patterns. LIMIT asks for
patterns made of arbitrary item combinations, so it needs one direction per item. That is what an
item-level index provides: BM25 (R@2 0.925 on full LIMIT), or the SNN's entity group (entity-only SNN
R@2 0.996; both from the full-LIMIT report table in `docs/HYBRID_TABLES.md`).

## B6. How dense retrieval could be made better

**Measured here** (cheap, no re-embedding):

1. **Keep the query prefix.** It is neutral on LoCoMo and essential on LIMIT-small (R@2 0.166 vs 0.041;
   table in A3).
2. **Mix each turn's vector with its neighbours'** (`embed_diag ideas`). Each turn's vector becomes
   unit(xₜ + α·(xₜ₋₁ + xₜ₊₁)), within the same session. Optionally the corpus mean is subtracted first
   (centring). α and centring were chosen on the **tuning** conversations (1–3) by R@10, then applied once
   to the report conversations:

   | setting | tune hit@1 / R@10 | report hit@1 / R@10 (1,152 questions) |
   |---|---|---|
   | plain cosine | 0.381 / 0.708 | 0.365 / 0.661 |
   | α = 0.2 (chosen) | 0.358 / 0.722 | **0.342 / 0.690** |
   | centred, α = 0 | 0.363 / 0.676 | – |

   It addresses the *neighbouring turn* and *short reply* types: "I'll give it a try" now carries some of
   "seltzer water". It costs hit@1 (−0.023), because every turn also looks a bit like its neighbours. It
   suits the RRF shortlist, where R@10 matters, better than the first answer.
   - This is one run with no significance test.
   - It works on vectors, unlike the root's `cosine_neighbour_ranker`, which mixes *scores*.
   - Centring hurt on the tuning conversations (R@10 0.708 → 0.676), so it was not used.

**Not run here (each needs re-embedding, which the "nothing long" rule excludes).** Times assume about
2.8 texts/s on the laptop, the BGE-large speed in `docs/SYSTEM_WALKTHROUGH.md`. Colab is several times
faster.

| idea | targets (share of LoCoMo failures, B3) | cost |
|---|---|---|
| **Contextual chunks**: embed "[session date] Speaker (replying to: ⟨previous turn⟩): text" instead of the bare turn | date 18.4 %, neighbouring turn 10.8 %, short reply 1.1 %, part of "different words" | re-embed 5,882 turns: about 35 min on the laptop. Needs `locomo10.json` for the session dates; it is not in the project folder now. |
| **Sentence-level vectors for long turns**: score a turn by its best sentence | long turn 33.2 % | about 2–3× as many texts: about 1–1.5 h on the laptop |
| **Photo captions as separate vectors**: or drop captions that do not match the spoken text | 41.4 % of failures have a caption; example 8 has a misleading one | as above |
| **One vector per item for list-like documents** (multi-vector, ColBERT-style) | LIMIT: the dilution table, gap 0.352 at k = 1 vs 0.020 at k = 45 | about 2.25 M short texts for full LIMIT: hours on Colab. The SNN entity group and BM25 already do this cheaply. |
| **A different or fine-tuned embedder** | all types | fine-tuning needs a GPU and training pairs. A new model means re-embedding everything and asking you first (a new sentence-transformers or torch install) |

**Recommendation.** For LoCoMo, the contextual-chunk experiment is the best next step. It targets the
largest share of failures (date, neighbouring turn and short reply together are about 30 %), it is cheap
(about 35 min, or a few minutes on Colab), and the existing benchmark can measure it unchanged. For LIMIT,
dense cannot be fixed with one vector per document. Keep relying on BM25 and the entity group, as the
hybrid already does.
