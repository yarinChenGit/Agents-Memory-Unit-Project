# Step 3: learn from rewritten questions

Follow the rules in IDEAS_00_MASTER.md.

## The idea

A question can fail only because of its wording. An LLM writes it in five other ways, and we search with all of them. If a rewrite finds a right chunk that the original missed, the SNN links the **original** words to that chunk. Later the SNN can find it from the original wording, without the LLM.

This gives the SNN what it has lacked so far: right chunks from outside today's results.

## 3.1 Write the rewrites

- Model: Qwen3-8B-AWQ, same pinned revision, on Colab. It sees only the question.
- Five rewrites per question, one of each kind:
  1. other everyday words for the main nouns and verbs;
  2. a statement of the same content, as it could appear in a chat, without inventing the answer;
  3. first person, as the named speaker might have said it;
  4. a broader version about the topic;
  5. a short keyword version with synonyms.
- Keep all names. Do not add names, places, dates or facts.
- **Automatic check:** drop a rewrite that contains a new name or number, or is nearly the same as the original. Report the count.
- **Leak check:** the LLM may have seen LoCoMo. A fresh reviewer reads 40 questions with their rewrites and marks any that seem to contain the answer. More than 2 of 40: stop and tell the user.

**Rewrite 5 is never used for learning.** We keep it as a test (see 3.4).

## 3.2 Ceiling check

1. Search with the original and with rewrites 1-4. How many right chunks reach a merged top 20 with a rewrite but not with the original?
2. **The important one:** of those right chunks, how many are also a right chunk of a *different* question? Only these can help a new question through links to that chunk.
3. The same for features: how many questions could gain through learned word or feature associations?

If using all rewrites perfectly gains less than 0.02: NO ROOM. If (1) has room but (2) and (3) do not, continue only with the repeated-question test in 3.4, and say why.

## 3.3 Learning

**Splitting:** in each conversation, make 5 groups of questions. Learn from 4 groups and test on the fifth, and rotate. Every question is tested once and was never learned from. Questions with the same text go in the same group.

**For each learning question:**
1. Search with the original and rewrites 1-4. Collect the merged top 20 of each.
2. **New candidates** are chunks found by a rewrite but not by the original.
3. The gte_mb teacher scores every collected chunk against the original and against rewrites 1-4. Score these on Colab.
4. Give **+1** to a chunk if the approved teacher rule passes for the original or for at least two rewrites. Two are required because a single odd rewrite can find anything. Recalibrate the thresholds on learning questions only.
5. Give -1 by the existing rule: at most 3 per question, clear distractors only.
6. Update with the existing R-STDP rule: `change = eta x reward x pre x post`. **`pre` uses the words and features of the original question only.** If the chunk did not fire for the original, use the existing teacher spike (post = 0.5).

**Two ways to store what was learned:** word links to the chunk, or the association layer (question features to chunk features). Test them separately.

**Settings (12):** store in {word links, associations} x gain in {today's tuned value, x3, x10} x merge weight {x1, x2}. Check first that each gain really changes the lists. Earlier, some settings had no effect because of group normalisation.

## 3.4 Two tests

- **Main test, new questions:** the fifth group, with the original wording. No rewrites are used at test time.
- **Second test, asked again in other words:** learn from a question, then ask rewrite 5 of the same question. This is what happens when an agent needs the same fact twice.

## 3.5 Systems

| Name | What it does |
|---|---|
| S0, S0w | as in the master plan |
| **IDEA** | learns from the original and the rewrites |
| **NO-REWRITE** | the same learning, but only from chunks the original found. The difference to IDEA is what the rewrites add |
| **PLAIN** | the same +1 pairs, but the question's text is added to the chunk's BM25 entry. No neurons |
| **REWRITE-AT-QUERY** | no learning: search with the original and rewrites 1-4 every time and merge the lists. Shows what we could have if an LLM helps each question |
| **ORACLE** | as IDEA, but +1 comes from the gold labels. Shows how much the teacher's mistakes cost |

## 3.6 For the "why" file

- **The learning chain, with a count at each point:** right chunks the original missed → found by a rewrite → recognised by the teacher (+1) → link learned → needed by a test question → now in the merged top 20. The biggest drop is the reason.
- How many +1 rewards on new candidates were wrong? Compare with the 73% from the exploration test.
- Which kind of rewrite found the most right chunks?
- Did IDEA beat NO-REWRITE? If not, the rewrites added nothing.
- If REWRITE-AT-QUERY is clearly better than S0, tell the user. It may be a useful feature even without learning.

Save all +1 rewards with the ranks from BM25 and dense. Step 5 needs them.

Write `docs/ideas/RESULT_3.md`, update the scoreboard, then **stop and wait for "next"**.
