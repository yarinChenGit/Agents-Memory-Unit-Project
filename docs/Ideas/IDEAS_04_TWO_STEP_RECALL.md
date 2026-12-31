# Step 4: two-step recall

Follow the rules in IDEAS_00_MASTER.md. No LLM is needed.

## The idea

One memory reminds you of another. The question makes some chunks fire. Those chunks send their own names and topics back into the network as extra input, and the SNN searches a second time with this richer question.

**Example.** "What did Caroline do after her workshop?" → the first step finds the workshop chunk, which also mentions *counselling* and *mental health* → the second step searches with those too, and finds a later chunk about her career plans.

**Known risk:** this is close to the "related chunks" links we already tested, which gave .788 recall@20 against .793. The difference is that here the extra features are added to the *question* and the whole memory is searched again, with a control on how much. Say in the result file whether it behaves differently from that test.

## 4.1 Ceiling check

For each question whose right chunk is missing from S0's top 20, take the first 3 chunks of S0's merged list:
1. Does the right chunk share a name, a topic or a rare word with any of them that is **not** in the question?
2. If we add exactly the best shared feature to the question, does the right chunk reach the top 20?

The count from (2) gives the ceiling. Also count how often the first 3 chunks contain a right chunk of the same question. Two-step recall helps most where one right chunk leads to a second one, so report questions with two or more right chunks separately. Below 0.02: NO ROOM.

## 4.2 Build it

1. **First step:** run today's search. Take the first `K` chunks (the "seeds").
   - Seeds come from the **merged list**, because it is more reliable than the SNN's list alone.
   - Weight each seed by its place: 1, 1/2, 1/3 and so on.
2. **Feedback:** collect the seeds' active features. Keep only useful ones:
   - drop features the question already has;
   - drop features that occur in more than 5% of the chunks of this memory;
   - keep the 10 strongest by seed weight x rarity (idf).
3. **Second step:** new input = question features + `lambda` x feedback features. The question's own features always keep weight 1, so the search cannot drift away completely.
4. The seeds stay in the list at their first-step places. The second step may only add chunks or move other chunks up.
5. Use only one round of feedback.

**In the SNN:** the feedback arrives as a second wave of current after the first spikes. Model it as added current from the time the last seed fires, so chunks that already fired keep their time.

**Settings (12):** K in {1, 3} x lambda in {0.1, 0.3, 0.6} x merge weight {x1, x2}. Feedback uses names, topics and learned word features, but not the sparse embedding code.

## 4.3 PLAIN version

The same seeds, the same features and the same lambda, added to the question of the plain "same clues" search. This is the well-known method called pseudo-relevance feedback. If PLAIN matches the SNN, say so clearly.

## 4.4 Extra checks

- **Wrong seeds:** compare questions where the seeds include a right chunk with those where they don't. Feedback from wrong seeds is the main danger.
- **Perfect seeds:** run once with seeds taken from the gold labels, leaving out the chunk being searched for. If even this doesn't help, the feature links are too weak.
- **Speed:** the search takes about 0.004 s, so a second step should cost almost nothing. Check it.

## 4.5 For the "why" file

- How far did the search drift? Give the share of the top 20 that changed, and whether new chunks were about the same person and topic.
- For the failures: was no shared feature found, was the shared feature too common, or did wrong seeds pull in wrong chunks?
- List the 10 feedback features that helped most and the 10 that did most harm.
- Compare with the earlier link test: same questions fixed, or different ones?

Write `docs/ideas/RESULT_4.md`, update the scoreboard, then **stop and wait for "next"**.
