# Step 6: learn the order of events

Follow the rules in IDEAS_00_MASTER.md. No LLM is needed.

## The idea

Spikes happen in time, so links between neurons can have a **direction**: from what came earlier to what came later. This could help with "What did Caroline do **after** the workshop?" or "**Why** did Jon start a business?". Similarity search has no idea of before and after.

**How this differs from the link test that failed:** those links had no direction and were used for every question. These have a direction and are used **only** when the question asks about order or reasons.

## 6.1 Which questions ask about order?

A simple word rule decides, without an LLM:

| Kind | Cue words | Direction |
|---|---|---|
| **After** | after, then, next, since, following, later, result, end up | forward in time |
| **Before** | before, prior to, until, earlier, used to | backward in time |
| **Why** | why, because, reason, what made, what led to, motivated, inspired | backward in time |
| **None** | everything else | links stay off |

"When did ..." asks for a date, not an order, so it belongs to **None**. Show the user the number of questions of each kind and 5 examples. A reviewer checks 40 for correctness.

## 6.2 Ceiling check: may end the step early

1. Count the After, Before and Why questions. **Fewer than 30 in total: NOT TESTABLE on LoCoMo.**
2. For each one whose right chunk is missing from S0's top 20: is it within 5 turns of one of the first 3 merged chunks, on the expected side? Or is it the next or previous mention of the same person and topic in another session?
3. Does the expected direction really win? Compare how often the right chunk is on the expected side and on the opposite side of the first 3 chunks. If it is about half and half, direction carries no information here.

If the ceiling over all 383 questions is below 0.02 but it is large within the order questions, report the result for those questions separately and give the verdict NOT TESTABLE, not NO ROOM.

If the step ends here, look for a public benchmark with many before, after and why questions about long conversations. Name up to three with their size and licence. Do not download anything.

## 6.3 Build the directed links

- **Within a session:** chunk `i` links to each of the next 5 turns `j`, with strength `exp(-(j - i) / tau)`.
- **Between sessions:** chunk `i` links to the next chunk in a later session that shares a name **and** a topic with it, with strength 0.5.
- These are the forward links. The backward links are the same ones, read in the other direction. This is the STDP picture: "earlier fires, then later fires" builds a forward link.
- Built once when storing, from turn order and dates only.

**When a question of kind After, Before or Why arrives:**
1. Run today's search and take the first 3 merged chunks as starting points, weighted 1, 1/2 and 1/3.
2. Send current from them along the forward or backward links, with gain `g_o`.
3. The linked chunks get this extra current and fire earlier. One hop only.

For all other questions the system must give exactly S0's result. Test that.

**Settings (12):** tau in {2, 5} x g_o in {0.2, 0.5, 1.0} x merge weight {x1, x2}. The merge weight applies only to order questions.

## 6.4 Compare

| Name | What it does |
|---|---|
| S0, S0w | as in the master plan |
| **IDEA** | directed links, chosen by the question's cue |
| **WRONG WAY** | the same links in the opposite direction. IDEA must beat this, or direction doesn't matter |
| **BOTH WAYS** | links in both directions, as a plain neighbour bonus |
| **PLAIN** | the same directed bonus added directly to the merged list, without neurons |

Report every result twice: for all 383 questions, and for the order questions only. The verdict uses all 383. With few order questions, only large effects can be seen, so say how large.

## 6.5 For the "why" file

- Was the starting chunk wrong, was the right chunk too far away, or was it linked but not high enough?
- How often did the cue rule choose the wrong kind or direction?
- IDEA against WRONG WAY: does direction carry information?
- The answers are in LoCoMo's own words: how many order questions really need two chunks, and how many are answered by one chunk that already says "after the workshop I ..."?

Write `docs/ideas/RESULT_6.md`, update the scoreboard, then **stop and wait for "next"**.
