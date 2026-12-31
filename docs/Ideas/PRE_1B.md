# Step 1B: the original chunk plus its event

## Part A. Fixed before any Step 1B code or run (24 December 2026)

*Exact copy: `docs/ideas/PRE_1B.md`; its hash is in `results/ideas/FROZEN_1B.json`.*

**Question.** Does the SNN find more right chunks if each chunk has a second neuron for one short sentence that says what is new in it, with names instead of "I" and "it"?

**Where it comes from.** A new experiment, ordered by the user after Step 1 ended as NOT TESTABLE. In its second quality check "event" and "who" were right in 34 of 34 cases; cause, result and time were not. That is why these two fields were chosen. **No search result with any of these fields has been seen.** Step 1 stays closed.

**Data.** LoCoMo conversations 0-2, one memory per conversation: 1,451 chunks, 383 questions, 519 right chunks, 130 missing today. SNN seeds 1-3, `PYTHONHASHSEED=1`, harness and R = 2 from Step 0. Names and topics off, as today.

### 1. Extraction
- Same model, revision and settings as Step 1 (Qwen3-8B-AWQ, temperature 0, one second try if the answer is cut off or not valid JSON).
- Prompt: `results/ideas/step1b/prompt.json` (sha256 178f4fe35537bfa49a295b9f886d7f04259983896a928c80a87a9de164de242f). It is Step 1's second prompt with the parts about cause, result and time taken out of the text and of the 8 examples. Nothing else is changed; "evidence" and "relations" are still asked for and not used.
- Automatic checks for event, who and evidence: as in Step 1.
- **Who** = other people than the two speakers. It is extracted and checked. **It gets no neuron:** the experiment has one extra neuron, for the event text.

### 2. Quality check, one try
- 60 new chunks: places 121-180 of Step 1's random order (never sent to the LLM). The first 40 are judged by a fresh reviewer who sees no LoCoMo question.
- **Needed: at least 90% of the filled fields (event and who) supported, and at least 32 of 40 messages right.** A message is right if "event" holds its main event, or if the fields are rightly empty.
- If it fails: NOT TESTABLE, "why" file, stop. No second prompt, no other limits. If it passes: all 1,451 chunks with the same prompt.
- Reported: chunks without an event, in the pilot and in all.

### 3. Ceiling check
As in Step 1, with one field: for each of the 130 missing right chunks, its rank by the event text alone (cosine after subtracting the mean of the conversation's chunks) among the chunks with an event. **Ceiling = gain in recall@20 if all that are in the top 20 were found. Below 0.02: NO ROOM, stop.**

Reported, decides nothing: luck (200 random swaps of the questions); the same rank by the JOINED text; how many missing chunks have no event.

### 4. Systems
| name | what it does |
|---|---|
| S0, S0w | as in the master plan |
| **IDEA** | today's neuron for the full chunk, plus one for its event. Each kind of neuron is divided by its largest current for the question; the event's is then multiplied by its gain. Today's threshold and spike time. A chunk's first spike counts, its other neuron is silenced, readout stops after 50 chunks. Same projection, active units and mean as today |
| **PLAIN** | the same without neurons: cosine of the full chunk and of the event, same division, gain and cut-off, the better of the two, top 50. It replaces the SNN's list |
| **JOINED** | one neuron per chunk, for the text "chunk, new line, event" instead of the full chunk. A chunk without an event stays as today |

- **6 settings** for IDEA and PLAIN: gain 0.5, 0.75 or 1.0, with x1 or R = 2 (in this order for ties). JOINED has no gain, so only x1 or R = 2.
- Check: with gain 0 the lists must equal today's exactly. JOINED with all events empty too.

### 5. Test and verdict
- Leave one conversation out; choose by recall@20; bootstrap, sign flips and verdict words as in the master file. **The verdict of the step is IDEA's.**
- "The neurons help" only if IDEA beats PLAIN by the same test. "A separate neuron helps" only if IDEA beats JOINED by the same test. JOINED against S0 is reported.
- hit@1 and recall@5 only if IDEA is PASSED so far or PROMISING. New scores come from Colab on Step 0's path; without a GPU they are reported as missing.

**Extra checks, reported only:** (a) questions with one and with two or more right chunks; (b) by question type; (c) where the missing chunks are lost: no event, event does not match, does not fire, below 20, lost in the merge; (d) how much of the event is new: words that are not in the chunk, and whether they come from the previous turn or the speaker's name; (e) questions whose lists changed, right and wrong chunks that came in; (f) seconds per question.

### 6. Machines
Lambda, inside `~/genq_pilot2`: at most 3 jobs, one at a time, 1 GPU, at most 90 minutes each. Embeddings on the laptop, with the check of 50 stored chunks as in Step 1. Every job is written into `results/ideas/step1b/RUNS.md` before it starts.

### 7. What I expect (guesses)
- Quality: fields above 95%; messages right 31 to 35, so it may fail there.
- A third of the chunks have no event. Ceiling .03 to .05, about half of it luck.
- IDEA between -.005 and +.015: NO GAIN SHOWN. The event is mostly the message again. It should help only where names replace "I", "it" or "she".
- PLAIN and JOINED about the same as IDEA.
