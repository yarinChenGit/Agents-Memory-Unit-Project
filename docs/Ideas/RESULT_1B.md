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

---

## Part B. Result (24 December 2026): stopped at the quality check

Code: `hybrid_memory/ideas/step1b.py`, `test_step1b.py` (15 tests pass, on invented data). Files: `results/ideas/step1b/`. One of the 3 Lambda jobs was used (about 2 minutes). The full run, the ceiling check and the SNN test were **not** done.

### 1. What we tried
A second neuron per chunk for one short sentence, written by an LLM, that says what is new in the chunk. First a reviewer checked 40 new chunks.

### 2. Verdict: NOT TESTABLE with this LLM, missed by one field

| | needed | result |
|---|---|---|
| filled fields supported by the text | 90%, here 25 of 27 | **24 of 27 (88.9%)** |
| messages judged right | 32 of 40 | 35 of 40 |

- Both are needed, and there was one try only. No judgement was changed and no limit moved.
- **This says nothing about the idea itself.** No search was run.
- **The check was small.** With 27 fields, an LLM that is really right 93% of the time would still fail in about 3 of 10 checks; one that is right 90% of the time in about half. The true share may lie anywhere between about 72% and 96%.

### 3. The fields
| | supported |
|---|---|
| event | 20 of 23 |
| who | 4 of 4 |

- The lead from Step 1 (34 of 34) did not repeat. It was a little too good, as leads seen after the fact often are.
- 25 of 60 chunks have no event. Among the 40 judged, all 17 empty ones were rightly empty.

### 4. The five wrong messages
| message | the LLM's event | problem |
|---|---|---|
| Melanie: "So cool you found such a helpful group." | Melanie found a helpful group for transgender stories. | **wrong person:** Caroline found it |
| John: "We're brainstorming some to help underserved communities" | John and Maria are brainstorming projects ... | **wrong person:** "we" is John's group, not Maria |
| Gina: "that whiteboard's got a bunch of good ideas!" | Jon is trying to build a focused business ... | **taken from the previous message** |
| John: "there's been a real improvement in their confidence and skills" | John was proud of a student's essay. | the text supports it, but the main news is missing |
| Jon: "I'm sure following my dreams will pay off" | Jon believes taking risks will pay off. | the text supports it, but the main point is missing |

The first three are the unsupported fields.

### 5. Why
**Facts**
- The three unsupported events all come from the step that should help the search most: replacing "I", "you" and "we" with names, and using the previous message. A wrong name there would send the search to the wrong person.
- In two of the three the message is only praise and a question, and should have stayed empty.

**Guesses**
- An 8B model in 4 bits is weak at "who is we" in a chat between two people. A larger model may do better; none was tried.

### 6. Where the chunks got lost
Not measured: the step ended before any search.

### 7. What would have to change
1. A larger check. About 100 filled fields would tell 90% from 95% much better than 27 do.
2. A larger LLM, or a rule that drops an event when its name does not fit the writer.
3. The code for the search is ready and tested. If a later check passes, the rest takes about half an hour.

**Is it worth it now?** I would leave it closed and go on with Step 3. The event is mostly the message again; where it differs, it can be wrong. If the user wants to come back to it, the fair way is a new check with a larger number, fixed beforehand. No search result has been seen, so that would still be possible.

### 8. Against my expectations
Right: the check was close, and more than a third of the chunks have no event. Wrong: I expected it to fail, if at all, on the messages; it failed on the fields, where I expected more than 95%.

### 9. Fairness
- The 60 chunks were new and random. The prompt is Step 1's second prompt with three parts taken out, nothing else.
- **The reviewer was not fully blind:** their start-up context held the user's message with the two limits. They reported this themselves, and say that they judged by the instructions. They saw no LoCoMo question.
- One close call decided the outcome (message 639, "whiteboard"). The manager read it and agrees with the reviewer: the event is only in the previous message, and the prompt says never to take a fact from there. The opposite close call (623) would have made it 23 of 27.

## Part C. The reviewer's report, unedited

All 40 messages are judged by reading. Answers are in C:\Users\YarinChen2\OneDrive\Documents\Memory-Unit_LLM_Project\results\ideas\step1b\answers_pilot.json. The ids, keys and order match the empty file, no nulls are left, and every false has a note.

**Totals**
- Fields supported: **24 of 27 (88.9%)**. `event` 20 of 23, `who` 4 of 4.
- Messages right: **35 of 40**. Filled 18 of 23, empty 17 of 17.

**Mistakes** (all 5 are filled messages; the first three have an unsupported field)
- Message 5: wrong person. Caroline found the group, not Melanie. The message is only praise and a question, so it should be empty.
- Message 639: the event comes from Jon's previous message. Gina only praises the whiteboard and asks a question, so it should be empty.
- Message 838: "we" was read as John and Maria. Maria is the one asking John about his projects.
- Message 1419: the field is supported, but the main news is missing (the students improved in confidence and skills). Only the essay side story is there.
- Message 623: the field is a loose paraphrase, but the main point is missing (following his *dreams* will pay off).

**Close calls**
- 639, field: I counted it false because the previous message is only there to help understanding. Counted as supported, fields become 25 of 27 (92.6%).
- 623, field: I counted it true, because the risk he means is following his dreams. Counted false, fields become 23 of 27 (85.2%).
- 1419 and 623, message: the more lenient reading gives up to 37 of 40.
- 838, message: if the wrong person is forgiven, one more is right (38 of 40 with the two above). The field itself is clearly wrong.
- 579 ("I won't quit on my dreams") and 1072 (general talk about growth): I accepted empty as repetition or agreement. The stricter reading gives 33 of 40.
- 564 ("by offering" adds a slight link) and 146 (wedding decor left out): I accepted both. These are weaker doubts.
- All close calls together: fields 23 to 25 of 27 from 623 and 639 (22 if 564 also fails), messages 31 to 38 of 40 (31 only if 579, 1072, 564 and 146 all fail).

**Blindness**
- I opened only the two allowed files.
- My start-up context also contained the project notes and the user's message with the pass marks (90% of fields, 32 of 40 messages). I did not look for this, and I judged by the instructions, not the marks.
- You should know that the field result depends on 639: 24 of 27 is just under 90%, and 25 of 27 would be over.
