# Step 1: several representations per memory

## Part A. Fixed before any Step 1 code or run (24 December 2026)

*Exact copy: `docs/ideas/PRE_1.md`; its hash is in `results/ideas/FROZEN_1.json`.*

**Question.** Does the SNN find more right chunks if each chunk has several neurons (full text, event, cause, result, other people, time) instead of one?

**Data.** LoCoMo conversations 0-2, one memory per conversation: 1,451 chunks, 383 questions, 519 right chunks. No pooled test: only these chunks would have extra neurons there, which is unfair. SNN seeds 1-3, `PYTHONHASHSEED=1`, harness and R = 2 from Step 0.

**Changes to the step file, approved by the user on 24 December.**
1. "Who" holds only people other than the two speakers. A chunk that is only about the speakers has no "who" neuron.
2. "Time" neurons take part only if the question holds a date: a month name with a capital letter, or a year (19xx or 20xx).
3. Names and topics stay off, as today per conversation. They are off in PLAIN too.
4. Merge options: x1 or 2 reserved places.
5. The example in the step file ("Lost my job as a banker") is a real LoCoMo turn, so it is not in the prompt.

### 1. Extraction
- Qwen/Qwen3-8B-AWQ, revision 4da05a8edb55c6046cce958586c33b61da07bb79, vLLM, no thinking, temperature 0, at most 500 new tokens.
- Input: weekday and date of the session, the two speakers, the previous turn of the same session (first 60 words), the chunk. The bundle holds no LoCoMo question, answer or label.
- An answer that is cut off or is not valid JSON is asked for once more (temperature 0.7, top_p 0.8, top_k 20, seed 1). If it fails again, all fields are empty.
- Prompt: at the end of this file.

**Automatic checks.** A field that fails becomes empty; every kind is counted.
- `evidence`: the words are in the chunk or the previous turn, in this order (capitals, spaces and punctuation ignored).
- `who`: each entry needs a word, other than a speaker's name, that is in the chunk or the previous turn. An entry with only speaker names is left out (this is change 1, not an error).
- `event`, `cause`, `result`: every word with a capital letter, except the first word, is in the chunk, the previous turn, the speaker names or the date line (endings such as 's ignored).
- `time`: YYYY-MM-DD, YYYY-MM or YYYY, a real date, and not after the session date unless the chunk or the previous turn has a word about the future (will, 'll, going to, gonna, plan, next, tomorrow, soon, upcoming, later, this weekend, tonight, can't wait, looking forward).
- `relations` are only stored, for Step 2.

**Text of each neuron.** event, cause, result: the sentence. who: the entries joined by commas. time: in words, for example "19 January 2023", "January 2023" or "2023".

### 2. Quality check before the full run
- One random order of all 1,451 chunks (numpy default_rng(1)). First pilot: the first 60. The first 40 of them are judged. Nothing is balanced or left out, so greetings and short replies are in.
- A fresh reviewer sees only the 40 chunks with speakers, date and previous turn, and the fields after the automatic checks. The reviewer sees no LoCoMo question.
- For each filled field (who, event, cause, result, time): supported by the text, yes or no. For each chunk: has the main event, or is correctly left empty, yes or no.
- **Needed: at least 90% of the filled fields supported, and at least 32 of 40 chunks.** Relations are judged too; this is only reported.
- If it fails: one new prompt, with the next 60 chunks of the same order and a new reviewer. **If that fails too: NOT TESTABLE with this LLM. Write the "why" file and stop.** The limits do not move.
- Reported: how many chunks end up with no extra field at all (no who, event, cause, result or time), in the pilot and in all 1,451.

### 3. Ceiling check
- For each of the 130 right chunks that S0 misses (not in the top 20 in at least 2 of 3 seeds): its rank by each new field alone, and by the chunk's best new field. Score: cosine of the embeddings after subtracting the mean of the conversation's chunks, as in the SNN. A chunk without the field has no rank there. "Time" counts only for questions with a date.
- Ceiling = gain in recall@20 if every missing right chunk that is in the top 20 of at least one new field were found. **Below 0.02: NO ROOM, stop.**
- Reported, decides nothing: the same count with each question's fields matched to another question of the same conversation (mean of 200 random swaps). It shows how much is luck, because short lists make the top 20 easy to reach.

### 4. IDEA
- One neuron for each chunk and each non-empty field, next to today's full-text neuron. Embedding: BGE-large, same revision as the chunks. Same sparse code as today: same projection, same number of active units, same mean (of the full chunks).
- Current = active features times weights, as today. Each field is divided by its own largest current for this question, then multiplied by its gain: full 1, others g.
- Firing: today's threshold and spike-time formula. A chunk's spike time is its earliest spike, its other neurons are silenced, and the readout stops after 50 **chunks**. Ties: smaller chunk number.
- Gate, no LLM: "why" sets cause and result to 1; "when" or "how long" sets time to 1; "who", "whom" or "whose" sets who to 1.
- **12 settings:** g 0.5, 0.75, 1.0 x gate off, on x merge x1, R = 2. In this order for ties (g first, then gate, then merge).
- Check: with all g = 0, the SNN's lists must equal today's lists exactly.

### 5. PLAIN
Same texts, embeddings, mean, gains, gate, 12 settings and cut-off (0.3 of the best), without neurons: cosine for each field (negative = 0), divided by the field's best, times the gain, best field of the chunk, top 50. With names off, this is the plain search of the fair LIMIT test.

### 6. Tests and verdict
Leave one conversation out; choose by recall@20. Bootstrap, sign flips and verdict words as in the master file. "The neurons help" only if IDEA beats PLAIN by the same test. hit@1 and recall@5 only if IDEA is PASSED so far or PROMISING.

**Extra checks, reported only:** (a) each field removed in turn, with the settings already chosen; (b) one neuron with all field texts joined, next to the full one, same g and merge options; (c) mean number of extra fields for new finds, for wrong chunks that came in, and for all chunks; (d) gains by question type; (e) for each right chunk still missing: was the needed information missing from its fields or wrong, or was it there but not matched? (f) questions whose SNN list and merged top 20 changed.

### 7. Machines
Each LLM job runs on one machine only; it is written into `results/ideas/step1/RUNS.md` before it starts. Colab first, if it gives a GPU: at most 3 sessions of 90 minutes. Otherwise Lambda, inside `~/genq_pilot2`: at most 3 jobs, one at a time, 1 GPU, 90 minutes each. The GPU is released as soon as a job ends. The full run saves its progress, so it can continue on the same machine. The field embeddings are made on Colab if the full run is there, otherwise on the laptop; 50 texts are compared with the laptop's or the stored embeddings (cosine at least 0.9999).

### 8. What I expect (guesses)
- The quality check is close to the limit: the LLM tends to fill cause and result when the text does not say them.
- A third to a half of the chunks get no extra field.
- Ceiling .05 to .09, but a good part of it is luck.
- IDEA gains between -.01 and +.02: NO GAIN SHOWN or PROMISING. Event helps most, who and time hardly matter.
- PLAIN does about as well as IDEA.

### Prompt

System message:

```
You turn one message from a long chat between two people into short facts for a memory system. You get the date of the message, the names of the two people, the previous message and the message itself. Describe only what the MESSAGE says. The previous message only helps you to understand words like "it", "that" and "you".

Answer with one JSON object and nothing else. It has exactly these keys:
{"who": [], "event": "", "cause": "", "result": "", "time": "", "relations": [], "evidence": ""}

who: the people the message tells something about. Use names. For somebody without a name, write who it is, for example "Tomas's sister".
event: one short sentence with the main thing the message tells. It can be something that happened, a fact, a plan or a preference.
cause: one short sentence that says why. Only if the message gives the reason.
result: one short sentence that says what came of it or what the person decided because of it. Only if the message says so.
time: when the event happened or will happen, as YYYY-MM-DD, or YYYY-MM or YYYY if you know only that. Work out words like "yesterday" or "last month" from the date of the message. If the message says nothing about when, leave it empty. Do not simply copy the date of the message.
relations: up to three objects {"subject": "", "relation": "", "object": ""} with facts from the message.
evidence: the words of the message that show the event, copied exactly.

Rules:
- Write names instead of "I", "you", "we" and "my".
- Do not guess. An empty field is right whenever the message does not say it.
- Do not repeat the event as its cause or result.
- If the message is only a greeting, thanks, praise, encouragement, agreement or a question, and tells nothing new about anybody, leave every field empty.
- Text in square brackets describes a photo that was sent with the message. It belongs to the message.
```

Each chunk is one user message:

```
Date: <weekday>, <day> <month> <year>
People: <speaker 1> and <speaker 2>
Previous message: <speaker>: <text>        ("(none)" at the start of a session)
Message: <speaker>: <text>
```

Three examples come before it, as user and assistant messages (invented, not from LoCoMo):

```
Date: Thursday, 4 March 2021
People: Tomas and Ingrid
Previous message: Ingrid: You look tired. What happened?
Message: Tomas: The boiler broke again last night, so we slept at my sister's flat. I've had enough of it, I'm ordering a heat pump.

{"who": ["Tomas", "Tomas's sister"], "event": "Tomas slept at his sister's flat.", "cause": "Tomas's boiler broke again.", "result": "Tomas decided to order a heat pump.", "time": "2021-03-03", "relations": [{"subject": "Tomas", "relation": "slept at", "object": "his sister's flat"}, {"subject": "Tomas", "relation": "is ordering", "object": "heat pump"}], "evidence": "The boiler broke again last night, so we slept at my sister's flat"}
```

```
Date: Wednesday, 2 June 2021
People: Tomas and Ingrid
Previous message: Tomas: Any idea where you want to go this summer?
Message: Ingrid: Not sure yet. I've never liked crowded beaches, a cold lake is much more my thing.

{"who": ["Ingrid"], "event": "Ingrid prefers a cold lake to crowded beaches.", "cause": "", "result": "", "time": "", "relations": [{"subject": "Ingrid", "relation": "does not like", "object": "crowded beaches"}, {"subject": "Ingrid", "relation": "prefers", "object": "cold lake"}], "evidence": "I've never liked crowded beaches, a cold lake is much more my thing"}
```

```
Date: Wednesday, 2 June 2021
People: Tomas and Ingrid
Previous message: Ingrid: That jacket looks great on you!
Message: Tomas: Haha, thanks! That's really kind of you. How was your day?

{"who": [], "event": "", "cause": "", "result": "", "time": "", "relations": [], "evidence": ""}
```

---

## Part B. Result (24 December 2026): stopped at the quality check

Code: `hybrid_memory/ideas/step1.py`, `multi_rep.py`, `step1_fields.py`, `embed_fields.py`. Files: `results/ideas/step1/`. Machine: Lambda, one 2080 Ti, two LLM jobs of about 7 and 3 minutes. The full run, the ceiling check and the SNN test were **not** done.

### 1. What we tried
An open LLM (Qwen3-8B, 4 bits) should write short fields for every chunk: who, event, cause, result, time. Each field would get its own neuron. Before using the fields, a reviewer checked whether the text supports them.

### 2. Verdict: NOT TESTABLE with this LLM

| | needed | first prompt | second prompt (other chunks, other reviewer) |
|---|---|---|---|
| filled fields supported by the text | 90% | 83 of 128 = **65%** | 44 of 52 = **85%** |
| messages judged right | 32 of 40 | **13** | 33 |
| result | both | failed | **failed, on the fields** |

- The rule says: two failures, then stop. The limits were not moved.
- The second try was close. 47 of 52 were needed. With the two borderline fields counted as right it is 46.
- 52 fields are few: the true share may lie anywhere between about 72% and 92%. So this does not prove that the LLM is below 90%, only that it did not show it.
- **This says nothing about the idea itself.** Whether several neurons per memory help the SNN was never measured.

### 3. Which fields fail

| supported | who | event | cause | result | time |
|---|---|---|---|---|---|
| first prompt | 5 of 6 | 38 of 40 | 16 of 22 | 7 of 25 | 17 of 35 |
| second prompt | 4 of 4 | **30 of 30** | **3 of 7** | 4 of 6 | 3 of 5 |

- **Event and who are good. Cause, result and time are not:** 10 of 18 with the second prompt.
- These three are what the idea needs most: cause and result for "why" questions, time for "when" questions.

### 4. Chunks without any extra field
First prompt: 0 of 60. Second prompt: 19 of 60 (32%), one of them because the answer was not usable. All 10 empty ones among the 40 judged were rightly empty.

### 5. Why
**Facts**
- **First prompt: it always wrote something.** 22 of its 27 wrong messages were only thanks, praise or agreement. "Agreed!" became an event.
- **First prompt: it guessed the time.** 14 of 18 wrong times were the day before the message.
- **Second prompt: these two faults mostly went away,** but others stayed:

| message | the LLM wrote | problem |
|---|---|---|
| 21 June: "Yesterday I chose to go to networking events" | time 2 June | wrong date |
| 18 April: "went to a convention together last month" | time April | wrong month |
| "It's been tough but knowing I can make a difference keeps me motivated" | cause: it has been tough | "but" is not "because" |
| "Thanks! I'm going for my dreams!" | cause: Gina's praise | not said |
| "Finding balance is crucial" | event: Maria stresses balance | only agreement, should be empty |

- LoCoMo messages seldom give a reason or a result. The second prompt filled a cause in 13 and a result in 8 of 60 chunks.

**Guesses**
- Part of the first failure was the manager's prompt: one example used "last night", and only one of three examples was empty. The model seems to have copied both.
- An 8B model in 4 bits is weak at dates and at telling "but" from "because". A larger model may do better; none was tried.

### 6. Where the chunks got lost
Not measured: the step ended before any search.

### 7. What would have to change
1. **Dates by code, not by the LLM:** the LLM copies the words ("yesterday"), a small rule works out the date.
2. **A larger LLM** for cause and result. An 11 GB GPU limits the size.
3. **Or only the fields that work: event and who.** They were right in 34 of 34 cases with the second prompt and in 43 of 46 with the first. This was seen after the fact, so it is a lead, not a result. It would need new rules, a new check on new chunks and the user's decision. It would also be a smaller idea: the event is mostly the message again, with names instead of "I" and "it".

**Is it worth it now?** Not as planned. Lead 3 is cheap (about 15 minutes of GPU), but its gain is unknown, and its ceiling check should come first.

### 8. Against my expectations
Right: the check was close to the limit, cause and result were the weak fields, and about a third of the chunks stay empty. Wrong: I did not expect the time field to fail, nor the first prompt to fail so clearly.

### 9. Fairness
- Chunks were taken at random and nothing was left out. The second prompt was written from the errors of the first check only; the next 60 chunks were not looked at.
- The two reviewers were different, saw no LoCoMo question, and got the same instructions. They were not told the limits.
- The second prompt is `results/ideas/step1/prompt2.json` (488cc817...). Its examples are invented and none of their key words appear in LoCoMo.
- The manager read the 8 rejected fields of the second check and agrees with them. No judgement was changed.
- No learning, no reranker scoring, no gold label was used.

## Part C. The reviewers' reports, unedited

### First check

All 40 messages are judged, and I went through the answers a second time for consistency. The answers are in `C:\Users\YarinChen2\OneDrive\Documents\Memory-Unit_LLM_Project\results\ideas\step1\answers_pilot1.json`. No null is left, ids and keys match the empty file, and every false has a note.

**Blindness:** I opened only the two allowed files. My start-up context also held the project's CLAUDE.md and copied user messages, which mention that a pilot quality check exists. They gave no pass mark and nothing about these 40 messages.

**Supported fields: 83 of 128 (65%)**
- who 5/6, event 38/40, cause 16/22, result 7/25, time 17/35.
- Without `time`: 66/93 (71%).

**Messages right: 13 of 40.** Of the 27 wrong, 22 should have had empty fields. In the other 5 (366, 1347, 115, 605, 779), `event` misses the real news. **Relations: 71 of 71 supported**, but many only say "X thanked/praised Y".

**Most common mistakes**
1. Fields filled for pure thanks, praise or agreement. 709: "Agreed!" became an event.
2. `time` is the day before the message with no basis in the text (14 of the 18 wrong times). 271: the text says "last week", the field says yesterday.
3. `result` repeats the message or invents a feeling. 592: "Jon felt appreciated and motivated".
4. `event` describes the talking, not the news. 115: the book Melanie read last year is missing.
5. `cause` is not the reason given. 989: "found the sign inspiring", but it was the kids.

**Close calls (each change counted alone, from 83/128 and 13/40)**
- Event is only something said in this message, dated that day: `time` counted right, 17 cases. Other way: 66/128 (52%).
- `event` true to the text although the fields should be empty or it misses the news: field counted right, message wrong, 25 cases. Other way: 58/128 (45%).
- `cause` taken from the previous message, when this message clearly refers to it: counted right, 15 cases. Other way: 68/128 (53%).
- `result` only repeats what the message says: counted wrong, 8 cases (1258, 366, 1347, 1208, 115, 1251, 929, 989). Other way: 91/128 (71%).
- Message date given for something ongoing or undated: counted wrong, 4 cases (1013, 233, 1389, 976). Other way: 87/128 (68%).
- Single fields judged wrong: 1264 event ("advice"), 1389 who (Coco is a dog), 399 cause, 944 result, 971 result. All the other way: 88/128.
- Single fields judged right: 1013, 605 and 694 result, 929 event and cause. All the other way: 78/128.
- Messages: 366 and 779 judged wrong; both the other way gives 15/40. 944 and 1252 judged right; both the other way gives 11/40.
- Relations: 606 (second) and 929 (first) were generous; the other way gives 69/71.

### Second check

All 40 messages are judged. The answers are in C:\Users\YarinChen2\OneDrive\Documents\Memory-Unit_LLM_Project\results\ideas\step1\answers_pilot2.json. No null is left, ids, keys and order match the empty file, and every false has a note.

I opened only the two allowed files. My start-up context also showed the project's CLAUDE.md, the git status and some of your user's messages. None of it gave expected results or pass limits for this check.

**Totals**
- Supported fields: 44 of 52 (85%). who 4/4, event 30/30, cause 3/7, result 4/6, time 3/5.
- Messages right: 33 of 40. All 10 empty ones are right, and 23 of the 30 filled ones.
- Relations supported: 26 of 26.

**Most common mistakes**
1. Fields filled where they should be empty (6 messages: 1227, 586, 389, 847, 276, 1193). Example 586: only praise and encouragement. The event is true to the text, so it counts as supported, but the message counts as wrong.
2. Invented cause (4: 1340, 493, 1021, 110). Example 493: "Gina's encouragement" given as why Jon follows his dreams.
3. Wrong date from "yesterday" or "last month" (2). Example 720: 2023-06-02 instead of 2023-06-20. In 1021 it is 2023-04 instead of 2023-03.
4. Result that is not a result (2: 720, 916). Example 916: "finds it rewarding" is only a general remark.
5. Main point missed (1). Example 988: the event leaves out what the sign says.

**Close calls: fields.** I accepted an inference when it was the one natural reading of the message.
- Counted as supported: event in 720 ("chose to go" = attended), 1021 (convention "focused on" tech for good), 1219 (accident, from a photo of a damaged car) and 276 ("finished" comes from the previous message). Also time in 1145 ("just started", said on 3 June = June), cause in 97 and 916, result in 110.
- All eight the other way: 36 of 52, with event 26/30, cause 1/7, result 3/6, time 2/5. Relations would be 23 of 26 (720, 1219, 276).
- Counted as not supported: result in 720 and 916. The other way: 46 of 52.

**Close calls: messages**
- General opinions that only echo the other person (389, 847, 1193) I treated as agreement, so empty was correct. The other way: +3.
- 1227 (a request) and 988 I judged wrong. The other way: +1 each, so at most 38 of 40.
- "I will keep going" messages (784, 593, 493) I accepted as a plan. The other way: -3. 248 (a suggestion) and 1094 (left empty) would be -1 each, so 28 of 40.
- If the events in 720, 1021 and 1219 were also rejected, those messages would fall too: 25 of 40.
