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
