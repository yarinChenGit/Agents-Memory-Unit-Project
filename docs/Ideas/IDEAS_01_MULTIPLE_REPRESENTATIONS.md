# Step 1: several representations per memory

Follow the rules in IDEAS_00_MASTER.md.

## The idea

Today each chunk has one neuron, whose links mix everything in the chunk. A question about the *result* of an event may not match a chunk that is mostly about something else.

Give each chunk several neurons, each describing it from a different side. All of them point to the same chunk ID. If any one of them matches the question well, the chunk is found.

**Example.** Chunk: *"Lost my job as a banker yesterday, so I'm gonna take a shot at starting my own business."*

| Neuron | Text it stands for |
|---|---|
| full | the original chunk |
| who | Jon |
| event | Jon lost his job as a banker |
| cause | Jon lost his job |
| result | Jon decided to start his own business |
| time | the day before the session date, as an absolute date |

"Why did Jon start a business?" can now match the *cause* and *result* neurons directly.

**How this differs from what failed before:** the generated-questions test asked an LLM to invent questions. Here it only describes what the chunk says, and empty fields are allowed.

## 1.1 Extraction with an LLM

- Model: Qwen3-8B-AWQ with the pinned revision already used for the question pilots, on Colab.
- Input per chunk: the chunk, its speaker, its session date and the previous turn. **Never** a LoCoMo question.
- Output: strict JSON.

```json
{
  "who": ["Jon"],
  "event": "Jon lost his job as a banker.",
  "cause": "Jon lost his job.",
  "result": "Jon decided to start his own business.",
  "time": "2023-01-19",
  "relations": [
    {"subject": "Jon", "relation": "lost", "object": "job as a banker"},
    {"subject": "Jon", "relation": "plans to start", "object": "own business"}
  ],
  "evidence": "Lost my job as a banker yesterday"
}
```

Rules for the prompt:
- Replace "I", "you" and "we" with names, using the speaker and the previous turn.
- `event` may also be a fact, a plan or a preference ("Melanie loves pottery").
- Turn "yesterday" or "last week" into a date using the session date. Leave `time` empty if unsure.
- Leave every field empty that the text does not support. Greetings and thanks get empty fields.
- `evidence` must be copied word for word from the chunk or the previous turn.
- Include three examples in the prompt: a rich chunk, a chunk with only a fact, and a pure greeting. Do not take the examples from LoCoMo.

`relations` is for Step 2. Extract it now, so we need only one LLM run.

**Automatic checks:** valid JSON; evidence really is in the text; names appear in the chunk, the previous turn or the speaker list; dates are valid and not after the session date unless the text is about the future. A field that fails becomes empty. Report how many.

**Quality check before the full run:** 60 chunks as a pilot, 40 of them judged by a fresh reviewer who sees no LoCoMo questions. Needed: at least 90% of the filled fields are supported by the text, and at least 32 of 40 chunks have the main event or are correctly left empty. One prompt revision with new chunks is allowed. If it fails twice, the verdict is NOT TESTABLE with this LLM; explain it and stop.

Then run all 1,451 chunks.

## 1.2 Ceiling check

For each question whose right chunk is missing from S0's top 20: embed every field text, and find the rank of the right chunk when each chunk is scored by its **best** field, for each field separately. Count how many right chunks reach the top 20 with at least one field. That count gives the ceiling. Below 0.02 recall@20: NO ROOM.

## 1.3 Build the SNN version

- Embed all field texts with the same BGE-large revision as the chunks, on Colab. Check 50 texts against the laptop.
- For each chunk `c` and each non-empty field `f`, create a neuron `(c, f)`. The existing full-chunk neuron stays as field "full".
- Wire each one exactly as chunks are wired today: names, topics (3 nearest prototypes) and the sparse code of that field's embedding. Use the same prototypes, projection and centring as today.
- Current of a field neuron: the same sum of active features times weights as today.
- **Normalise per field:** divide by the largest current of that field for this question. Otherwise fields with short texts would win or lose automatically.
- Multiply by a gain: `full` = 1, every other field = `g`.
- Each field neuron fires by today's LIF rule and relative threshold. **A chunk's spike time is its earliest field spike.** Its other field neurons are then silenced, so one chunk appears once.
- Global inhibition counts chunks, not field neurons.

**Optional gate by question type** (no LLM): "why" raises cause and result; "when" and "how long" raise time; "who" raises who. Raised means gain 1 instead of `g`.

**Settings (12):** g in {0.5, 0.75, 1.0} x gate {off, on} x merge weight {x1, x2}.

## 1.4 PLAIN version

Same fields, same embeddings, same names, no neurons: score each field with today's plain "same clues" search from the fair LIMIT test, normalise per field, apply the same gains and gate, and take each chunk's best field.

## 1.5 Extra checks

- **Which field helps?** Remove one field at a time from the best setting.
- **More text or better structure?** Compare with one longer neuron that holds all field texts joined together. If that does equally well, the separate neurons are not what helps.
- **Fairness to short chunks:** do chunks with more filled fields rise just because they have more chances? Report the average number of fields for new finds, for wrong chunks that came in, and for all chunks.

## 1.6 For the "why" file

Answer these too:
- Which question types gained, and which lost?
- In how many failures was the needed field empty or wrong (representation), and in how many was it right but not matched (activation or ranking)?
- Show the LLM's output for the ten examples.

Write `docs/ideas/RESULT_1.md`, update the scoreboard, then **stop and wait for "next"**.
