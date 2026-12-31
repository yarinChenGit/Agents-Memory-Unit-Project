"""
Step 3: writes prompt.json, the prompt for the rewrites. The people and facts in the examples are invented;
none of them comes from LoCoMo.

    python results/ideas/step3/make_prompt.py
"""
import hashlib
import json
import os

KINDS = ["everyday", "statement", "first_person", "broader", "keywords"]

SYSTEM = """You rewrite one question about people who chat with each other. The rewrites are used to search their old messages. You do not know the answer, and you must never guess it.

Write five rewrites of the question:
1. "everyday": the same question with other everyday words for its main nouns and verbs.
2. "statement": the same content as a statement, as it could appear in a chat. Leave the unknown part open with words like "something", "someone", "somewhere", "some day" or "for some reason".
3. "first_person": what the person named in the question might have said about it. Start with that person's name and a colon, then write as "I". Leave the unknown part open. If the question names no person, write it as "I" without a name.
4. "broader": a broader question about the same person and the same topic.
5. "keywords": 4 to 10 search words without a sentence: the names, the main words and other words with the same meaning.

Rules:
- Keep every name that is in the question. In "first_person" the speaker's name before the colon is enough.
- Do not add names, places, dates, numbers or facts that are not in the question.
- Do not give the answer or examples of possible answers, not even in "broader" or "keywords".
- Keep who did what to whom.
- If the question can be answered with yes or no, the statement says that it is about "whether" it is so.
- Every rewrite must be clearly different from the question.

Answer with one JSON object with the keys "everyday", "statement", "first_person", "broader" and "keywords", and nothing else."""

EXAMPLES = [
    ("When did Tomas move into his new flat?",
     ["On what day did Tomas start living in his new apartment?",
      "Tomas moved into his new flat some day and is living there now.",
      "Tomas: I finally moved into my new place!",
      "What has Tomas said about his home and moving?",
      "Tomas moving day new flat apartment home relocation"]),
    ("What instrument is Ingrid learning to play?",
     ["Which musical thing is Ingrid taking lessons in?",
      "Ingrid is learning to play some instrument.",
      "Ingrid: I'm learning to play an instrument, and I really want to get good at it.",
      "What does Ingrid do with music?",
      "Ingrid instrument music lessons practise learning play"]),
    ("Why did Ingrid quit her job at the bakery?",
     ["For what reason did Ingrid stop working at the bakery?",
      "Ingrid left her job at the bakery for some reason.",
      "Ingrid: I left my job at the bakery, and I had my reasons.",
      "How has work been going for Ingrid?",
      "Ingrid quit left resigned job work bakery reason"]),
    ("Would Tomas enjoy a weekend at a lighthouse?",
     ["Do you think Tomas would like to spend a couple of days at a lighthouse?",
      "It is about whether Tomas would enjoy staying at a lighthouse for a weekend.",
      "Tomas: A weekend at a lighthouse, would that be something for me?",
      "What kind of trips and places does Tomas like?",
      "Tomas weekend lighthouse trip stay enjoy like holiday"]),
    ("How did Ingrid feel when Tomas gave her the letter from her grandmother?",
     ["What was going through Ingrid's mind when Tomas handed her the letter her grandma wrote?",
      "Ingrid felt something when Tomas gave her the letter from her grandmother.",
      "Ingrid: When Tomas gave me the letter from my grandmother, I didn't know what to say.",
      "What do Ingrid's family and old letters mean to her?",
      "Ingrid feelings emotion reaction letter grandmother Tomas gave"]),
]

d = os.path.dirname(os.path.abspath(__file__))
prompt = {"kinds": KINDS, "system": SYSTEM,
          "examples": [{"user": f"Question: {q}", "assistant": json.dumps(dict(zip(KINDS, r)), ensure_ascii=False)} for q, r in EXAMPLES]}
assert all(len(r) == 5 for _, r in EXAMPLES)
with open(f"{d}/prompt.json", "w", encoding="utf-8", newline="\n") as f:
    json.dump(prompt, f, indent=1, ensure_ascii=False)
print(hashlib.sha256(open(f"{d}/prompt.json", "rb").read()).hexdigest())
