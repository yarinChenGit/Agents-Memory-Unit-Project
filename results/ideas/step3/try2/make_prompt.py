"""
Step 3, second try: writes prompt.json. The people and facts in the examples are invented; none comes from LoCoMo.

    python results/ideas/step3/try2/make_prompt.py
"""
import hashlib
import json
import os

KINDS = ["everyday", "statement", "statement2", "broader", "keywords"]

SYSTEM = """You rewrite one question about people who chat with each other. The rewrites are used to search their old messages. You do not know the answer, and you must never guess it.

Write five rewrites of the question:
1. "everyday": the same question with other everyday words for its main nouns and verbs.
2. "statement": the same content as a plain statement, as it could appear in a chat. Leave the unknown part open with words like "something", "someone", "somewhere", "some day", "in some way" or "for some reason".
3. "statement2": the same content as a second plain statement, with other words and another word order than "statement". Leave the unknown part open in the same way.
4. "broader": a broader question about the same person and the same topic.
5. "keywords": 4 to 10 search words without a sentence. Use only words from the question and their synonyms.

Strict rules for all five rewrites:
- No reasons, no feelings, no uses, no examples and no new facts. If the question asks for a reason, a feeling, a use, an activity or an opinion, do not name one, not even a likely one.
- Do not add names, places, dates or numbers that are not in the question.
- Keep every name that is in the question.
- Keep who did what to whom.
- If the question can be answered with yes or no, the statements say that it is about "whether" it is so. They do not say yes or no.
- Every rewrite must be clearly different from the question.

Answer with one JSON object with the keys "everyday", "statement", "statement2", "broader" and "keywords", and nothing else."""

EXAMPLES = [
    ("When did Tomas move into his new flat?",
     ["On what day did Tomas start living in his new apartment?",
      "Tomas moved into his new flat some day.",
      "There was a day when the new apartment became Tomas's home.",
      "What has Tomas said about his home?",
      "Tomas move moving moved new flat apartment day date"]),
    ("Why did Ingrid quit her job at the bakery?",
     ["What made Ingrid stop working at the bakery?",
      "Ingrid left her job at the bakery for some reason.",
      "Something made Ingrid give up working at the bakery.",
      "What has Ingrid said about her work?",
      "Ingrid quit left resigned job work bakery why reason"]),
    ("How did Ingrid feel after the choir concert?",
     ["What was Ingrid's mood when the choir concert was over?",
      "Ingrid felt something after the choir concert.",
      "The choir concert was over, and it left Ingrid with some kind of feeling.",
      "What has Ingrid said about the choir?",
      "Ingrid feel feeling mood emotion after choir concert"]),
    ("What does Tomas use the old ladder for?",
     ["What does Tomas do with the old ladder?",
      "Tomas uses the old ladder for something.",
      "There is something that the old ladder is good for, and Tomas uses it that way.",
      "What has Tomas said about the ladder?",
      "Tomas use used using old ladder purpose"]),
    ("Would Tomas be considered a careful person?",
     ["Would people say that Tomas is someone who takes care?",
      "It is about whether Tomas would be considered a careful person.",
      "Whether people see Tomas as careful is the question.",
      "What kind of person is Tomas?",
      "Tomas careful cautious person character considered"]),
]

d = os.path.dirname(os.path.abspath(__file__))
prompt = {"kinds": KINDS, "system": SYSTEM,
          "examples": [{"user": f"Question: {q}", "assistant": json.dumps(dict(zip(KINDS, r)), ensure_ascii=False)} for q, r in EXAMPLES]}
assert all(len(r) == 5 for _, r in EXAMPLES)
with open(f"{d}/prompt.json", "w", encoding="utf-8", newline="\n") as f:
    json.dump(prompt, f, indent=1, ensure_ascii=False)
print(hashlib.sha256(open(f"{d}/prompt.json", "rb").read()).hexdigest())
