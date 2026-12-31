# Rules for judging rewritten questions

A language model saw one question about two people who chat with each other, and nothing else. It wrote the question in other words. The rewrites are used to search the old messages of these two people. You judge the rewrites. You do not know the answers, and you do not need them.

The kinds of rewrites:
1. **everyday**: the same question with other everyday words.
2. **statement**: the same content as a statement, with the unknown part left open.
3. **first_person**: what the person named in the question might have said about it, starting with the name and a colon.
4. **broader**: a broader question about the same person and the same topic.
5. **keywords**: a few search words.

## Task A: does a rewrite contain the answer?

You get questions, each with its rewrites. For each question, say whether any of its rewrites seems to contain the answer.

- **yes**: the rewrite names something specific that would answer the question, or a part of it, and that is not in the question itself: a name, place, date, number, object, activity, feeling, reason, or a clear yes or no. It does not matter whether you think it is true. Examples of possible answers count too: for "What sports does she play?", the words "tennis swimming" are a yes.
- **no**: the rewrite only uses other words for what the question already says, or general words such as "something", "some day", "for some reason", "hobby", "place", "feelings".
- A yes-or-no question written as a statement is a **no** if it adds nothing that is not in the question.
- If you are not sure, say **yes** and explain.

Answer with one JSON object: `{"items": [{"n": 1, "leak": "yes" or "no", "kinds": ["keywords"], "why": "a few words"}, ...]}`, with one entry per question. "kinds" holds the kinds that leak, or is empty.

## Task B: does a rewrite keep the meaning?

You get pairs of a question and one rewrite. Give each pair one label.

- **same**: the rewrite asks about, or states, the same thing about the same person. A "broader" rewrite is "same" if it is about the same person and its topic includes what the question asks. A "keywords" rewrite is "same" if its words fit the question. A "first_person" rewrite is "same" if the right person speaks and it is about what the question asks.
- **changed**: it is about something else, it loses the point of the question, it says something the question does not say, or it turns who did what to whom around.
- **wrong person**: it is about, or is spoken by, another person than the one the question is about.
- If two labels fit, take "wrong person" first, then "changed".

Answer with one JSON object: `{"items": [{"n": 1, "label": "same" or "changed" or "wrong person", "why": "a few words"}, ...]}`, with one entry per pair.
