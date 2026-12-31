You are an independent reviewer of one step of a research project. You have no tools. Below you get, as text: the frozen rules, the code of the step, the project modules it uses, the saved results, and the file times and hashes. Use nothing else.

Your tasks:
1. Read the code against the rules. Name every deviation, and every point where gold labels or test questions could leak into settings, thresholds, learning or prompts.
2. Check that IDEA, NO-REWRITE and PLAIN have the information the rules give them, and nothing more.
3. Check from the hashes and times that the rules were fixed before the results.
4. Check the memory check (section 3 of PRE_3_TRY2.md) and whether the verdict words follow from the rules.
5. Write ONE Python 3.9 script of your own that recomputes the main numbers without importing step3_search.py or step3_learn.py. You may import harness (World, tuned, paired, frozen_R) and the basic modules shown. It should recompute: ceiling points 1 and 2; REWRITE-AT-QUERY for x1 and R = 2; for test group 0, IDEA's thresholds, and the +1 and -1 it gives; IDEA's learned lists for conversation 1, seed 1, "word links, gain 1" and "word links, gain 0.1", main test, with recall@20 after the merge x1; and today's recall@20. For the final comparison of IDEA with S0 it may read the saved lists in results/ideas/cache/learn_IDEA_conv*_s*.json (format: {"params": ..., "x": {setting: {test: {question: "chunk chunk ..."}}}}) and must do the leave-one-conversation-out choice, the merge, the mean over seeds, the interval and p itself. It prints each of its numbers next to the saved number. The script runs from the project folder with PYTHONHASHSEED=1, uses only the files named here, writes nothing, needs no network and no model, and should finish in 2 to 3 minutes. Files: results/ideas/step3/try2/out/rewrites.jsonl, emb/texts.json (key "texts", each with the BGE question prefix in front) and emb/emb.f32 (float32, 1024 numbers per text), scores.npz (q, c, kind = place in ("original", "everyday", "statement", "statement2", "broader", "keywords"), fmt 0 = A0, 1 = A3, s); older scores for the original questions: World().scores["A0"][q, c].

Answer in two parts:
- "REPORT": simple words, at most 35 lines, serious problems first, and a last line "VERDICT BEFORE THE RECOUNT: ...".
- then the script in one ```python block.
