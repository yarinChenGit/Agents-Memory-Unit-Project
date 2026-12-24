*Review of the frozen rule by an independent agent. Its proposals are NOT applied; the user decides, 24 December 2026, saved word for word by the manager.*

**Verdict: the design is sound, but the rule needs five changes before any real question is scored.** The pilot can go on. Nothing was changed.

## Changes for the user to decide

**1. The winner may be worse than today.** B and C never look at system 1. If the questions hurt the index, 4 or 2 can "pass" by hurting less. Add:
> A candidate must also beat system 1 (gain at least 0.01, interval above 0, p < .05, hit@1 at most 0.01 lower). Otherwise there is no candidate. If B and C both pass, the candidate is 2 or 4, whichever has the higher recall@20.

**2. Merge weight is mixed with learning.** 4 may use SNN weight 2 while 3 uses 1. Saved results (`results/snn_unique/per_conversation.json`): weight 2 alone, untrained, moves recall@20 from .816 to .781, more than three times the 0.01 margin. Add:
> A, B and C also need a win over a twin with the same merge weights (interval above 0, p < .05). Twin for A and C: no generated questions. Twin for B: no word synapses. If 4 beats only its twin: "learning helped, but the merge weight cost more."

**3. "Not needed" claims too much.** B can fail through noise. Replace with:
> "Not needed" only if the upper end of B's interval is below +0.02. Otherwise: "not shown to add anything."

**4. D is narrower than "the neurons help", and tilted towards 2.** System 5 borrows 2's word gain and 2's word weights, which were learned from spike times. D therefore tests only the sparse code against a plain cosine. Untrained, that difference is already +.007 at weight 1 and -.006 at weight 2. Add:
> 5 keeps 2's merge weight but picks its own word gain. If D passes: "with the same learned words, the neuron code beat a plain centred cosine", not "learning needs neurons". If D fails: "not shown". The untrained difference is reported beside it.

**5. "Better final answers"**: no answers are measured. Replace with:
> "Better first chunk", tested as candidate minus system 1.

## Open choices, with my proposal

- **Held-out question:** one random question per chunk (fixed seed), only from chunks with at least 2. The literal 5th may always be "indirect".
- **Choosing settings:** one choice for all conversations and seeds. Ties: smaller value.
- **Chunk without questions (system 3):** use its own similarity.
- **Embedding:** with the BGE question prefix, one vector for all uses.
- **Training:** store all chunks first, then chunk order, top 50 fired. 4 reuses 2's synapses.
- **System 5:** max(0, centred cosine) / best + gain x word input / best; keep above 0.3 of the best; top 50; ties to the smaller ID. Swap test as in the LIMIT test.
- **BM25:** append each question once; k1 and b unchanged.
- **Statistics:** average seeds first; Holm on all four two-sided p; unrounded limits; 20,000 sign flips.
- **Copied questions:** remove the matching generated ones and retrain; decides nothing.
- **Report conversations 0, 1 and 2 separately.** The SNN's earlier gain was -.038 in conversation 1.

## Fine as it is

- **Holm** is valid, but strict: the smallest p must be below .0125.
- **Leave-one-out** uses no right answers. The held-out question comes from the same LLM output, so it probably favours heavy use of the questions. State this as a limit.
- **"Learning rate has no effect"** is true (code, and a test on invented vectors).

## Not checked

The frozen hash (I did not open `colab_genq/`), the 383 count, the LLM, the times, and real spike times. No analysis code exists yet.
