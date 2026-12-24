# One retest of the speed of A0+A3

*Plan written 24 December 2026. Conditions fixed by the user before the retest. The user's decisions are recorded below.*

## The first timing (24 December, finished 01:03:39)

| seconds per question, reranking only | average | median | slowest | questions over 5 s |
|---|---|---|---|---|
| A0 | 1.90 | 1.97 | 2.39 | 0 of 12 |
| **A0+A3** | **5.35** | 5.85 | 6.73 (question 316) | 8 of 12 |

- **Conditions:** 12 tuning questions, 480 pairs, 10 threads, charger in, no other Python program, 1% processor load before the start. The power mode was "Best performance" when checked after the run.
- **Not rested:** a long job had ended about two minutes earlier. The first two questions averaged 3.5 s, the other ten 5.7 s. Temperature was not measured.
- **Result: over the limit of 5 s on average.**

## The user's decisions (24 December, 02:29, before the retest)

- **Option a:** first repeat the old 100-pair test. The retest is valid if that is within 20% of 1.13 s per question (0.904 to 1.356 s).
- **The limit does not change:** at most 5 s per question **on average** for A0+A3. **This result is final.**
- **820 pairs** outside the live-scoring budget, for this retest only: 100 for the old test, 720 for the 12 questions.
- The laptop is free now. Wait 30 minutes with nothing running, then do the retest.
- No new experiments. The held-out check is not run.

Fixed at the same time by the manager, so that nothing is decided after a number is seen:

- **If the old test is outside the range, the retest stops there.** The 12 questions are not timed, and the first result stands.
- The old test is repeated as it was: the same 100 LoCoMo tuning pairs in one call, batches of 16, seconds per question = 20 / (pairs per second). Only its warm-up uses invented text, so that no more than 820 real pairs are scored.
- "Nothing running" = for 30 minutes in a row no keyboard or mouse input and no other Python program, and at most 10% processor load on average. If something disturbs this, the 30 minutes start again, for at most 90 minutes in total. If that fails, nothing is timed and the user is asked.
- The numbers for A0 alone and A0+A3 come from the same run. A0 alone is reported but no longer decides whether the retest is valid.

## The retest: conditions fixed by the user before that

1. The laptop has been idle for 30 minutes.
2. The charger is in.
3. Power mode "Best performance".
4. Nothing else is running.
5. A0 alone and A0+A3 are timed on the same questions, alternating.
6. ~~Valid only if A0 alone averages within 20% of its earlier 1.13 s.~~ Replaced by option a above.
7. If valid, the result is final: at most 5 s per question on average passes. **Both timings are reported.**
8. **One retest only.** If it is not valid, the first result stands and there is no third timing.

## Details I propose

- **Questions:** the same 12 as in the first timing, so both can be compared directly.
- **Alternating:** for each question, A0 alone (20 pairs) and A0+A3 (40 pairs); odd questions start with one, even questions with the other. 720 pairs, about 1 to 2 minutes. No pauses between questions, because pauses would hide a slowdown.
- **How the 30 minutes are checked:** the script starts, waits, and refuses to go on if there was keyboard or mouse input, another Python program, or processor load above 10% on average. Claude's own program stays open but does nothing. The model is loaded after the wait; the warm-up is the same as the first time.
- **Recorded:** power mode, charger, processor load and speed before, during and after; the time of every question in order, so a slowdown is visible.
- A new script and a new result file. The first result is not touched.

## A problem that was settled before the retest (option a)

**The 1.13 s was measured in a different way.** The old test scored 100 pairs in one call, sorted by length. Real use scores 20 per question, which wastes more work on filling up short texts. The reviewer estimates that A0 would take **about 1.35 s per question even on a rested laptop** (`docs/REVIEW_CONTEXT_RERANK.md`, finding 2). The upper end of the valid range is 1.36 s. So the retest could be declared invalid because of the method, not the laptop.

| choice | what it means |
|---|---|
| **a (recommended)** | Check the laptop with the old test itself: the same 100 LoCoMo pairs, scored in the same way, before the retest. Valid if within 20% of 1.13 s. Then time A0 and A0+A3 as above. 100 more pairs |
| b | Keep the rule as it is and accept that a rested laptop may fail the check |
| c | Compare A0 with 1.35 s instead (valid: 1.08 to 1.62 s). This number is an estimate |

After a valid pass, the held-out check still needs its own separate OK.
