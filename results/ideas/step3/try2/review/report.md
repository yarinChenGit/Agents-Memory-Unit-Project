REPORT

**Serious or worth stating next to the result**
1. I found no error in the code that would change the verdict. I have read the code but run nothing.
2. HARMFUL is a word about size, not proof. IDEA is -.0123 with interval [-.0251, -.0004] but p = .057. The harness gives HARMFUL below -.01 without a significance test. The master file is not in my text, so I can only check this word against `harness.verdict`.
3. The whole loss comes from conversation 0 (.818 to .781), where the setting "gain 1, x1" was chosen. Conversations 1 and 2 rise slightly. With "gain 0.1, x1" everywhere, IDEA is at .8147 against .8156. No IDEA setting beats today, so "no benefit" is safe, but "harms" is less so.
4. The main test could hardly test the idea. Only 2 chunks (.003) for new questions need a rewrite; the other .055 of the ceiling exists without rewrites. This was written down before learning.
5. T_NEG does nothing. It came out at 4.2 to 5.5, so almost every question gives three -1 (2.99) against 0.5 to 0.75 +1. This follows the rules, but "-1" then means "lowest three", not "bad", and may explain part of the loss.
6. Not done: hit@1 and recall@5 after A0+A3, which section 7 asks for. 4,510 scores are missing, and the three jobs are used up. This cannot rescue IDEA, but ORACLE's "PASSED so far" stays open.

**Leaks**
7. Small indirect leak, allowed by the rules: thresholds use right chunks from all three conversations. The left-out conversation therefore slightly affects the rewards, and so the settings chosen for it.
8. Thresholds never use the tested group. Test questions are asked before they are learned. Same-text questions share a group. Real answers are used only to mark questions.
9. The second prompt was written after the first leak check. Its new examples (feeling, use, yes-or-no) copy question types, but the content is invented. The new check used 80 other questions.
10. Today's settings, R = 2 and the learning gains come from earlier tuning, apparently on these same conversations. All results are tuning results.

**Information given to the systems**
11. IDEA: correct. Rewrites 1-4 affect only the judged set and +1; learning uses the original words; keywords appear only in the second test.
12. NO-REWRITE: correct. Its judged set, z values, +1 and thresholds use only the original question.
13. PLAIN: correct. It uses IDEA's +1 only, without the test group in the main test. In BM25's place it has no SNN and starts at .789, so IDEA - PLAIN also measures the missing SNN.

**Smaller points**
14. CLARIFICATIONS_TRY2 point 1 (rewrites or neurons "help" only if also true without marked questions) is not joined in the code. Both answers are "false", so nothing changes.
15. Ceiling point 2 also counts another question with the same text as "another question".

**Hashes and times**
16. All hashes shown for the frozen files match. Second rules 17:38:28, rewrites 17:44:33, ceiling 17:49:59, teacher scores 18:31:09, result 18:36:01. Both code files are older than the ceiling and were not changed later.
17. Clock times inside the texts are unreliable. CLARIFICATIONS.md says "added at 17:30", but the file is from 17:25:55; the second one says 17:55, but is from 17:51:26. By file time, both came before the results they concern.
18. File times can be changed and there is no outside time stamp. FROZEN_3.json and JUDGE_3.md are missing from the time list.
19. Not shown, so not checked: the rewrite and scoring jobs, run_judges.py (empty sessions), step4.split, bench_data, bonus_test, step1_fields.

**Memory check and verdict words**
20. The memory check follows section 3: 21 marked questions, same settings, (a) reported everywhere. IDEA gains .01 in neither test (-.0123, -.0086), so skipping (b) is right. Without marked questions IDEA is at -.0119, so the finding stays.
21. The check is weak by design: it misses synonyms, one-digit numbers and yes/no answers.
22. REWRITE-AT-QUERY: HARMFUL (-.0117, p .027). Second test: NO GAIN SHOWN. "Rewrites help" and "neurons help": both no. All follow from the harness.
23. The task names the saved lists `learn_IDEA_...`, but the code writes `learn2_IDEA_...`. My script accepts both and checks the groups stored inside.

VERDICT BEFORE THE RECOUNT: rules kept in all that decides, no leak that could flatter IDEA; HARMFUL follows from the words, but should be reported as "no gain, loss not significant (p = .057)", with hit@1 open.

The script below has not been run.
