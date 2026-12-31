# Step 3: where the Lambda jobs run

At most 3 Lambda jobs, one at a time. A line is added before the job starts.

| time (24 December 2026) | job | machine | what happened |
|---|---|---|---|
| 17:26 | the 383 questions, 5 rewrites each | Lambda, job 1 of 3 | 377965: done 17:27, 383 answers, all valid on the first try; GPU released. The gte_mb check at its end could not run: the copy of the model was not finished (0.14 MB/s) |
| 17:28 | automatic check | laptop | 5 of 1,915 rewrites dropped (3 for a new name or number, 2 nearly the same) |
| 17:29 | leak check, 40 questions | fresh reviewer, empty session | **FAILED: 10 of 40 questions have a rewrite that seems to contain the answer (limit 2).** By kind: first person 9, keywords 4, broader 2, everyday 0, statement 0. No search was run with the rewrites. The step waits for the user |
| 17:29 | meaning check, 100 rewrites (reported only) | second fresh reviewer, empty session | 94 same, 6 changed, 0 wrong person |
| 17:30 | count by code (reported only) | laptop | 47 of 383 questions have a rewrite with a new word of the real answer; with swapped answers 19 on average (`answer_words_luck.json`, not in the frozen rules) |
| 17:39 | second try (PRE_3_TRY2.md): the 383 questions, 5 new rewrites each | Lambda, job 2 of 3 | 377966: done 17:43, 383 answers, all valid on the first try; GPU released. gte_mb check not possible yet (copy of the model unfinished) |
| 17:45 | automatic check, second try | laptop | 7 of 1,915 rewrites dropped, all nearly the same as the question |
| 17:46 | leak check, 80 other questions | new empty session | **PASS: 2 of 80 questions (limit 4)**, both "unsure"; keywords 2, statement 1 |
| 17:46 | meaning check, 100 rewrites (reported only) | second new empty session | 95 same, 5 changed, 0 wrong person |
| 17:45 | count by code | laptop | 21 of 383 questions are marked: a rewrite has a new word of the real answer (first try: 47) |
| 17:51 | ceiling, before any learning | laptop | GO ON: a rewrite brings in 28 of 131 missing chunks (gain .044); 13 of them are right for another question too; usable for new questions 49 chunks (.057), but only 2 of these (.003) need a rewrite |
| 17:53 | REWRITE-AT-QUERY | laptop | recall@20 .8039 against .8156, -.0117 [-.0226, -.0018], p .027: HARMFUL |
| 18:25 | teacher scores: 128,640 pairs (step3/pairs1, pairs.npz 58c812cd…), after the check on 500 saved scores | Lambda, job 3 of 3 | 377975: done 18:30. Check of 500 saved scores OK (largest difference 0.000005); 128,640 scores in 251 s, none cut; scores.npz 28b12120…; GPU released |
| 18:33 | learning, both tests | laptop | IDEA -.0123 (new questions), -.0086 (asked again) |
| 18:43 | final review | new empty session without tools; its script was run on the laptop | all numbers agree |
