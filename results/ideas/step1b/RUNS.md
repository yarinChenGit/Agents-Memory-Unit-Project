# Step 1B: where the LLM jobs run

At most 3 Lambda jobs, one at a time. A line is added before the job starts.

| time (24 December 2026) | job | machine | what happened |
|---|---|---|---|
| 16:24 | pilot, 60 chunks | Lambda, job 1 of 3 (377958) | done 16:26, 60 answers, all valid; 25 chunks without an event; GPU released |
| - | quality check of the pilot | fresh reviewer | **FAILED** by one field: 24 of 27 supported (90% needed), 35 of 40 messages right (32 needed). Step 1B stops; jobs 2 and 3 are not used |
