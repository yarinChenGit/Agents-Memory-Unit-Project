# Step 1: where the LLM jobs run

Each job runs on one machine only. A line is added before the job starts.

| time (24 December 2026) | job | machine | what happened |
|---|---|---|---|
| 14:28 | - | Colab | asked once for a T4: refused (usage limit). Nothing ran, no session used |
| 15:41 | setup (no GPU) | Lambda, job 377941 | finished after 1 h 31 min |
| 15:42 | pilot1, 60 chunks | Lambda, LLM job 1 of 3 (377956) | done 15:49, 60 answers, all valid on the first try; writing took 27 s, loading the model 343 s; GPU released |
| - | quality check of pilot1 | fresh reviewer | **FAILED**: 83 of 128 fields supported (90% needed), 13 of 40 messages right (32 needed) |
| 16:02 | pilot2, the next 60 chunks, new prompt `prompt2.json` (488cc817...) | Lambda, LLM job 2 of 3 (377957) | done 16:05, 60 answers, 1 of them unusable after two tries; writing took 29 s; GPU released. Last try: if it fails too, Step 1 is NOT TESTABLE |
| - | quality check of pilot2 | another fresh reviewer | **FAILED**: 44 of 52 fields supported (90% needed), 33 of 40 messages right (32 needed). Step 1 stops; LLM job 3 (full run) is not used |
