# Step 3: points the frozen rules left open

Decided before any rewrite or search result existed (24 December 2026, 17:25, before Lambda job 1 started). PRE_3.md itself is unchanged.

1. REWRITE-AT-QUERY: the one list made from rewrites 1-4 is cut to its best 50 before it joins the merge, like the other three lists.
2. New name: the word after an opening "Name:" counts as the first word of a sentence. Capital letters do not matter for the comparison. A longer form of a name in the question ("Mel" -> "Melanie") is a new name.
3. New number: compared by value ("4 years" = "four years"). "second", "third" ... count as number words; "twice" and "couple" do not.
4. Nearly the same: the same set of words in any order counts too. If several reasons fit, the order is: empty, name, number, same.
5. Associations in the ceiling: only questions of the same conversation. Strength 0 is never among the 20 strongest; ties go to the smaller chunk number.
6. "Only a rewrite makes it possible" = the chunks of ceiling (3) without those that remain if only the original's top 20 is collected.

Added at 17:30, still before any rewrite was seen:

7. Thresholds: one set per test group, fitted on the three seeds together, with the grids of the old code (300 values for T_POS, 400 for FLOOR and T_NEG).
8. ORACLE's -1 = IDEA's -1 without the right chunks; no other chunk takes their place.
9. The random order is one order of all 383 questions (seed 0), filtered by conversation and group.
10. The teacher spike of 0.5 exists only for word links. The association layer does not use spike times, so there every +1 counts the same.
11. "Beats" (rewrites help, neurons help) = at least .01 better, interval above 0, p < .05.
12. New candidate = in the top 20 of one of rewrites 1-4 and not in the top 20 of the original.
