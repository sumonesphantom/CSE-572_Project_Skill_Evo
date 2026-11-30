# C05 run 3: G3 = G2 + database skills only, 4 rounds (Kaggle T4 x2, 35 min)

Config `configs/glm/g3_dbonly.yaml` (`evolver.db_only: true`), cache started from G2's.

- proposed 16, kept 1; verdicts 1 positive / 12 neutral / 3 negative / 0 inert; probe fixed / broken 9 / 15
- val 56.1 -> 59.2 (+4 / -1 vs no-skill, p = 0.375); BIRD test 46.5 -> 45.2; Spider 79.0; audit agreement 0 / 1
- kept: E0009 r3 'Race Completion and Results Table' (formula_1), probe +4/-1
- GLM thinking finished every round (done_reason stop; 3.7k-5.9k output tokens), no fallback needed

Edits: E0001 codebase_community +2/-1, E0002 debit_card +0/-0, E0003 european_football_2 +0/-0, E0004 student_club +0/-1,
E0005 card_games +0/-2, E0006 thrombosis +0/-2, E0007 debit_card +1/-0, E0008 california_schools +0/-1,
**E0009 formula_1 +4/-1 KEPT**, E0010 formula_1 +1/-0, E0011 financial +0/-2, E0012 thrombosis +0/-1,
E0013 thrombosis +0/-1, E0014 card_games +1/-2, E0015 codebase_community +0/-1, E0016 california_schools +0/-0.

## G2 evolver diagnostics (answers why G1's rounds 1-3 were empty)

| G2 round | done_reason | output tokens | thinking chars | fallback |
|---|---|---|---|---|
| 1 | stop | 5,569 | 18,605 | - |
| 2-8 | **length** | 8,192 (limit) | 30,529-39,783 | used every round (empty reply), 563-796 tokens, thinking off |

So the cause was thinking using the whole 8,192-token budget, not GLM answering `[]`.
