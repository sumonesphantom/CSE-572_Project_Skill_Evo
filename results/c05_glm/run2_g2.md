# C05 run 2: G2 = G1 + think-off fallback, 8 rounds (Kaggle T4 x2, 64 min)

Config `configs/glm/g2_fixed.yaml`; same solver, splits, probes, monitor and handoff cache as G0/G1.
Numbers copied from the notebook's `c05_g2_summary.md` (full logs: `c05_g2_results.zip`, not in git).

| | C01 (Qwen evolver) | G0 (GLM plain) | G1 (GLM improved) | G2 (G1 + fix, 8 rounds) |
|---|---|---|---|---|
| rounds | 4 | 4 | 4 | 8 |
| proposed | 16 | 16 | 4 | 15 |
| kept | 0 | 0 | 1 | 0 |
| verdicts (pos/neu/neg/inert) | 0 / 10 / 0 / 6 | 0 / 12 / 1 / 3 | 1 / 3 / 0 / 0 | 0 / 13 / 0 / 2 |
| probe fixed / broken | 1 / 4 | 1 / 13 | 2 / 1 | 2 / 8 |
| val round 0 -> last | 56.1 -> 56.1 | 56.1 -> 56.1 | 56.1 -> 58.2 | 56.1 -> 56.1 |
| BIRD test start -> end | 46.5 -> 46.5 | 46.5 -> 46.5 | 46.5 -> 45.8 | 46.5 -> 46.5 |
| Spider test end | 79.0 | 79.0 | 79.0 | 79.0 |
| minutes | 23.2 | 35.9 | 22.7 | 64.4 |

G2 vs no-skill on val: +0 / -0 (p = 1.0).

Edits per round in G2: r1 4, r2 3, r3 2, r4 3, r5 0, r6 2, r7 1, r8 0 (G1: 0, 0, 0, 4).

## Reading

- **The fix did what it was for:** G2 got proposals in 6 of 8 rounds, against 1 of 4 for G1.
  Fewer than 4 ops in later rounds is expected with rejection memory and enforcement on (repeats are dropped).
- **More proposals did not give a kept skill.** All 15 G2 edits were neutral or inert; the best probe nets
  were +1/-1 and +1/-2. None reached the +2 bar.
- **G1's kept skill is not robust.** With rounds 1-3 now producing rejected proposals, G2's round-4 prompt
  includes them, and GLM no longer proposed the formula_1 join skill. G1's skill came from one particular prompt,
  and it already failed its test audit (0/1) and moved BIRD test by -1 task.
- **Overall C05 answer:** across C01, G0, G1 and G2, 1 of 51 proposals was kept, no arm's val gain is significant,
  and no arm improves BIRD or Spider test. A stronger evolver (GLM-4.7-flash, 30B MoE with thinking) does not
  change this. The guard did its job: nothing harmful was ever kept (no rollbacks, test never dropped by more
  than 1 task).
- Likely bottleneck, for the write-up: with a 7B solver at ~56% val, short general skills rarely change its SQL
  on a 30-question probe (most edits fix 0-1 and break 0-1 tasks), so the +2 bar is seldom met. Things the
  evolver writes are not the limit; what the solver does with them is.

## Open point

Which of the two causes of G1's empty rounds it was (thinking used the whole budget vs. GLM answering `[]`) is
in G2's `evolver.jsonl` (`llm.main.done_reason`, `llm.fallback.why`), printed at the end of the notebook's cell 8.
