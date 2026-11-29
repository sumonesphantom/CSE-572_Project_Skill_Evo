# C05 run 1: GLM-4.7-flash evolver, G0 (plain) vs G1 (improved), 4 rounds, Kaggle T4 x2

Solver qwen2.5-coder:7b, evolver glm-4.7-flash:latest (Ollama IDs dae161e27b0e / 4475827791a2), Venkat's
handoff cache and task files (sha256 checked). Both arms ran in parallel; one model loaded at a time.
Numbers copied from the notebook's `c05_summary.md` (full logs: `c05_results.zip`, not in git).

| | C01 (Qwen evolver) | G0 (GLM plain) | G1 (GLM improved) |
|---|---|---|---|
| rounds done | 4 | 4 | 4 |
| proposed | 16 | 16 | 4 |
| kept | 0 | 0 | 1 |
| verdicts (pos/neu/neg/inert) | 0 / 10 / 0 / 6 | 0 / 12 / 1 / 3 | 1 / 3 / 0 / 0 |
| probe fixed / broken | 1 / 4 | 1 / 13 | 2 / 1 |
| final library size | 0 | 0 | 1 |
| val round 0 -> last | 56.1 -> 56.1 | 56.1 -> 56.1 | 56.1 -> 58.2 |
| BIRD test round 0 -> 4 | 46.5 -> 46.5 | 46.5 -> 46.5 | 46.5 -> 45.8 |
| Spider test round 4 | 79.0 | 79.0 | 79.0 |
| audit sign agreement (kept) | n/a | n/a | 0 / 1 |
| rollbacks | 0 | 0 | 0 |
| minutes | 23.2 | 35.9 | 22.7 |

Paired val (98 tasks): G0 vs no-skill +0/-0 (p = 1.0); G1 vs no-skill +2/-0 (p = 0.50); G1 vs G0 +2/-0 (p = 0.50).

Kept skill (G1, round 4, probe +2/-0): **formula_1 Join** (db:formula_1):
`SELECT ... FROM drivers AS T1 INNER JOIN results AS T2 ON T2.driverId = T1.driverId INNER JOIN races AS T3 ON T2.raceId = T3.raceId`

## Reading

- G0 reproduces C01: swapping the evolver to GLM alone keeps nothing (and its skills break more probe tasks, 13 vs 4).
- G1 keeps the project's first skill, but +2 val tasks is not significant, the audit on bird_test disagrees
  (test 72 -> 71 of 155), and Spider is unchanged. Not yet a result we can claim.
- **G1 wrote no operations in rounds 1-3**; all 4 edits are from round 4. So G1 had one evolving round, not four.

## Why G1's rounds 1-3 were empty (worked out without the run logs)

- Same batches: G1's train accuracies (0.467 / 0.433 / 0.367 / 0.400) equal C01's, and the library stayed empty
  until round 4, so G1's solver trajectories in rounds 1-4 are exactly C01's (all no-skill, all from the cache).
- That lets us rebuild G1's evolver prompts exactly. Check: the same code with C01's settings reproduces C01's
  four evolver prompts byte-for-byte (all four found in Venkat's cache under C01's keys).
- G1's prompts are 10.3k / 9.5k / 11.2k / 12.1k characters (~3-3.7k tokens) against a 16k context, and nothing
  differs in kind between rounds 1-3 and round 4 (no rejected proposals yet, empty library). So context
  truncation is ruled out, and so is the enforcement filter (no repeats possible with nothing rejected; the
  non-SQLite filter would have to drop all 12 ops).
- What is left: GLM's thinking. With `think: true`, Ollama's `num_predict` (8192) covers thinking + answer; when
  thinking uses it all, `content` comes back empty, `extract_json` fails, and the evolver returns `[]` silently
  (or GLM ends its reasoning with `[]`, as in the notebook's think check). The old client also cached the empty
  reply and did not record `done_reason`, so this was invisible in the logs.

## Fix (G2, `configs/glm/g2_fixed.yaml`)

- `evolver_think_fallback: true`: an empty, unparseable or `[]` reply (with failures in the batch) -> the same
  prompt once more with thinking off (G0's mode, which wrote 4 ops every round).
- Per-call diagnostics in `evolver.jsonl` (`done_reason`, prompt/output tokens, thinking length, fallback reason).
- Empty replies are never cached; thinking replies get their own cache key (plain keys unchanged, so the
  handoff cache still matches).
- 8 rounds instead of 4; test sets scored at rounds 0 and 8 only. Winner picked on val; test read once.
