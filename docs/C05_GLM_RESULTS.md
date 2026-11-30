# C05: a stronger evolver (GLM-4.7-flash) for SkillEvo

**Question (from Venkat's handoff):** does swapping the evolver from qwen2.5-coder:7b (C01) to GLM-4.7-flash
(30B mixture-of-experts, 3B active, optional thinking) get skills kept and raise the solver's accuracy?
Solver stays qwen2.5-coder:7b. Guarded arm, same splits (val 98, BIRD test 155, Spider test 200), same probes
(20 relevant + 10 random, keep at net >= +2), same handoff cache and task files (sha256 checked).
Everything ran free on Kaggle (2 x T4) through Ollama.

## Arms

| Arm | What changes |
|---|---|
| C01 | Venkat's baseline: Qwen-7B evolver, 4 rounds |
| G0 | GLM evolver, handoff config unchanged |
| G1 | G0 + GLM thinking, rejection memory, database-scoped skills, enforcement |
| G2 | G1 + fix for empty thinking replies (retry with thinking off), 8 rounds |
| G3 | G2 + only database-scoped skills, 4 rounds |

## Results

| | C01 | G0 | G1 | G2 | G3 |
|---|---|---|---|---|---|
| rounds | 4 | 4 | 4 | 8 | 4 |
| proposed / kept | 16 / 0 | 16 / 0 | 4 / 1 | 15 / 0 | 16 / 1 |
| probe fixed / broken | 1 / 4 | 1 / 13 | 2 / 1 | 2 / 8 | 9 / 15 |
| val (%) start -> end | 56.1 -> 56.1 | 56.1 -> 56.1 | 56.1 -> 58.2 | 56.1 -> 56.1 | 56.1 -> **59.2** |
| BIRD test (%) | 46.5 -> 46.5 | 46.5 -> 46.5 | 46.5 -> 45.8 | 46.5 -> 46.5 | 46.5 -> 45.2 |
| Spider test (%) | 79.0 | 79.0 | 79.0 | 79.0 | 79.0 |
| minutes | 23 | 36 | 23 | 64 | 35 |

Paired val vs no-skill: G0 +0/-0, G1 +2/-0 (p = 0.50), G2 +0/-0, G3 +4/-1 (p = 0.38).

## Findings

1. **A stronger evolver alone changes nothing.** G0 reproduces C01 exactly (0 kept, no movement), and GLM's
   general skills broke more probe questions (13 vs 4).
2. **The improvements produced the first kept skill, but it does not hold up.** G1 kept a `formula_1` join
   skill (+2/-0 on its probe, val +2 tasks, p = 0.50). It failed the test audit (BIRD test -1 task), and in G2,
   where earlier rounds changed the prompt, GLM never proposed it again.
3. **GLM with thinking on silently skipped rounds.** G1 wrote no operations in rounds 1-3. Its prompts were
   rebuilt exactly from C01's logs (verified against C01's cache keys): ~3.5k tokens of a 16k context, so
   context and filters were ruled out. The cause is thinking: empty reply when the 8,192-token budget is spent,
   or a bare `[]`, which the old code turned into "no change" and cached. G2's retry fixed it (proposals in 6 of
   8 rounds), and calls now log `done_reason` and token counts. **Confirmed by G2's logs:** in rounds 2-8 GLM
   thought until the 8,192-token limit (`done_reason: length`, 30-40k characters of reasoning, empty answer);
   only round 1 finished (5.6k tokens). Every G2 skill after round 1 therefore came from the thinking-off retry.
4. **Database-scoped skills are the only ones that move probes.** Across G0-G2, every general skill fixed
   0-1 probe questions; the only positives were tied to one database. G3 tests this directly. With
   only database skills, probes moved far more (9 fixed / 15 broken vs 2 / 8 in G2), GLM finished its reasoning in
   every round (3.7-5.9k tokens, never hitting the limit), and one skill was kept: a `formula_1` races/results
   join (probe +4/-1). Val rose to **59.2%** (+4/-1 vs no-skill, p = 0.38), the best of all arms. But BIRD test
   fell 46.5 -> 45.2 (-2 of 155), the test audit disagreed (0/1), and Spider was unchanged. G1 and G3 both kept
   a `formula_1` join skill, so the val gain on that database is consistent, but it does not carry over to test.
5. **The guard works.** Across 67 proposals nothing harmful was kept, there were no rollbacks, and test never
   fell by more than one question. Negative skills (net -2 to -5) were all rejected.

## Interpretation

With a 7B solver at ~56% val, short skills rarely change its SQL: most edits fix 0-1 and break 0-1 of 30
probe questions, so the +2 bar is seldom reached and accuracy stays flat. The limit is how much the solver
uses a skill, not how good the evolver's writing is. Larger probes (to resolve +1 effects) or a solver that
follows instructions more closely are the next things to test.

Details: `results/c05_glm/run1_g0_g1.md`, `results/c05_glm/run2_g2.md`. Configs: `configs/glm/`.
Notebooks: `c05/`.
