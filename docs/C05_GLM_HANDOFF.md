# Handoff: run C05 (GLM-4.7-flash as the SkillEvo evolver)

Owner of this task: _assignee_ · Handed off by: Venkat · Branch: `venkat/qwen-benchmark`

## 1. What and why

C01 (already done) ran SkillEvo with **Qwen2.5-Coder-7B as both solver and evolver**. It proposed
16 skills over 4 rounds and the monitor kept **0**: the skills restated things the model already
does, and the 7B evolver repeated the same ideas every round.

C05 keeps everything identical except the **evolver**, which becomes **GLM-4.7-flash** (a larger
model, 19 GB). It answers one question for the report:

> Is the bottleneck the small evolver, or skills-as-prose as a format?
> - If GLM gets skills **accepted** by the monitor → the 7B evolver was the bottleneck.
> - If GLM also gets **0 kept** → written skills don't help these solvers; solved examples do.

Either outcome is a result. You do not need to tune anything.

## 2. Hardware requirement (read first)

| | Memory needed |
|---|---|
| Solver `qwen2.5-coder:7b` (Q4) | ~5–6 GB |
| Evolver `glm-4.7-flash` | ~19 GB |
| **Both loaded together** | **~26 GB+** |

- **32 GB+ RAM (Apple silicon) or a GPU box with 24 GB+ VRAM:** run normally.
- **24 GB machine:** it works, but Ollama swaps the two models in and out every round, which is
  slow (expect the upper end of the time estimate or more) and the machine is unusable meanwhile.
- **16 GB or less:** don't attempt it.

Disk: ~25 GB for models + ~5 GB for the raw datasets.

**Expected run time:** 3–5 hours unattended (4 rounds × 30 episodes, test sets scored at rounds 0 and 4).

## 3. Setup

### 3.1 Code
```bash
git clone https://github.com/sumonesphantom/CSE-572_Project_Skill_Evo.git
cd CSE-572_Project_Skill_Evo
git checkout venkat/qwen-benchmark
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
```
Python 3.10+ works. If you use conda instead, replace `.venv/bin/python` below with your `python`.

### 3.2 Models (Ollama)
```bash
ollama pull qwen2.5-coder:7b
ollama pull glm-4.7-flash        # tag must resolve to glm-4.7-flash:latest
ollama list                      # confirm both appear
```
Use these exact tags. The LLM cache is keyed on the model name, so a different tag means no cache reuse
and results that aren't comparable with C01.

### 3.3 Data
Either download it (follow `README.md` → Setup: BIRD mini-dev + Spider, ~5 GB, then
`.venv/bin/python scripts/prepare_data.py`), **or** ask Venkat for these files (much faster):

| File / folder | Size | Why |
|---|---|---|
| `data/processed/bird.jsonl`, `data/processed/spider.jsonl` | <1 MB | task files (git-ignored) |
| `data/raw/bird/`, `data/raw/spider/` | ~5 GB | the SQLite databases the SQL runs against |
| `data/cache/llm_cache.sqlite` | ~6 MB | **strongly recommended**: has every Qwen solver answer from C01/C10, so round 0 and the no-skill baselines are instant and identical to C01 |
| `runs/coder7b__evo-qwen7b__guarded/`, `runs/coder7b__noskill/` | small | C01 and the no-skill run, needed for the comparison tables in `bench.report` |

`data/processed/splits.json` is already in git. Do not regenerate it: the splits must match C01.

### 3.4 Sanity check (2 minutes)
```bash
.venv/bin/python -m pytest -q tests          # offline, should pass in a few seconds
curl -s localhost:11434/api/tags | head -c 200   # Ollama is running
.venv/bin/python -m bench.plan list | grep -E "C01|C05|C10"
#   C01 done / C05 planned / C10 done   (C01/C10 show "done" only if you copied runs/)
```

## 4. Run it

```bash
# macOS: caffeinate keeps the laptop awake. On Linux drop "caffeinate -i".
caffeinate -i .venv/bin/python -m bench.plan run C05 2>&1 | tee runs/C05.log
```
This is the same as:
```bash
.venv/bin/python run.py --arm guarded --config configs/qwen/coder7b__evo-glm.yaml --name coder7b__evo-glm__guarded
```

**Do not edit `configs/qwen/coder7b__evo-glm.yaml`.** It matches C01's config line for line except
`evolver: glm-4.7-flash:latest`, which is what makes the comparison fair.

### What the log should look like
```
  round 1: train acc 0.4xx; evolving ...
    E0001 create 'Some Skill Name'      ~ neutral  net=+0 p=1.00 rejected
    ...
  round 1 | val=0.561 | skills=0 | 545s
  ...
  round 4 | val=... bird_test=... spider_transfer=... | skills=N | ...
[guarded] done -> .../runs/coder7b__evo-glm__guarded
```
Each line is one proposed edit: its verdict (`positive` / `negative` / `neutral` / `inert`), net
questions gained, McNemar p, and whether it was **kept** or rejected.

### If it crashes or you stop it
Rerun the **exact same command**. All LLM calls are cached at temperature 0, so it fast-forwards
through everything already computed and continues where it stopped.

## 5. Troubleshooting

| Symptom | Fix |
|---|---|
| Very slow, heavy swap, rounds take >1.5 h | Out of memory: both models don't fit. Close other apps, or set `OLLAMA_MAX_LOADED_MODELS=1` before `ollama serve` so it swaps cleanly instead of thrashing. Better: use a bigger machine. |
| `requests` timeout / connection refused | `ollama serve` isn't running, or a model is still loading. Restart Ollama and rerun (it resumes). |
| `C05 stopped before its last round` | The run exited early; check the end of `runs/C05.log`, fix, rerun the same command. |
| GLM output contains `<think>` text | Already handled: the client sends `think: false` and strips think tags. Ignore. |
| Edits all marked `inert` | Means retrieval never matched the skill to a probe question. Valid result, report it as such. |

## 6. After it finishes

### 6.1 Regenerate the tables
```bash
.venv/bin/python -m bench.report
```
This updates `results/qwen_benchmark.xlsx` and the AUTO tables in `docs/QWEN_BENCHMARK.md`
(section 5.3 gets a `coder7b__evo-glm__guarded` row next to C01).

### 6.2 Only if GLM's library ended non-empty (`skills=N` with N > 0 at round 4)
Test whether the evolved skills help on top of the best prompt (the GLM version of E01/E02):
```bash
LIB=runs/coder7b__evo-glm__guarded/library/round_04.json
.venv/bin/python -m bench.run --model qwen2.5-coder:7b --rungs ms_fs3  --sets bird_val,bird_test,spider_test --library $LIB
.venv/bin/python -m bench.run --model qwen2.5-coder:7b --rungs zs_repo --sets bird_val,bird_test,spider_test --library $LIB
.venv/bin/python -m bench.report
```
~30–60 min total. Skip this if the library is empty: the result would just repeat the no-skill baseline.

### 6.3 What to send back
Commit and push to the same branch (or send as a zip):

- `runs/coder7b__evo-glm__guarded/` (whole folder: `rounds.jsonl`, `edits.jsonl`, `evolver.jsonl`,
  `skill_versions.jsonl`, `skill_stats.jsonl`, `library/`). It's git-ignored, so zip it or force-add.
- `runs/C05.log`
- Updated `results/qwen_benchmark.xlsx` and `docs/QWEN_BENCHMARK.md` from `bench.report`
- `data/cache/llm_cache.sqlite` (optional, lets others reproduce instantly)

### 6.4 Numbers the report needs (fill this table)

| | C01: Qwen-7B evolver | C05: GLM evolver |
|---|---|---|
| Skills proposed | 16 | |
| Kept by monitor | 0 | |
| Verdicts (positive / neutral / negative / inert) | 0 / 10 / 0 / 6 | |
| Probe answers fixed / broken (all proposals) | 1 / 4 | |
| Final library size | 0 | |
| BIRD test EX, round 0 → round 4 | 46.5 → 46.5 | |
| Spider test EX, round 4 | 79.0 | |
| Monitor audit agreement on `bird_test` (kept edits) | n/a | |
| Repeated skill ideas across rounds? | yes (percentages, text dates, date ranges) | |
| Wall-clock time | ~25 min (cached) | |

Quick way to pull most of these:
```bash
.venv/bin/python - <<'EOF'
import json
R = "runs/coder7b__evo-glm__guarded"
rounds = [json.loads(l) for l in open(f"{R}/rounds.jsonl")]
edits  = [json.loads(l) for l in open(f"{R}/edits.jsonl")]
print("final round:", rounds[-1]["acc"], "library size:", rounds[-1]["library_size"])
print("edits:", len(edits), "kept:", sum(bool(e["accepted"]) for e in edits))
from collections import Counter
print("verdicts:", Counter(e["v_label"] for e in edits))
print("probe fixed / broken:", sum(e["v_gained"] for e in edits), "/", sum(e["v_lost"] for e in edits))
kept = [e for e in edits if e["accepted"]]
if kept:  # audit on held-out bird_test: does the test-set verdict agree with the val verdict?
    print("audit sign agreement:", sum((e["v_net"] > 0) == (e["a_net"] > 0) for e in kept), "/", len(kept))
for e in edits:
    print(e["edit_id"], e["round"], e["summary"], e["v_label"], f"net={e['v_net']:+d}", "KEPT" if e["accepted"] else "rejected")
EOF
```
`v_*` fields are the monitor's verdict on the validation probe; `a_*` fields are the audit of the same edit on `bird_test`.

Also copy 3–5 example skills GLM proposed, especially any that were **kept**, from
`edits.jsonl` / `library/round_04.json` for the report's qualitative section.

## 7. Context

- Full Qwen results and analysis: `docs/QWEN_BENCHMARK.md` (sections 6.0 point 9 and 6.4 cover C01).
- How the monitor decides: `README.md` → "How positive vs negative is decided".
- Contact Venkat for the data/cache files or if a result looks off.
