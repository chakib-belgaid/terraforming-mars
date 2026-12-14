# tmbot notebook

Single place for training state, decisions and results. Replaces the chat thread.
Newest entry on top. Mark each claim **proof** (seen on disk / hardware), **plan**, or **unknown**.

## Current state

| Item | State | Evidence |
|------|-------|----------|
| **`areobot v4` (`ml/models/v4-ppo-i8`, `ml/models/current -> v4-ppo-i8`, `1.38M` unique params, `11,200` PPO games, `feat/areobot-v4`)** | **proof (`iter-01..02` `50m 15s` + `--resume` `iter-03..08` `2h 48m 59s`, avg `28m 10s`/iter; `0 / 8,400` abandoned in-loop eval, `0 / 2,304` abandoned in `657.7 s` confirmation; pre-registered verdict: PASS):** **(1) Untouched `seeds 13,000,000+` vs `v3-ppo-pilot-i6` (`1,536/1,536` finished, `0` ab):** **8/8 cells strictly above parity**, pooled **`+6.50% ± 1.00%`** (`z=+6.48`, 95% CI `[+4.53%, +8.46%]`, bootstrap `[+4.57%, +8.45%]`); draft **`+6.37% ± 1.46%`** (`z=+4.36`, `2p 57.3%` `z=+2.85`, `3p 38.2%`, **`4p 34.4%` `z=+3.09`**, `5p 24.0%`); no-draft **`+6.62% ± 1.37%`** (`z=+4.83`). **(2) `seeds 12,100,000+` vs `v2-ppo-full` (`768/768` finished, `0` ab):** **8/8 cells strictly above parity**, pooled **`+8.88% ± 1.60%`** (`z=+5.54`, `+3.52 pts` over `v3-ppo-pilot-i6`'s `+5.36%` on same seeds; draft `+5.24%`, no-draft `+12.51%`, `5p nodraft 40.0%`). **(3) Standalone Node `onnxruntime-web` WASM (`120` games, `0` ab, `24,150` decisions / `24,148` timed warm):** **`3.38 ms/decision`** mean (`p50 3.23 ms`, `p95 4.42 ms`, `215.2 ms` cold load; `88.3% / +24.33 VP` Amazonis & `83.3% / +22.82 VP` 12-board vs `heuristic`). **(4) Human diagnostics (`n=3` games):** new high card-play agreement **`19.0% / 42.9%`**, `48.6%` elite draft, `4/73` early awards, `26.7%` enabler-first, `1/9` premature animal. Promoted locally to `ml/models/v4-ppo-i8` (`7.6e-6` PyTorch↔ONNX diff) | Log entry 2026-12-14 below; `ml/runs/v4-ppo-pilot/{run_config.json,history.jsonl,confirm_i8_13m.json}` |
| **`areobot v4` warm-start & 2-iter 12-board M5 pilot (`ml/runs/v4-ppo-pilot`, `2,800` games, `feat/areobot-v4`)** | **proof (`50m 15s` for `iter-00..02`, ~`25 min/iter` steady-state, `0 / 2,352` abandoned in-loop eval; `1 / 1,536` abandoned in `seeds 12,000,000+` benchmark; pre-registered verdict: PASS):** **(1) Warm-start (`ml/tmbot/warmstart.py`, `7686a1b55`):** zero-shot v3→v4 weight transfer (`ml/runs/v4-warmstart/transferred` → `ml/models/v4-init`, `1.38M` unique PyTorch params) beat 2-epoch hard-target CE distillation (`distilled-ce`) on held-out shard (`99.05%` vs `96.76%` teacher match, `71.74%` vs `71.63%` win acc, **`0.9387` vs `0.1664` entropy** — avoiding 5.6× entropy collapse) and started at `75.0% / 65.3% / 47.9% / 31.7%` vs heuristic. **(2) `iter-02` vs `v3-ppo-pilot-i6` (`seeds 12,000,000+`, `768/768` finished, `0` ab):** pooled 8-cell **`+3.10% ± 1.13%`** (`z=+2.73`); **4/4 draft cells above parity** (**`+3.28% ± 1.58%`**, `z=+2.08`; `2p draft 57.3% ± 3.0%` `z=+2.45` `+6.75 VP`, `3p 35.4%`, `4p 27.1%`, `5p 21.7%`); no-draft `+2.92%`. **(3) `iter-02` vs `v2-ppo-full` (`seeds 12,100,000+`, `767/768` finished, `1` ab):** **8/8 cells strictly above parity**, pooled **`+7.89% ± 1.67%`** (`z=+4.71`, up `+2.53 pts` vs `v3-ppo-pilot-i6`'s `+5.36%` on same seeds; `3p draft 41.7%`, no-draft `+11.79%`). **(4) Human diagnostics (`n=3` games, `db/game.db`):** new high card-play agreement (`19.0% / 41.3%` top-1/top-3), `51.4%` elite draft, `0/9` premature animal, `26.7%` enabler-first, `4/73` early award blunders. **Unknown:** untouched `seeds 13,000,000+` confirmation and standalone WASM latency with `340`-token `choice_memory` | Log entry 2026-12-13 below; `ml/runs/v4-ppo-pilot/{run_config.json,history.jsonl,bench_12m.json}` |
| **Untouched fresh-seed confirmation (`seeds 13,000,000+`, `1,536` games) & WASM latency (`v3-ppo-pilot-i6@f954b93`)** | **proof (`1,532` finished / `4` abandoned ONNX-vs-ONNX games vs `v2-ppo-full`, `584.9 s` on 8 M5 workers):** **(1) Pooled 8-cell unweighted excess over `1/N` parity:** **`+7.26% ± 1.13%`** (`z=+6.43`, `p=1.24e-10`, 95% CI `[+5.05%, +9.47%]`, bootstrap `[+5.09%, +9.48%]`). **(2) Split:** no-draft **`+11.48% ± 1.62%`** (`z=+7.11`, all 4 sizes significant: `57.3% / 45.1% / 39.8% / 32.1%`); draft **`+3.03% ± 1.58%`** (`z=+1.93`, `p=0.054`, CI `[-0.05%, +6.12%]`; `3p 41.7% z=+2.21`, `5p 24.6% z=+1.71`, `2p 49.7%` / `4p 24.5%` at parity; 4p/5p draft `+2.03% ± 1.95%`). **(3) Mirror control (`168` all-`v2` games, `0` ab):** exact `1/N` (`SE=0.0%`) in 2p/3p/4p; `23.3% ± 3.3%` in 5p (`z=+1.00`, 1/12 seeds non-deterministic). **(4) Node `onnxruntime-web` WASM (`120` games, `0` ab, `23,683` decisions):** **`2.77 ms/decision`** mean (`p50 2.60–2.64 ms`, `p95 3.64–3.82 ms`, `215.3 ms` cold load; `73.3%` / `+18.9 VP` vs `heuristic`) | Log entry 2026-12-06 "Untouched fresh-seed confirmation" below |
| **6-iter 12-board M5 fine-tune (`ml/runs/v3-ppo-pilot`, `8,400` games from `v3-ppo-s2/iter-06`)** | **proof (`iter-01..02` `41m 10s` at `lr=5e-5` + `--resume` `iter-03..06` `94m 07s` at `lr=7e-5`, avg `23m 32s`/iter; `0 / 2,688` abandoned in `iter-03..06` eval, `1 / 1,536` in validation; pre-registered verdict: PASS):** **(1) `iter-06` vs `v2-ppo-full` (`seeds 12,100,000+`, `768` games, reused validation suite):** **0/8 cells below parity** (`7/8` strictly above, `3p draft` tied `33.3%`), 8-cell mean excess **`+5.36%`** (vs `+3.75%` baseline, bar `>= +5.0%`); **4p/5p draft fully recovered** (`4p draft 26.0% ± 4.4%`, **`5p draft 26.7% ± 4.3%`**, `z=+1.56`, combined **`+3.85%`** = **`+7.19 pts` swing** vs `-3.33%` baseline); 4/4 no-draft intact (**`+7.24%`** mean, `3p nodraft 50.0%`, `z=+3.14`), `2p draft 56.2%`. **(2) `iter-06` vs warm-start `v3-s2/iter-06` (`seeds 12,000,000+`, `768` games, `0` abandoned):** **7/8 cells > parity** (`0/8` below), 8-cell mean **`+4.01%`** (bar `>= +3.0%`; `2p nodraft 60.4%`, `4p nodraft 32.3%`). **(3) Local publish:** promoted `iter-06` to `ml/models/v3-ppo-pilot-i6` (`ml/models/current -> v3-ppo-pilot-i6`, `8.6e-6` PyTorch↔ONNX diff, Node `onnxruntime-web` verified) | Log entries 2026-12-06 "Resumed iter-03..06" & 2026-12-05 "2-iter pilot"; `ml/runs/v3-ppo-pilot/{run_config.json,history.jsonl}` |
| **Pipeline fixes + M5 MPS optimization (`16fb226d3` on `harness/self-play`)** | **proof (implemented, verified, committed locally; `VERIFIER_STATUS: PASS`, 52/52 Python + 67/67 TS tests, `npm run build:server` clean):** fixes PPO `T != 1` off-policy bias + logs `init_ratio`/`kl`/`clip_frac`/`entropy`; separates state-only value replay (`forward_value` + `batch_state_only` + MLX `AdamW` grad pruning) + megabatch choice bucketing + `bf16` autocast (**2.20×** end-to-end MPS speedup incl. 50% val+save); replaces worker-parity `--draft-mix` with exact `(players, opponent, draft)` quota planner + LPT pool; adds crash-safe `history.jsonl`-gated `--resume`, `run_config.json`, `--eval-seed`/`--rotate-eval-seeds`, and schema-validated `--refresh-cards`. Local only (no private `backup` remote; `origin` is public upstream) | Commit `16fb226d3`; Log entry 2026-12-05; `ml/tmbot/{cards,dataset,model,torch_model,selfplay,train,torch_train,rl}.py`; `ml/tests/test_{dataset,model,rl,torch}.py` |
| **12-board warm-start benchmark (`v3-ppo-full` vs `v3-ppo-s2/iter-06` and `v2-ppo-full`, `seeds 12,000,000+`)** | **proof (ran, 1,536 games / 1,534 finished / 2 abandoned, refreshed `cards.json`):** **(1) Stage 3 = dead parity vs Stage 2** across all 8 cells (`2p/3p/4p` draft literally `50.0% / 33.3% / 25.0%`; `5p draft` `17.5% ± 3.3%`, `5p nodraft` `23.8% ± 2.3%`) → recommend **`ml/runs/v3-ppo-s2/iter-06`** as warm-start (proposal). **(2) `v3-full` vs `v2-full` across all 12 boards:** beats `v2` in **4/4 no-draft sizes** (`54.2%`, `39.6%`, `32.3%`, **`31.7% ± 4.3%`** in 5p, `z=+2.70`), but **trails `v2` in 4p/5p draft** (`20.8% ± 3.6%` vs `25%`, `17.5% ± 2.8%` vs `20%`) — directly confirming the pre-`16fb226d3` `--draft-mix` parity bug and limited-board coverage | Log entry 2026-12-05 (paired seed-clustered SE table below) |
| **Colab vs local M5 compute decision (2026-12-05 cross-lab council + M5 profile)** | **proof (M5 profile) + proposal (stay local on M5; do not port to Google Colab):** M5 steady state before fixes was `57 min/iter` (`~17 min` CPU selfplay/shards/eval + `~40 min` MPS training). Colab Free (2 vCPU) would inflate the CPU phase; paid Colab (L4/A100, ~12 vCPU) is **unverified** and carries Linux `mlx[cpu]`, Node setup, Drive I/O, and disconnect hazards. Local MPS fixes cut training >2× (~14–16 min projected at 5% val), making local M5 competitive without cloud complexity | Log entry 2026-12-05 (M5 profiling section) |
| **`tmbot v3` (`ml/models/v3-ppo-full`, 1.51M params, `5.9 MB` ONNX)** | **proof (trained `25,120` games before `6467176d6`/`02f770a19`/`16fb226d3` fixes):** per-card cross-attention (180 memory tokens) + board-aware tracks + `172` card features. Beat `v2-ppo-full` 6/6 on the reported 4-board/Amazonis 2p–4p suite (`ml/V3_REPORT.md`), but 12-board benchmark reveals 4p/5p draft regression vs `v2`. Trained with broken `--draft-mix` (0% 3p/5p draft), `T=0.85` PPO `logp` bug in Stage 3, broken `t. cimmeria` board one-hot, and stale `vpPer` on 4 cards. Live human win rate and post-fix 2-ply lookahead remain **unknown** | Commit `4ae3497f6`; `ml/V3_REPORT.md` (untracked); `ml/runs/v3-ppo-s{1,2,3}/history.jsonl` |
| **`tmbot v2` (`ml/models/v2-ppo-full`, 1.29M params, `5.3 MB` ONNX)** | **proof (trained `25,600` games, all 12 boards drafted):** lossless encoders, entity/choice attention, clipped PPO + dense multiplayer GAE. `7,600` confirmation games (`0` abandoned): 12-board mixed draft vs heuristic `82.3% / 70.7% / 57.8% / 44.3%` (2p–5p) | Commit `cd1b4026a`; `ml/V2_NIGHT_REPORT.md` (untracked); `ml/runs/v2-ppo-s2/confirm_eval.json` |
| **`tmbot v1` (`ml/models/mix-1`, `ml/models/all-3`)** | **proof (superseded by v2/v3):** linear-pooling policy/value baseline trained with imitation + AWR/GAE; 12-board mixed draft vs heuristic `58.3% / 35.8% / 27.8% / 16.8%` (2p–5p) | Commit `34426f90d`; `ml/README.md`; `ml/NIGHT_REPORT.md` |

Machine (proof): 2026 MacBook Pro, Apple Silicon M5 (10 cores, 32 GB unified RAM), macOS, PyTorch MPS + MLX CPU self-play workers + Node.js `tsx` harness; branch `harness/self-play`.

## Log

### 2026-12-14 — Resumed `iter-03..08` (`ml/runs/v4-ppo-pilot`), untouched `seeds 13,000,000+` confirmation, WASM latency & `v4-ppo-i8` promotion (PASS)

- **Resume config & M5 health (`ml/runs/v4-ppo-pilot`, git `d30a322e3`, proof):**
  - Resumed `ml/runs/v4-ppo-pilot` via `--resume --iterations 8` (`+6` iterations × `1,400` games = `+8,400` games / `11,200` cumulative; identical hyperparams: `lr=7e-5`, `entropy=0.008`, `value_replay=1`, `ppo_clip=0.2`, `temperature=1.0`, `lam=0.8`, `lam_long=0.95`, 12 boards, `draft_mix`, `draft_weight=1.6`, `size_weights=2:1.0,3:1.8,4:2.0,5:1.4`, `league`, `rush`, `v2_anchor=ml/models/v2-ppo-full`, `extra_opponents=engine,onnx:ml/models/v3-ppo-pilot-i6`, `backend=torch --amp`). League expanded automatically to 8 opponents (`64` jobs) in `iter-03` and 9 opponents (`72` jobs) in `iter-04..08`.
  - Wall-clock: **`2h 48m 59s`** (`28m 10s`/iter avg; `0 / 6,048` abandoned in `iter-03..08` evals, **`0 / 8,400`** across all `iter-00..08` evals).
  - PPO health (`iter-03..08`): `ppo_init_ratio = 0.9991 / 0.9998 / 0.9995 / 0.9977 / 1.0004 / 0.9992`, `ppo_init_kl = 5.9e-5 .. 4.8e-4`, `ppo_init_clip_frac = 0.0` on `iter-03..05, 07..08` and `0.0059` (`3/512` samples, MPS `bf16` vs MLX FP32 logit rounding) on `iter-06`, `ppo_kl = 0.0044 .. 0.0050`, `ppo_clip_frac = 0.046 .. 0.054`, `ppo_entropy = 0.694 → 0.664`.
  - New/widened v4 weight growth (`iter-00 → iter-08`): `global_proj[68:]` `mean|w|=0.0116` (`max 0.082`), `player_proj[46:49]` `0.0118` (`max 0.073`), `award_proj[56:]` `0.0125` (`max 0.087`), `choice_numeric[111:]` `0.0038` (`max 0.016`), `mem_role[3]` `0.0024` (`max 0.011`), `board_mem_proj`/`norm` max delta `0.017`/`0.012` (~2.3–2.6× growth from `iter-02`).
  - In-loop 12-board draft quick eval (`seeds 11,000,000`, `0` abandoned): `iter-08` set the run's highest `vs heuristic` (**`77.1% (+25.1) / 63.9% (+9.2) / 57.3% (+1.5) / 36.7% (-3.7 VP)`**, `+26.65%` mean excess vs `iter-00`'s `+22.88%`) and `vs start (iter-00)` **`+3.39%`** (`47.9% (+10.5 VP) / 41.7% / 28.1% / 24.2%`), `vs v2` `50.0% / 34.7% / 30.2% / 22.9%` (`+2.38%`). Selected `iter-08` without cherry-picking per pre-registered rule; exported `model.onnx` (`7.6e-6` max PyTorch↔ONNX diff).
- **Untouched fresh-seed confirmation (`seeds 13,000,000+` vs `v3-ppo-pilot-i6`, `1,536` games, `0` abandoned) & `seeds 12,100,000+` vs `v2-ppo-full` (`768` games, `0` abandoned; `657.7 s` on 8 M5 workers, `ml/runs/v4-ppo-pilot/confirm_i8_13m.json`, proof):**

  | Format | `v4-ppo-i8` vs `v3-ppo-pilot-i6` (`seeds 13M+`, `n=192/144/192/240`) | `v4-ppo-i8` vs `v2-ppo-full` (`seeds 12.1M+`, `n=96/72/96/120`) | Prior `v3-pilot-i6` vs `v2-full` (`12.1M+`) | Parity |
  | :--- | :---: | :---: | :---: | :---: |
  | **2p draft** | **`57.3% ± 2.6%`** (`z=+2.85`, `+8.26 VP`) | `56.2% ± 4.4%` (`z=+1.43`, `+5.43 VP`) | `56.2% ± 4.4%` | `50.0%` |
  | **2p nodraft** | **`56.2% ± 2.8%`** (`z=+2.24`, `+3.29 VP`) | **`60.4% ± 4.5%`** (`z=+2.34`, `+8.79 VP`) | `55.2% ± 4.5%` | `50.0%` |
  | **3p draft** | `38.2% ± 3.4%` (`z=+1.41`) | **`43.1% ± 5.1%`** (`z=+1.90`, `-2.47 VP`) | `33.3% ± 4.9%` | `33.3%` |
  | **3p nodraft** | **`38.9% ± 2.9%`** (`z=+1.94`) | **`47.2% ± 4.9%`** (`z=+2.85`, `+1.07 VP`) | `50.0% ± 5.3%` | `33.3%` |
  | **4p draft** | **`34.4% ± 3.0%`** (**`z=+3.09`**) | `29.2% ± 5.1%` (`z=+0.81`) | `26.0% ± 4.4%` | `25.0%` |
  | **4p nodraft** | **`31.8% ± 2.4%`** (`z=+2.78`) | `30.7% ± 3.7%` (`z=+1.55`) | `27.1% ± 3.7%` | `25.0%` |
  | **5p draft** | `24.0% ± 2.6%` (`z=+1.54`) | `20.8% ± 3.5%` (`z=+0.24`) | `26.7% ± 4.3%` | `20.0%` |
  | **5p nodraft** | **`27.9% ± 2.8%`** (`z=+2.79`) | **`40.0% ± 4.8%`** (**`z=+4.15`**) | `25.0% ± 3.5%` | `20.0%` |
  | **Pooled all 8 cells** | **`+6.50% ± 1.00%`** (**`z=+6.48`**, CI `[+4.53%, +8.46%]`, boot `[+4.57%, +8.45%]`) | **`+8.88% ± 1.60%`** (**`z=+5.54`**, CI `[+5.74%, +12.02%]`) | `+5.36%` | `0.0%` |
  | **Pooled 4 draft / 4 nodraft** | **`+6.37%`** (`z=+4.36`) / **`+6.62%`** (`z=+4.83`) | **`+5.24%`** (`z=+2.29`) / **`+12.51%`** (`z=+5.58`) | `+3.49%` / `+7.24%` | `0.0%` |

- **Standalone Node `onnxruntime-web` WASM latency (`src/server/bots/Model.ts` `OnnxModel`, single-threaded, `95.94 s` wall, `120` games, `0` abandoned, `24,150` decisions / `24,148` timed warm, proof):**
  - Cold load + first decision: **`215.2 ms`**.
  - Amazonis Planitia Draft 2p (`corpera,prelude,prelude2`, `seeds 13,500,000+`, `60` games, `11,123` decisions): **`3.383 ms`** mean (`p50 3.211 ms`, `p95 4.531 ms`, `p99 5.420 ms`); **`88.3% (+24.33 VP)`** vs `heuristic` (up from `v3-ppo-pilot-i6`'s `73.3% / +18.98 VP`).
  - 12-board Mixed Draft 2p (`seeds 13,600,000+`, `60` games, `13,027` decisions): **`3.376 ms`** mean (`p50 3.251 ms`, `p95 4.333 ms`, `p99 4.953 ms`); **`83.3% (+22.82 VP)`** vs `heuristic` (up from `v3-ppo-pilot-i6`'s `73.3% / +18.80 VP`).
  - Combined across **`24,148` timed warm decisions** (`24,150` total): **`3.38 ms/decision`** mean (`p50 3.23 ms`, `p95 4.42 ms`, `p99 5.18 ms`; `+0.61 ms` over `v3-ppo-pilot-i6`'s `2.77 ms`, well under the `<= 6.0 ms` PASS bar).
- **Human-game diagnostic suite (`ml/scripts/eval_human_games.ts`, `db/game.db`, `n=3` games, proof):**
  - Human Card-Play Agreement: **`19.0%` (`12/63`) Top-1 / `42.9%` (`27/63`) Top-3** (new high vs `v3-ppo-pilot-i6`'s `17.5% / 39.7%` and `v4-iter-02`'s `19.0% / 41.3%`).
  - Early Award Blunders: `5.5%` (`4/73`, meets `<= 4/73` bar); Enabler-First: `26.7%` (`16/60`, `p=23.9%`); Elite Draft: `48.6%` (`17/35`); Premature Animal Delivery: `11.1%` (`1/9`).
- **Pre-registered verdict & local promotion (proof):** **PASS** on all pipeline, latency, untouched `13M+`, `12.1M+`, and human-diagnostic gates. Promoted `iter-08` locally to `ml/models/v4-ppo-i8` (`ml/models/current -> v4-ppo-i8`, Node `onnxruntime-web` load verified).

### 2026-12-13 — `areobot v4` warm-start & 2-iteration 12-board M5 PPO pilot (`ml/runs/v4-ppo-pilot`, PASS)

- **Warm-start & empirical distillation finding (`ml/tmbot/warmstart.py`, commit `7686a1b55`, proof):**
  - Implemented shape-verified v3→v4 weight transfer (`transfer_v3_to_v4`): copies all `166` shape-identical weights from `ml/models/v3-ppo-pilot-i6`, widens `global_proj` (`68→86`), `player_proj` (`174→177` with `tab_pool` shifted `+3`), `award_proj` (`56→71`), `choice_encoder.numeric` (`111→132`), and `mem_role` (`3→4`), and initializes `board_mem_norm.weight = 0.05` (`bias = 0.0`) with fresh random `board_mem_proj` (`1,377,619` unique PyTorch params).
  - Ran `1,200`-game 12-board ONNX distillation (`ml/runs/v4-warmstart`, `14m 56s`, `337,875` samples in 17 shards, `skipped=0`, 2 MPS `bf16` epochs at `lr=1.5e-4`, `B=512`). Evaluating on held-out `shard-00016.npz` (`17,875` samples) proved that zero-shot `transferred` strictly dominated 2-epoch hard-target CE (`distilled-ce`): **`99.05%` vs `96.76%`** teacher agreement, **`71.74%` vs `71.63%`** win accuracy, and **`0.9387` (`p50=0.8167`) vs `0.1664` (`p50=0.0082`)** policy entropy (`5.6×` entropy collapse under hard-target CE). Promoted `ml/runs/v4-warmstart/transferred` directly to `ml/models/v4-init` (archived CE run to `ml/runs/v4-warmstart/distilled-ce`).
- **Pilot PPO config & M5 health (`ml/runs/v4-ppo-pilot/run_config.json`, git `7686a1b55`, proof):**
  - `init=ml/models/v4-init`, `iterations=2`, `games=1400`, `workers=10`, `epochs=2`, `batch_size=512`, `lr=7e-5`, `ppo_clip=0.2`, `entropy=0.008`, `temperature=1.0`, `lam=0.8`, `lam_long=0.95`, `value_replay=1`, `league=True`, `include_rush=True`, `v2_anchor=ml/models/v2-ppo-full`, `extra_opponents=engine,onnx:ml/models/v3-ppo-pilot-i6`, `players=2,3,4,5`, `draft=True`, `draft_mix=True`, `draft_weight=1.6`, `size_weights=2:1.0,3:1.8,4:2.0,5:1.4`, all 12 boards, `backend=torch --amp` (`bf16`), `eval_games=24`, `eval_seed=11_000_000`, `seed=800_000_000`.
  - Rollout plan (`56` jobs, exact per iter): `200` games/opponent across 7 opponents (`self`, `heuristic`, `rush`, `engine`, `model:iter-00`, `onnx:v3-ppo-pilot-i6`, `onnx:v2-ppo-full`); size×draft counts `2p 140/91`, `3p 245/154`, `4p 273/175`, `5p 196/126`.
  - Wall-clock: **`50m 15s`** total for `iter-00` eval + 2 full iterations (~`25 min/iter` steady-state; MPS `bf16` train `5m 42s` on `iter-01` (`280k` samples) and `9m 38s` on `iter-02` (`280k` + `295.7k` value-replay), practically matching `v3` despite `180 → 340` `choice_memory` tokens).
  - PPO diagnostics: `iter-01` `ppo_init_ratio=0.9995`, `ppo_init_kl=6.9e-5`, `ppo_init_clip_frac=0.0`, `ppo_kl=0.0053`, `ppo_clip_frac=0.051`, `ppo_entropy=0.696`; `iter-02` `ppo_init_ratio=0.9992`, `ppo_init_kl=2.3e-4`, `ppo_init_clip_frac=0.0`, `ppo_kl=0.0047`, `ppo_clip_frac=0.049`, `ppo_entropy=0.684`. All 7 new/widened v4 parameter slices received non-zero updates (`global_proj[68:]` max `0.032`, `player_proj[46:49]` max `0.025`, `award_proj[56:]` max `0.029`, `choice_numeric[111:]` max `0.007`, `mem_role[3]` max `0.003`, `board_mem_proj`/`norm` max delta `0.007`).
  - Exported `ml/runs/v4-ppo-pilot/iter-02/model.onnx`: PyTorch↔ONNX max diff **`4.8e-6`**; Node `onnxruntime-web` verified via `eval_human_games.ts`.
  - In-loop 12-board draft quick eval (`seeds 11,000,000`, **`0 / 2,352` abandoned**):
    - `vs heuristic` (`iter-00 → iter-01 → iter-02`): `2p 75.0% (+22.7) → 75.0% (+22.9) → 75.0% (+20.6 VP)`, `3p 65.3% (+5.9) → 63.9% (+4.5) → 63.9% (+4.1 VP)`, `4p 47.9% (-0.2) → 49.0% (-0.5) → 50.0% (+0.25 VP)`, `5p 31.7% (-4.2) → 35.0% (-3.2) → 34.2% (-4.2 VP)`.
    - `vs start (iter-00)` 4-cell mean excess (`iter-01 → iter-02`): `-0.35% →` **`+2.01%`** (`iter-02`: `47.9% / 38.9% / 27.1% / 22.5%`).
    - `vs v2-ppo-full` 4-cell mean excess (`iter-01 → iter-02`): `+0.99% →` **`+2.19%`** (`iter-02`: `50.0% / 41.7% / 22.9% / 22.5%`).
- **Held-out 12-board benchmark (`seeds 12,000,000+` vs `v3-ppo-pilot-i6`, `seeds 12,100,000+` vs `v2-ppo-full`, `1,536` games / `1,535` finished / `1` abandoned in `v4_vs_v2` 4p nodraft, `461.1 s` on 8 M5 workers, `ml/runs/v4-ppo-pilot/bench_12m.json`, proof):**

  | Format | `v4-pilot/iter-02` vs `v3-ppo-pilot-i6` (win ± SE, z) | `v4-pilot/iter-02` vs `v2-ppo-full` (win ± SE, z) | Prior `v3-pilot-i6` vs `v2-full` | Parity |
  | :--- | :---: | :---: | :---: | :---: |
  | **2p draft** (`n=96`) | **`57.3% ± 3.0%`** (`z=+2.45`, `+6.75 VP`) | `55.2% ± 4.5%` (`z=+1.15`, `+1.23 VP`) | `56.2% ± 4.4%` | `50.0%` |
  | **2p nodraft** (`n=96`) | **`55.2% ± 3.1%`** (`z=+1.70`, `+2.69 VP`) | **`60.4% ± 3.9%`** (`z=+2.65`, `+7.41 VP`) | `55.2% ± 4.5%` | `50.0%` |
  | **3p draft** (`n=72`) | `35.4% ± 4.1%` (`z=+0.51`) | **`41.7% ± 4.6%`** (`z=+1.81`) | `33.3% ± 4.9%` | `33.3%` |
  | **3p nodraft** (`n=72`) | **`41.7% ± 4.6%`** (`z=+1.81`) | **`47.2% ± 6.0%`** (`z=+2.32`, `+2.28 VP`) | `50.0% ± 5.3%` | `33.3%` |
  | **4p draft** (`n=96`) | `27.1% ± 3.0%` (`z=+0.70`) | `26.6% ± 4.3%` (`z=+0.37`) | `26.0% ± 4.4%` | `25.0%` |
  | **4p nodraft** (`n=96/95`) | `24.0% ± 2.4%` (`z=-0.44`) | **`33.7% ± 4.7%`** (`z=+1.86`, `ab=1`) | `27.1% ± 3.7%` | `25.0%` |
  | **5p draft** (`n=120`) | `21.7% ± 2.4%` (`z=+0.70`) | `20.8% ± 3.3%` (`z=+0.25`) | `26.7% ± 4.3%` | `20.0%` |
  | **5p nodraft** (`n=120`) | `19.2% ± 2.5%` (`z=-0.33`) | **`34.2% ± 6.0%`** (`z=+2.38`) | `25.0% ± 3.5%` | `20.0%` |
  | **Pooled all 8 cells** | **`+3.10% ± 1.13%`** (`z=+2.73`, `ab=0`) | **`+7.89% ± 1.67%`** (`z=+4.71`, `ab=1`) | `+5.36%` | `0.0%` |
  | **Pooled 4 draft / 4 nodraft** | **`+3.28%`** (`z=+2.08`) / `+2.92%` (`z=+1.79`) | **`+3.98%`** (`z=+1.89`) / **`+11.79%`** (`z=+4.53`) | `+3.49%` / `+7.24%` | `0.0%` |

- **Human-game diagnostic suite (`ml/scripts/eval_human_games.ts`, `db/game.db`, `n=3` games, proof):**
  - Elite Draft Pick Rate: `51.4%` (`18/35`, tied with `v3-ppo-pilot-i6`).
  - Early Award Blunders: `5.5%` (`4/73` vs `v3-ppo-pilot-i6`'s `3/73`, all in `gf550c2943074` G4–G5).
  - Enabler-First Play Rate: `26.7%` (`16/60`, `p=23.1%` vs `v3-ppo-pilot-i6`'s `28.3%` `17/60`).
  - Premature Animal Delivery: `0.0%` (`0/9`).
  - Human Card-Play Agreement: **`19.0%` (`12/63`) Top-1 / `41.3%` (`26/63`) Top-3** (new high vs `v3-ppo-pilot-i6`'s `17.5% / 39.7%`).
- **Pre-registered verdict (proof):** **PASS** on all pipeline health and 2-iter pilot strength gates. Caveats: `seeds 12,000,000+` is the reused validation suite (`13,000,000+` remains untouched for release confirmation); `v4` WASM per-decision latency with `340`-token `choice_memory` is still **unknown**; early award blunders on `n=3` human games have not yet dropped after only 2 RL iterations (`award_proj[56:]` mean `|w|=0.0055`).

### 2026-12-06 — Untouched fresh-seed confirmation (`seeds 13,000,000+`, `1,536` games) & standalone `v3-ppo-pilot-i6` WASM latency

- **Protocol (proof):** Evaluated the exact shipped ONNX artifacts (`ml/models/v3-ppo-pilot-i6/model.onnx` vs `ml/models/v2-ppo-full/model.onnx` via `onnxruntime` CPUExecutionProvider, 1 thread/worker) on untouched disjoint seed blocks `13,000,000..13,007,047` (`480` distinct seeds, all 12 boards in `BoardName.ts`, mixed expansions `corpera,prelude,prelude2,venus?,colonies?,turmoil?,promo?`, full seat rotations: `96` seeds in 2p, `48` seeds in 3p/4p/5p → `1,536` scheduled / `1,532` finished / `4` abandoned games, `584.9 s` on 8 M5 workers). Paired seed-clustered SEs per cell; pooled CIs computed both analytically across disjoint cell estimators and via 10,000-resample stratified seed-cluster bootstrap.
- **Per-cell results (`v3-ppo-pilot-i6` ONNX vs `v2-ppo-full` ONNX, proof):**

  | Format | Games (finished / ab) | Win Rate ± SE | Excess vs Parity (`z`) | Margin ± SE | Parity |
  | :--- | :---: | :---: | :---: | :---: | :---: |
  | **2p draft** (`96` seeds) | `191` (`ab=1`) | `49.7% ± 3.2%` | `-0.3%` (`z=-0.08`) | `+3.04 ± 2.22 VP` | `50.0%` |
  | **2p nodraft** (`96` seeds) | `191` (`ab=1`) | **`57.3% ± 3.1%`** | **`+7.3%`** (`z=+2.39`) | `+5.95 ± 2.50 VP` | `50.0%` |
  | **3p draft** (`48` seeds) | `143` (`ab=1`) | **`41.7% ± 3.8%`** | **`+8.3%`** (`z=+2.21`) | `-4.30 ± 1.44 VP` | `33.3%` |
  | **3p nodraft** (`48` seeds) | `144` (`ab=0`) | **`45.1% ± 4.0%`** | **`+11.8%`** (`z=+2.93`) | `-0.19 ± 2.25 VP` | `33.3%` |
  | **4p draft** (`48` seeds) | `192` (`ab=0`) | `24.5% ± 2.8%` | `-0.5%` (`z=-0.18`) | `-8.53 ± 1.09 VP` | `25.0%` |
  | **4p nodraft** (`48` seeds) | `191` (`ab=1`) | **`39.8% ± 2.9%`** | **`+14.8%`** (`z=+5.17`) | `-5.67 ± 1.52 VP` | `25.0%` |
  | **5p draft** (`48` seeds) | `240` (`ab=0`) | **`24.6% ± 2.7%`** | **`+4.6%`** (`z=+1.71`) | `-8.56 ± 0.77 VP` | `20.0%` |
  | **5p nodraft** (`48` seeds) | `240` (`ab=0`) | **`32.1% ± 2.8%`** | **`+12.1%`** (`z=+4.26`) | `-7.32 ± 1.04 VP` | `20.0%` |
  | **Pooled all 8 cells** | **`1,532`** (`ab=4`) | — | **`+7.26% ± 1.13%`** (`z=+6.43`, `p=1.24e-10`) | 95% CI `[+5.05%, +9.47%]` (boot `[+5.09%, +9.48%]`) | `0.0%` |
  | **Pooled 4 no-draft** | `766` (`ab=2`) | — | **`+11.48% ± 1.62%`** (`z=+7.11`, `p=1.17e-12`) | 95% CI `[+8.32%, +14.65%]` | `0.0%` |
  | **Pooled 4 draft** | `766` (`ab=2`) | — | **`+3.03% ± 1.58%`** (`z=+1.93`, `p=0.054`) | 95% CI `[-0.05%, +6.12%]` | `0.0%` |
  | **Pooled 4p/5p draft** | `432` (`ab=0`) | — | `+2.03% ± 1.95%` (`z=+1.04`, `p=0.297`) | 95% CI `[-1.79%, +5.85%]` | `0.0%` |

- **Empirical mirror parity control (`all v2-ppo-full`, `seeds 13,090,000+`, `12` seeds/size = `168` games, `0` abandoned, proof):** `2p draft 50.0% ± 0.0%`, `3p draft 33.3% ± 0.0%`, `4p draft 25.0% ± 0.0%`, `5p draft 23.3% ± 3.3%` (`z=+1.00`, 11/12 seeds exact `20.0%`, 1 seed diverged across seatings from known minor multi-board engine non-determinism).
- **Standalone Node `onnxruntime-web` WASM latency (`src/server/bots/Model.ts` `OnnxModel`, `v3-ppo-pilot-i6@f954b93`, single-threaded, `76.95 s` wall, proof):**
  - Cold load + first decision: **`215.3 ms`**.
  - Amazonis Planitia Draft 2p (`corpera,prelude,prelude2`, `seeds 13,500,000+`, `60` games, `0` abandoned, `11,010` decisions): **`2.771 ms`** mean (`p50 2.599 ms`, `p95 3.815 ms`, `p99 4.821 ms`); `73.3% (+18.98 VP)` vs `heuristic`.
  - 12-board Mixed Expansions Draft 2p (`seeds 13,600,000+`, `60` games, `0` abandoned, `12,673` decisions): **`2.766 ms`** mean (`p50 2.638 ms`, `p95 3.636 ms`, `p99 4.341 ms`); `73.3% (+18.80 VP)` vs `heuristic`.
  - Combined across **`23,683` decisions**: **`2.77 ms/decision`** mean.

### 2026-12-06 — Resumed `iter-03..06` 12-board M5 fine-tune (`ml/runs/v3-ppo-pilot`, `lr=7e-5`) & `seeds 12,000,000+` benchmark (PASS)

- **Pre-flight fix & resume config (proof, git `43ccb9dbb`):**
  - Fixed `ml/tmbot/rl.py` (`_evaluate_parallel`) to persist `vs_start_games_*` and `vs_start_abandoned_*` in `history.jsonl` (`53/53` `pytest`, `VERIFIER_STATUS: PASS`, committed locally as `43ccb9dbb`), and published `iter-02` locally as `ml/models/v3-ppo-pilot-i2` (`ml/models/current -> v3-ppo-pilot-i2`, `8.6e-6` PyTorch↔ONNX diff, Node `onnxruntime-web` verified).
  - Resumed `ml/runs/v3-ppo-pilot` via `--resume --iterations 6 --lr 7e-5` (all other flags unchanged from `iter-01..02`: `1,400` games/iter, `workers=10`, `epochs=2`, `batch_size=512`, `ppo_clip=0.2`, `entropy=0.006`, `temperature=1.0`, `lam=0.8`, `lam_long=0.95`, `value_replay=1`, `league`, `extra_opponents=engine`, 12 boards, `draft_mix`, `backend=torch --amp`, `eval_games=24`, `eval_seed=11_000_000`, `seed=600_000_000`). League expanded automatically to 5 opponents (`40` jobs) on `iter-03` and 6 opponents (`48` jobs) on `iter-04..06`, with exact 50/50 `draft`/`nodraft` balance (`diff=0` everywhere).
- **Measured M5 wall-clock & PPO diagnostics (proof):**
  - Total `iter-03..06` wall-clock: **`94m 07s`** (`iter-03 23m 44s`, `iter-04 24m 04s`, `iter-05 23m 13s`, `iter-06 23m 06s`; avg **`23m 32s`/iter**).
  - PPO health across `iter-03..06`: `ppo_init_ratio = 0.9986 / 0.9999 / 0.9998 / 0.9999`, `ppo_init_kl = 1.2e-4 / 3.5e-4 / 2.9e-4 / 2.9e-5`, `ppo_init_clip_frac = 0.0 / 0.0 / 0.0020 / 0.0`, `ppo_kl = 0.0051 / 0.0048 / 0.0047 / 0.0045`, `ppo_clip_frac = 0.053 / 0.050 / 0.050 / 0.047`, `ppo_entropy = 0.742 / 0.730 / 0.715 / 0.717`.
  - In-loop 12-board draft quick eval (`seeds 11,000,000`, **`0 / 2,688` abandoned** across both `vs heuristic` and `vs start` in `iter-03..06`):
    - `vs heuristic` (`iter-00 → iter-02 → iter-06`): `2p 68.8% (+17.9) → 75.0% (+17.1) → 77.1% (+22.9 VP)`, `3p 54.2% (+2.0) → 62.5% (+4.6) → 62.5% (+5.4 VP)`, `4p 44.8% (-1.9) → 47.9% (-0.7) → 45.8% (+0.3 VP)`, `5p 32.5% (-4.0) → 36.5% (-3.9) → 35.0% (-3.7 VP)`.
    - `vs start (iter-00)` exact 4-cell mean excess (`iter-01 → iter-06`): `+1.90% → +3.45% → +0.14% → +4.39% → +5.56% →` **`+8.00%`** (`iter-06`: `58.3% / 47.2% / 32.3% / 22.5%`).
- **Held-out 12-board benchmark (`seeds 12,000,000+`, `1,536` games / `1,535` finished / `1` abandoned in `pilot_vs_v2_full` 3p nodraft, `592.7 s` on 8 M5 workers, proof):**

  | Format | `iter-06` vs `v3-s2/iter-06` (win ± SE, z) | `iter-06` vs `v2-full` (win ± SE, z) | Baseline `v3-full` vs `v2-full` | Delta vs baseline | Parity |
  | :--- | :---: | :---: | :---: | :---: | :---: |
  | **2p draft** (`n=96`) | `51.0% ± 3.8%` (`z=+0.27`) | **`56.2% ± 4.4%`** (`z=+1.43`, `+6.04 VP`) | `53.1% ± 4.3%` | `+3.1 pts` | `50.0%` |
  | **2p nodraft** (`n=96`) | **`60.4% ± 3.6%`** (`z=+2.87`, `+7.59 VP`) | **`55.2% ± 4.5%`** (`z=+1.15`, `+8.46 VP`) | `54.2% ± 3.6%` | `+1.0 pts` | `50.0%` |
  | **3p draft** (`n=72`) | `37.5% ± 5.4%` (`z=+0.77`) | `33.3% ± 4.9%` (`z=+0.00`) | `37.5% ± 5.0%` | `-4.2 pts` | `33.3%` |
  | **3p nodraft** (`n=72/71`) | `37.5% ± 5.4%` (`z=+0.77`) | **`50.0% ± 5.3%`** (`z=+3.14`, `ab=1`) | `39.6% ± 4.8%` | **`+10.4 pts`** | `33.3%` |
  | **4p draft** (`n=96`) | `25.0% ± 3.0%` (`z=+0.00`) | **`26.0% ± 4.4%`** (`z=+0.24`) | `20.8% ± 3.6%` | **`+5.2 pts`** | `25.0%` |
  | **4p nodraft** (`n=96`) | **`32.3% ± 3.2%`** (`z=+2.29`) | `27.1% ± 3.7%` (`z=+0.57`) | `32.3% ± 3.8%` | `-5.2 pts` | `25.0%` |
  | **5p draft** (`n=120`) | `21.7% ± 3.4%` (`z=+0.49`) | **`26.7% ± 4.3%`** (`z=+1.56`) | `17.5% ± 2.8%` | **`+9.2 pts`** | `20.0%` |
  | **5p nodraft** (`n=120`) | `23.3% ± 2.6%` (`z=+1.28`) | **`25.0% ± 3.5%`** (`z=+1.45`) | `31.7% ± 4.3%` | `-6.7 pts` | `20.0%` |
  | **Mean (win − parity)** | **`+4.01%`** (4p/5p draft `+0.83%`, nodraft `+6.30%`) | **`+5.36%`** (**4p/5p draft `+3.85%`**, nodraft **`+7.24%`**) | `+3.75%` (`-3.33%`, `+7.34%`) | **`+1.61%` (`+7.19%` in 4p/5p draft)** | `0.0%` |

- **Pre-registered verdict (proof):** **PASS** across all pipeline and strength gates:
  1. **4p/5p draft vs `v2-ppo-full`:** both `4p draft 26.0% >= 25.0%` and `5p draft 26.7% >= 20.0%` (`+3.85%` combined excess, `+7.19 pts` swing over `-3.33%` baseline).
  2. **No-draft & 2p retention vs `v2-ppo-full`:** `2p draft 56.2% >= 50.0%`, 4/4 no-draft mean excess `+7.24% >= +5.0%`, **0/8 cells below parity**. Caveat noted transparently: `5p nodraft` moved `31.7% → 25.0%` (`-6.7 pts`: `-1.20` two-sample pooled SE, `-1.54` single-sample baseline SE, still `+5.0 pts` above `20%` parity at `z=+1.45`).
  3. **Step over `v3-s2/iter-06` and `iter-02`:** `+4.01% >= +3.0%` vs `v3-s2/iter-06` (`0/8` below parity) and `+5.36% >= +5.0%` vs `v2-ppo-full`.
- **Human-game diagnostic suite (`ml/scripts/eval_human_games.ts`, `db/game.db`, 3 saved games `gf550c2943074` / `g1e84cc1c87bb` / `g8172b0755bad`, proof):**

  | Diagnostic | `v2-ppo-full` | `v3-ppo-full` | `v3-ppo-pilot-i6` (greedy) | `v3-ppo-pilot-i6` (`+lookahead`) |
  | :--- | :---: | :---: | :---: | :---: |
  | **Elite Draft Pick Rate** (`n=35`) | `37.1%` (`13/35`) | `51.4%` (`18/35`) | `51.4%` (`18/35`) | `51.4%` (`18/35`) |
  | **Early Award Blunders** (`n=73`, lower better) | `2.7%` (`2/73`) | **`1.4%` (`1/73`)** | `4.1%` (`3/73`) | `4.1%` (`3/73`) |
  | **Enabler-First Play Rate** (`n=60`) | `8.3%` (`5/60`, `p=9.7%`) | `23.3%` (`14/60`, `p=22.4%`) | **`28.3%`** (`17/60`, `p=25.3%`) | **`30.0%`** (`18/60`, `p=25.3%`) |
  | **Premature Animal Delivery** (`n=9`, lower better) | `0.0%` (`0/9`) | `0.0%` (`0/9`) | `0.0%` (`0/9`) | `0.0%` (`0/9`) |
  | **Human Card-Play Agreement** (`n=63`, Top-1 / Top-3) | `14.3% / 33.3%` | `17.5% / 38.1%` | `17.5% /` **`39.7%`** | `17.5% /` **`39.7%`** |

  - Improves Enabler-First (`+5.0 pts` greedy, `+6.7 pts` with `--lookahead` flipping `gf550c2943074` G4 `Advanced Alloys`) and Top-3 Human Agreement (`38.1% → 39.7%`) over `v3-ppo-full`; small regression on Early Award Blunders (`1/73 → 3/73`, all 3 in `gf550c2943074` G4–G5 on Amazonis Planitia, small-sample `n=3` saved games including consecutive snapshots).
- **Note:** `iter-04` hit the same already-logged `load_train_val_split` partial-tail-shard quirk (`validate 79` samples).

### 2026-12-05 — 2-iteration 12-board M5 fine-tune pilot (`ml/runs/v3-ppo-pilot`) & held-out `seeds 12,000,000+` benchmark

- **Run config (proof, `ml/runs/v3-ppo-pilot/run_config.json`, git `a2c63f7f8`):**
  - Warm-start: `ml/runs/v3-ppo-s2/iter-06` with `--refresh-cards` (`changed=True, diff_rows=4`, `cards_sha256=d83165c6...`).
  - Hyperparams: `iterations=2`, `games=1400`, `workers=10`, `epochs=2`, `batch_size=512`, `lr=5e-5`, `ppo_clip=0.2`, `entropy=0.006`, `temperature=1.0`, `lam=0.8`, `lam_long=0.95`, `normalize=True`, `value_replay=1`, `league=True`, `extra_opponents=engine`, `players=2,3,4,5`, `draft=True`, `draft_mix=True`, `expansions=corpera,prelude,prelude2,venus?,colonies?,turmoil?,promo?`, all 12 boards from `BoardName.ts`, `backend=torch`, `amp=True` (`bf16`), `eval_games=24`, `eval_seed=11_000_000`, `seed=600_000_000`.
  - Rollout balance (exact in both iters): `32` jobs, `350` games/opponent (`self`, `heuristic`, `engine`, `model:iter-00`), exact 50/50 draft/nodraft per size (`2p: 112/112`, `3p: 152/152`, `4p: 196/196`, `5p: 240/240`).
- **Measured M5 wall-clock & PPO diagnostics (proof):**
  - Total run wall-clock: **`41m 10s`** (`22:48:07 → 23:29:17`).
  - `iter-01` (`340,000` train, `0` replay, `1,328` steps): MPS `bf16` train **`5m 48s`**, eval (`672` games total; `336` logged `vs heuristic` had `0` abandoned) `4m 40s`; `ppo_init_ratio=0.9996`, `ppo_init_kl=0.00047`, `ppo_init_clip_frac=0.0039` (`2/512` samples from MPS `bf16` vs MLX FP32 logit rounding), `ppo_kl=0.0047`, `ppo_clip_frac=0.048`, `ppo_entropy=0.756`.
  - `iter-02` (`340,000` train + `340,480` state-only value-replay, `2,658` steps): self-play+shards `8m 02s`, MPS `bf16` train **`9m 15s`** (`+3m 27s` for 1× replay vs `+13–14 min` pre-fix), eval (`672` games total; `336` logged `vs heuristic` had `0` abandoned) `4m 37s` → **`21m 54s` full steady-state iteration** (vs `45–58 min/iter` in `v3-ppo-s3`). `ppo_init_ratio=0.9998`, `ppo_init_kl=0.00027`, `ppo_init_clip_frac=0.0000`, `ppo_kl=0.0044`, `ppo_clip_frac=0.046`, `ppo_entropy=0.750`, `train_win_accuracy=0.854` (`6,877` val samples).
  - In-loop 12-board draft quick eval (`seeds 11,000,000`, `0` abandoned across all `1,008` logged `vs heuristic` games; `672` `vs_start` games did not log `abandoned` prior to fixing `rl.py`):
    - `vs heuristic` (`iter-00 → iter-01 → iter-02`): `2p 68.8% → 72.9% → 75.0%`, `3p 54.2% → 58.3% → 62.5%`, `4p 44.8% → 43.8% → 47.9%`, `5p 32.5% → 37.1% → 36.5%`.
    - `vs start (iter-00)` (`iter-01 → iter-02`): `2p 50.0% → 60.4%`, `3p 37.5% → 36.1%`, `4p 27.6% → 24.0%`, `5p 20.8% → 21.7%` (exact mean excess `+1.90% → +3.45%`).
- **Held-out 12-board benchmark (`seeds 12,000,000+`, `1,536` games, `0` abandoned, `562.2 s` on 8 M5 workers, proof):**
  - Exact same protocol as the warm-start baseline (`pilot/iter-02` vs `pilot/iter-00` on `12,000,000+` and vs `onnx:v2-ppo-full` on `12,100,000+`, paired seed-clustered SEs):

    | Format | `pilot/iter-02` vs `v3-s2/iter-06` (win ± SE, z) | `pilot` vs `v2-full` (win ± SE, z) | Baseline `v3-full` vs `v2-full` | Delta vs baseline | Parity |
    | :--- | :---: | :---: | :---: | :---: | :---: |
    | **2p draft** (`n=96`) | `53.1% ± 3.5%` (`z=+0.90`) | **`55.2% ± 3.7%`** (`z=+1.40`) | `53.1% ± 4.3%` | `+2.1 pts` | `50.0%` |
    | **2p nodraft** (`n=96`) | `51.0% ± 3.5%` (`z=+0.30`) | `50.0% ± 4.5%` (`z=+0.00`) | `54.2% ± 3.6%` | `-4.2 pts` | `50.0%` |
    | **3p draft** (`n=72`) | `37.5% ± 5.8%` (`z=+0.72`) | `36.1% ± 4.4%` (`z=+0.62`) | `37.5% ± 5.0%` | `-1.4 pts` | `33.3%` |
    | **3p nodraft** (`n=72`) | `37.5% ± 3.7%` (`z=+1.14`) | **`43.1% ± 4.7%`** (`z=+2.07`) | `39.6% ± 4.8%` | `+3.5 pts` | `33.3%` |
    | **4p draft** (`n=96`) | `25.0% ± 3.4%` (`z=+0.00`) | `24.0% ± 4.4%` (`z=-0.24`) | `20.8% ± 3.6%` | **`+3.2 pts`** | `25.0%` |
    | **4p nodraft** (`n=96`) | `26.0% ± 2.4%` (`z=+0.44`) | **`33.3% ± 4.2%`** (`z=+2.00`) | `32.3% ± 3.8%` | `+1.0 pts` | `25.0%` |
    | **5p draft** (`n=120`) | **`26.7% ± 2.9%`** (`z=+2.33`) | **`15.8% ± 3.4%`** (`z=-1.23`) | `17.5% ± 2.8%` | **`-1.7 pts`** | `20.0%` |
    | **5p nodraft** (`n=120`) | `21.7% ± 2.7%` (`z=+0.62`) | **`30.8% ± 4.2%`** (`z=+2.60`) | `31.7% ± 4.3%` | `-0.9 pts` | `20.0%` |
    | **Mean (win − parity)** | **`+2.73%`** (4p/5p draft `+3.33%`) | **`+3.96%`** (4p/5p draft `-2.60%`, nodraft `+7.22%`) | `+3.75%` (`-3.33%`, `+7.34%`) | `+0.21%` (`+0.73%`) | `0.0%` |

- **Pre-registered verdict (proof + proposal):** **Marginal / Middle Ground** (PASS bars met on pipeline speed, warm-start gain `+2.73%` with `5p draft 26.7% z=+2.33`, and no-draft/2p non-regression `+7.22%`; **not met** on 4p/5p draft vs `v2-ppo-full` at `-2.60%` vs `+0.7%` bar because `5p draft` remained `15.8%`; none of the 3 FAIL triggers fired). Because `vs_start` trended up and `ppo_kl = 0.0044` was very conservative over only `480` 5p-draft games (vs `v2-ppo-full`'s `25,600` all-draft games), the pre-registered middle-ground rule allows extending via `--resume` (or closing the pilot first and running a 4–6 iter stage at `lr=7e-5`–`8e-5`).
- **New non-blocking imperfections observed:**
  - `load_train_val_split` holds out whole trailing shards (`max(1, int(n * 0.05))`); on `iter-01` (`18` shards), the trailing partial shard had only `480` decisions, inflating `train_win_accuracy` (`0.960`) vs `iter-02`'s `6,877`-sample tail shard (`0.854`).
  - `iter-01` had `ppo_init_clip_frac=0.0039` (`2/512` samples) from MPS `bf16` vs MLX FP32 logit rounding (`iter-02=0.0000`).

### 2026-12-05 — Pipeline fixes (`16fb226d3`), M5 MPS speedup profile, and 12-board warm-start benchmark (`v3-full` vs `v3-s2/iter-06` vs `v2-full`)

- **Context & motivation (proof):** Cross-lab review (`claude` + `codex`, 2 rounds) and codebase audit of `v3` (`ml/V3_REPORT.md`, `ml/runs/v3-ppo-s3/history.jsonl`) identified why Stage 3 stalled and why moving training to Google Colab would be premature:
  1. `v3-ppo-full` was trained *before* commits `6467176d6`, `f86b0cab6`, and `02f770a19` — so it trained with 0% 3p/5p draft games (`--draft-mix` worker-parity bug), broken `t. cimmeria` board one-hot, stale `vpPer` on 4 cards, and Stage 3's `T=0.85` tempered-`logp` PPO clipping bug (`vs_start` win rates in Stage 3 stayed within ~1 SE of parity across iter 1–4: `51.2% / 35.0% / 25.9% / 22.0%`).
  2. Even after `02f770a19`, four pipeline flaws remained: `sample_choice` still introduced off-policy bias at `T != 1`; `_worker_drafts` still gave 60/40 draft splits and missed `(size, opponent)` cells at `workers=20, sizes=4, opponents>=6`; `rl.py` had no crash-safe resume path or persisted run config and reused fixed `EVAL_SEED=1_000_000`; and `torch_train.py` / `train.py` ran full 180-token `choice_blocks` on all value-only replay samples (`policy_mask == 0`, 2/3 of every batch), padded randomly shuffled batches to `max(counts)`, doubled validation forwards, and synced GPU→CPU on every step via `loss.item()`.
- **Fixes implemented & verified (proof, commit `16fb226d3` on `harness/self-play`):**
  1. **Value-only replay bypass & MPS throughput (`dataset.py`, `model.py`, `torch_model.py`, `train.py`, `torch_train.py`):** added `StateEncoder.encode_entities()`, `PolicyValueNet.forward_value()`, and `DecisionDataset.batch_state_only()` to skip choice encoding and cross/self-attention completely on replay batches; added `DecisionDataset.bucketed_batches()` (megabatch length-bucketing by choice count); added `_prune_value_only_grads()` in MLX `train.py` so `AdamW` leaves policy-only parameters and optimizer state bit-exact unchanged on replay steps while updating shared `CardEncoder` cleanly (caught by independent verifier); fixed double forward in `evaluate()`; removed per-step `.item()` GPU syncs; enabled `bfloat16` autocast (with FP32 loss math) on MPS and `bf16`-capable CUDA (`_supports_bf16`).
  2. **PPO temperature consistency & diagnostics (`selfplay.py`, `train.py`, `torch_train.py`):** `sample_choice()` logs exact behavior-policy `logp` at `temperature > 0` paired with matching `policy_temperature` in PPO updates (ensuring `init_ratio == 1.0`, `init_kl == 0.0`, `init_clip_frac == 0.0` with zero off-policy bias; `T=1.0` default). Epoch 0 always places an on-policy batch first so `ppo_init_*` measures unmodified `init` weights; per-epoch `ppo_kl`, `ppo_clip_frac`, and `ppo_entropy` are logged and saved to `history.jsonl`.
  3. **Quota-balanced rollouts, crash-safe resume & provenance (`rl.py`, `cards.py`):** replaced worker-parity `--draft-mix` with `plan_rollout_jobs()` giving exact balanced `(players, opponent, draft)` quotas (draft/nodraft diff `<= 1` per cell and globally, independent of worker/opponent parity), launched via `ThreadPoolExecutor` in LPT order with future cancellation on failure; `run()` refuses overwrite unless `--resume` is passed, gates resume strictly against `history.jsonl` + checkpoint files (`model.safetensors`, `config.json`, `cards.json`), restricts `--league` strictly to `0 .. iteration - 2`, persists `run_config.json` (git commit, boards, `cards_sha256`, hyperparams), supports `--eval-seed` / `--rotate-eval-seeds`, and adds schema-validated `refresh_cards()` / `--refresh-cards` (verified against `config.json` `n_cards`/`card_features` so incompatible schemas like v2's `88` card features are rejected without mutating `cards.json`).
  4. **Verification (proof):** independent `verifier` subagent returned `VERIFIER_STATUS: PASS` after fixing 2 blocking findings (MLX `AdamW` policy-param drift on replay steps; `refresh_cards` `config.json` schema guard). `52/52` Python `pytest` (`NO_PROXY=127.0.0.1` needed due to host `HTTP_PROXY` env), `67/67` TS bot/harness/route Mocha tests, `npm run build:server` exit 0. Commit `16fb226d3` kept local (no private `backup` remote; `origin` is public upstream).
- **M5 MPS profiling & Colab analysis (proof + proposal):**
  - Historical wall-clock from disk timestamps on M5: `v2-ppo-s2` (`1,600` games/iter, `value-replay=1`) took ~`42 min/iter` (`~9 min` selfplay + `~2 min` shards + `~23 min` MPS training + `~8.5 min` eval); `v3-ppo-s3` (`1,400` games/iter, `value-replay=2`, 180-token cross-attn) took `31 / 45 / 58 / 57 min` across iter 1–4 (`~40 min` MPS training + `~17 min` CPU selfplay/shards/eval at 3× shards, `+13–14 min` per replay shard set).
  - Real choice-count distribution (`ml/runs/v2-ppo-s2/work-01/shards`, first 3 shards, `N=60,000`): `p50=9`, `p75=16`, `p90=28`, `p95=35`, `p99=49`, `max=127`, `mean=12.0`. Random batching (`B=512`) padded to mean width `75.0` (`3.2 ms/batch`); 20-batch megabatch bucketing dropped mean padded width to **`16.9`** (`1.7 ms/batch`, `4.4×` narrower; batch construction is not the bottleneck).
  - Isolated M5 MPS step times (`v3-ppo-full` `1.51M` params, `B=512`):

    | Variant | FP32 (`amp=False`) | BF16 (`amp=True`) |
    | :--- | :---: | :---: |
    | Full forward+backward (`C=128`) | `692.8 ms/step` | `515.7 ms/step` |
    | Full forward+backward (`C=75`, old random-pad mean) | `523.5 ms/step` | `391.4 ms/step` |
    | Full forward+backward (`C=32`) | `353.7 ms/step` | `277.4 ms/step` |
    | Full forward+backward (`C=17`, bucketed mean) | `309.1 ms/step` | `265.8 ms/step` |
    | State-only value pass (value replay) | `155.1 ms/step` | `139.9 ms/step` |

  - End-to-end 1:2 on-policy:replay MPS benchmark (`N=4,096` train + `8,192` replay + `4,096` val, real choice distribution `mean=13.1, p50=9, p95=37, max=116`, `B=512`):
    - Old loop-only (mixed replay, random pad, FP32, `.item()` sync): `24` steps in **`13.47 s`** (`561.2 ms/step`).
    - New `torch_train.train` FP32 (incl. 50% val + checkpoint save): **`7.56 s`** (**`1.78×`** vs old loop-only).
    - New `torch_train.train` BF16 (incl. 50% val + checkpoint save): **`6.12 s`** (**`2.20×`** vs old loop-only; `policy_loss=2.150`, `ppo_kl=1.329`, `ppo_entropy=2.150`, `ppo_init_ratio=0.0282` identical to FP32 to 3–4 sig figs). At real 5% validation instead of 50%, projected steady-state training drops from `~40 min` to `~14–16 min/iter` (**unverified** until a full iteration runs).
  - **Colab verdict (proposal):** stay local on M5. Colab Free (`T4`, 2 vCPU) would severely bottleneck the 17 min CPU Node/MLX self-play phase; paid Colab (`L4`/`A100`, ~12 vCPU) is **unverified** on Linux `mlx[cpu]` + Node + Drive I/O and offers minimal net speedup once local MPS training drops to ~14–16 min.
- **12-board warm-start benchmark (proof):**
  - Protocol: `refresh_cards` applied to isolated copies of `ml/models/v3-ppo-full` and `ml/runs/v3-ppo-s2/iter-06` (`999/999` card order match; `4` cards updated: `Physics Complex`, `Luna Mining Hub`, `Luna Train Station` `vpPer: 1→2`; `Ancient Shipyards` `vpPer: 1→-1`). Played on unseen held-out `seeds 12,000,000+` (`12,100,000+` vs `v2-ppo-full` via `onnx:`), all 12 boards in `BoardName.ts`, mixed expansions (`corpera,prelude,prelude2,venus?,colonies?,turmoil?,promo?`), full seat rotations, `1,536` games (`1,534` finished, `2` abandoned in `v3_full_vs_v2_full` 3p nodraft), `608.6 s` on 8 M5 workers. Standard errors are **paired, seed-clustered** across seat rotations (`48` seeds for 2p, `24` seeds for 3p/4p/5p). Note: in multiplayer (`N >= 3`), `margin = my_vp - max(other_vps)` has a negative order-statistic baseline at parity (`~ -5` to `-11 VP`), so `win_rate` vs `1/N` parity is the primary strength signal.

    | Format | `v3-full` vs `v3-s2/iter-06` (win ± SE, z) | `v3-full` vs `v3-s2` margin | `v3-full` vs `v2-full` (win ± SE, z) | `v3-full` vs `v2-full` margin | Parity |
    | :--- | :---: | :---: | :---: | :---: | :---: |
    | **2p draft** (`n=96`) | `50.0% ± 3.9%` (`z=+0.00`) | `+2.85 ± 2.64 VP` | `53.1% ± 4.3%` (`z=+0.72`) | `+2.93 ± 2.60 VP` | `50.0%` |
    | **2p nodraft** (`n=96`) | `49.0% ± 2.8%` (`z=-0.37`) | `+1.05 ± 1.80 VP` | `54.2% ± 3.6%` (`z=+1.16`) | `+0.54 ± 2.58 VP` | `50.0%` |
    | **3p draft** (`n=72`) | `33.3% ± 4.9%` (`z=+0.00`) | `-5.15 ± 1.94 VP` | `37.5% ± 5.0%` (`z=+0.83`) | `-6.81 ± 2.70 VP` | `33.3%` |
    | **3p nodraft** (`n=72/70`) | `36.1% ± 4.0%` (`z=+0.70`) | `-6.68 ± 1.49 VP` | `39.6% ± 4.8%` (`z=+1.30`) | `-5.60 ± 2.65 VP` | `33.3%` |
    | **4p draft** (`n=96`) | `25.0% ± 3.4%` (`z=+0.00`) | `-9.56 ± 1.29 VP` | **`20.8% ± 3.6%`** (`z=-1.16`) | `-9.15 ± 2.27 VP` | `25.0%` |
    | **4p nodraft** (`n=96`) | `26.0% ± 3.5%` (`z=+0.30`) | `-10.70 ± 1.25 VP` | **`32.3% ± 3.8%`** (`z=+1.90`) | `-9.32 ± 2.80 VP` | `25.0%` |
    | **5p draft** (`n=120`) | `17.5% ± 3.3%` (`z=-0.77`) | `-9.26 ± 0.95 VP` | **`17.5% ± 2.8%`** (`z=-0.90`) | `-10.99 ± 0.97 VP` | `20.0%` |
    | **5p nodraft** (`n=120`) | `23.8% ± 2.3%` (`z=+1.62`) | `-8.96 ± 1.09 VP` | **`31.7% ± 4.3%`** (`z=+2.70`) | `-9.92 ± 1.63 VP` | `20.0%` |

  - **Findings (proof + proposals):**
    1. **Stage 3 (`v3-ppo-full`) is statistically tied with Stage 2 (`v3-ppo-s2/iter-06`):** exact parity in 2p/3p/4p draft, slight `-2.5%` dip in 5p draft and `+3.8%` bump in 5p nodraft (mirroring the broken `--draft-mix` training bias). **Proposal:** warm-start the next fine-tune from `ml/runs/v3-ppo-s2/iter-06` with `--refresh-cards` to avoid Stage 3's broken-`T=0.85` sharpening at zero strength loss.
    2. **12-board `v3` vs `v2` splits sharply by draft mode:** `v3` beats `v2` across all 4 no-draft table sizes (up to `+11.7 pts` in 5p nodraft, `z=+2.70`), but trails `v2` in 4p draft (`-4.2 pts`) and 5p draft (`-2.5 pts`). This directly validates running a corrected 12-board, quota-balanced `--draft-mix`, `T=1.0` fine-tune pilot.
- **Boundaries, imperfections & unknowns:**
  - **Unknown:** live human win rate vs `v3` (only 3 saved human games / 63 positions audited so far); post-`02f770a19` 2-ply lookahead strength; exact wall-clock of a full 1,400-game iteration after `16fb226d3`; paid Colab L4/A100 throughput.
  - **Non-blocking imperfections logged (`.log.md`):** `ml/tmbot/train.py` relies on lazy `AdamW` state init (unreachable in `train()` due to epoch-0 on-policy swap, but direct calls to `_prune_value_only_grads` before any policy step would hit `KeyError` on a later policy step); pre-existing per-epoch `running` loss divisor quirk on the first log line of `epoch >= 1` in `train.py` and `torch_train.py`.

### 2026-12-05 — `tmbot v3` initial training & post-hoc bugfixes (historical pointer)

- **Proof:** `v3` (`4ae3497f6`) expanded card features `74 → 158` (`172` encoded), added board-aware track normalization and 180-token per-card cross-attention (`1.51M` params), and trained `25,120` games across 3 stages (`v3-init` + `v3-ppo-s1/s2/s3`). Reported 6/6 sweep vs `v2-ppo-full` on Amazonis + 4-board 2p–4p (`ml/V3_REPORT.md`, untracked). Subsequent bugfixes landed in `6467176d6`, `f86b0cab6`, and `02f770a19` *after* `v3-ppo-full` was trained, motivating the 2026-12-05 audit, fixes, and 12-board re-benchmark above.

### 2026-12-04 — `tmbot v2` overnight PPO run (historical pointer)

- **Proof:** `v2` (`cd1b4026a`) introduced lossless encoders, entity/choice attention (`1.29M` params), and clipped PPO + dense multiplayer GAE across `25,600` games on all 12 boards drafted (`ml/V2_NIGHT_REPORT.md`, untracked; `ml/runs/v2-ppo-s2/confirm_eval.json`). On `7,600` unseen confirmation games (`0` abandoned), beat `v1` (`mix-1`) by `+24` to `+35 pts` across 2p–5p mixed draft.

### 2026-11-28 → 2026-12-02 — `tmbot v1` baseline (`imitation`, `awr`, `gae`, `all-3`, `mix-1`) (historical pointer)

- **Proof:** Initial in-memory harness, linear-pooling `PolicyValueNet`, AWR/GAE self-play, multi-expansion mixing (`mix-1`, `34426f90d`), and pure-Node ONNX WASM deployment (`ba98d2594`). Full progression in `ml/README.md` and `ml/NIGHT_REPORT.md`.
