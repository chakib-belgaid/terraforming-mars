# tmbot

Training data and encoders for a small Terraforming Mars bot, built on the in-memory
self-play harness in [src/server/harness](../src/server/harness).

## Setup

```bash
cd ml
uv sync
uv run pytest
```

Node dependencies must be installed at the repository root (`npm ci`): the harness runs the
real TypeScript engine.

## Make a dataset

```bash
uv run python -m tmbot.generate --games 1000 --workers 8 --out data/raw
uv run python -m tmbot.dataset data/raw/*.jsonl.gz --out data/shards
```

1,000 heuristic-vs-heuristic games take about 21 s on 8 workers (Apple Silicon), giving
about 296k decisions in 20 MB of shards. `--seats` and `--expansions` pass through to the harness.

## What a sample holds

One sample is one decision by one player:

| Key | Shape | Meaning |
| --- | --- | --- |
| `state_globals` | `[G]` | generation, global parameters, phase, ruling party |
| `state_players` | `[5, P]` | TR, VP, stock, production, tags... The decider is row 0 |
| `state_hand`, `state_preludes` | `[40]`, `[4]` | card ids in the decider's hand |
| `state_tableau` | `[5, 80]` | card ids in play, with `state_tableau_resources` |
| `state_board_tile`, `state_board_owner` | `[160]` | tile class and owner per space (0 none, 1 decider, 2+ opponents) |
| `state_milestones`, `state_awards` | `[8]` | hashed names, with owners and award scores |
| `choice_kind` | `[C]` | hashed move type, e.g. `Play project card\|projectCard` |
| `choice_cards` | `[C, 4]` | card ids a choice names |
| `choice_space` | `[C]` | space index a choice names |
| `choice_numeric` | `[C, 45]` | payment, amount, response type, units |
| `target` | | index of the choice the player made |
| `won`, `margin`, `vp` | | how the game ended for the decider |

Card ids index `cards.json`, written next to the shards: one row of static features per card,
exported from the engine (`CardTable.features`). Opponents' hands are never included.

`DecisionDataset(paths).batch(indices)` returns these arrays with choices padded to the
largest decision in the batch, plus `choice_mask`.

## Train and evaluate

```bash
uv run python -m tmbot.train data/shards --out models/imitation-v1 --epochs 4
uv run python -m tmbot.play models/imitation-v1 --games 200 --opponent heuristic
```

`PolicyValueNet` (1.3M parameters) encodes the state into one vector and each choice into
another, then scores every choice; a value head predicts the win and VP margin. Card embeddings
start from the engine's static card features. `play` runs the model in real games from both
seats, on seeds 1,000,000 and up, away from the training seeds.

First run (4,000 heuristic games with jitter, 1.14M decisions, 4 epochs, about 16 minutes on an M5):

| Measure | Result |
| --- | --- |
| Held-out agreement with the heuristic | 70.5% (first choice: 23.8%, uniform random: 21.1%) |
| Held-out win prediction | 74.9% |
| Against random, 400 games | won 100%, +61 VP |
| Against the heuristic, 400 games | won 25.8%, -14 VP |

Most disagreements were in the action menu ("Take your first/next action": 65-68% agreement,
63% of decisions). Choices now also carry the targeted player's seat and the facts of the space
they name (bonuses, neighbors). That raised agreement to 71.5% (imitation v2) but not the win
rate: copying the heuristic caps the model below it.

## Improve by self-play

```bash
uv run python -m tmbot.rl --init models/imitation-v2 --out runs/awr-1 --iterations 6 --games 3000
```

Each iteration the model plays 3,000 games, sampling its moves, against itself, the heuristic and
the jittered heuristic (`tmbot.selfplay`, on the CPU: faster than the GPU for batch-1 inference
across 9 workers). It is then fine-tuned by advantage-weighted regression: each move's weight is
`exp((won - predicted win) / beta)`, so moves that beat the model's own expectation count more.
An iteration takes about 10 minutes on an M5.

| Iteration | Win rate vs heuristic | VP margin |
| --- | --- | --- |
| 0 (imitation v2) | 24.0% | -14.9 |
| 1 | 30.5% | -9.9 |
| 2 | 35.0% | -6.3 |
| 3 | 37.0% | -5.0 |
| 4 | 40.0% | -5.3 |
| 5 | 39.8% | -4.1 |
| 6 | 42.0% | -2.7 |

Each row is 200 games: 100 evaluation seeds, each played from both seats. On 1,000 fresh games
(seeds from 3,000,000), imitation v2 wins 23.5% (-14.9 VP) and iteration 6 wins 43.2% (-3.4 VP)
against the heuristic, and 100% (+73 VP) against random.

A second run of 6 iterations from there (`--init runs/awr-1/iter-06 --seed 20000000`) flattened
out. Its 200-game evaluations moved between 42.5% and 48.5%, within the noise of 200 games
(standard error about 3.5 points). On the same 1,000 fresh games:

| Model | Win rate vs heuristic | VP margin |
| --- | --- | --- |
| imitation v2 | 23.5% | -14.9 |
| run 1, iteration 6 (`awr-1`) | 43.2% | -3.4 |
| run 2, iteration 3 | 46.1% | -2.0 |
| run 2, iteration 4 | 46.2% | -1.9 |
| run 2, iteration 6 (`awr-2`) | 45.8% | -1.7 |

The advantage is one game outcome minus the model's estimate, shared by all of a game's
~280 decisions, so most of the signal for any single move is noise. That likely explains the
plateau.

### Per-move credit with GAE

```bash
uv run python -m tmbot.rl --init models/awr-2 --out runs/gae-1 --iterations 6 --games 3000 \
    --lam 0.95 --normalize --beta 1.0 --seed 30000000
```

`--lam` computes generalized advantage estimates over each player's decisions: a move is
credited with how the model's own win estimate changed after it, blended toward the final
result with weight `lam`. These advantages are smaller (standard deviation about 0.15), so
`--normalize` scales them to unit spread before the AWR weighting.

| GAE iteration | Win rate vs heuristic (200 games) | VP margin |
| --- | --- | --- |
| 0 (`awr-2`) | 42.5% | -0.9 |
| 1 | 52.8% | +0.5 |
| 2 | 50.0% | +1.8 |
| 3 | 53.0% | +3.0 |
| 4 | 53.5% | +3.1 |
| 5 | 57.5% | +3.9 |
| 6 | 60.0% | +5.2 |

On the same 1,000 fresh games as above, iteration 3 wins 52.8% (+2.0 VP), iteration 5 57.8%
(+4.3 VP) and iteration 6 (`gae-1`) **61.4% (+5.5 VP)** against the heuristic, which it now
beats. Per-move credit broke the plateau where whole-game credit had stalled at about 46%.

### League self-play, λ and expansions

`--league` adds the run's recent checkpoints to the self-play opponents and scores each new model
head to head against the run's start (`vs_start_*`), which keeps measuring progress once the
heuristic is beaten. `--expansions` sets the expansions for self-play and evaluation, and
`tmbot.play --opponent model:PATH` plays one saved model against another.

An overnight series of runs (see [NIGHT_REPORT.md](NIGHT_REPORT.md)) found λ 0.6-0.8 better than
0.95, and model size not a bottleneck. It ended with `models/exp-1`, which wins 79.3% against the
heuristic in the base game and 65.7% with Prelude, Venus, Colonies and Turmoil (1,000 games each).

### Three players with the draft

`exp-1` trained only at two-player tables without the draft. `--players` and `--draft` (on
`tmbot.rl`, `tmbot.selfplay` and `tmbot.play`) train and evaluate at other tables; the model takes
every seat in turn and the opponent fills the others, so parity is one win in `players`.

```bash
uv run python -m tmbot.rl --init models/exp-1 --out runs/p3-1 --iterations 8 --lam 0.8 --normalize \
    --beta 1.0 --league --seed 120000000 --expansions corpera,prelude,prelude2 --players 3 --draft
```

At three drafted players with Corporate Era, Prelude and Prelude 2 (parity 33%):

| Model | vs two heuristics (600 games) | vs two `exp-1` (2,700 games) |
| --- | --- | --- |
| `exp-1` | 47.7% (-0.7 VP) | parity |
| iteration 8 (`p3-1`) | **65.2% (+4.8 VP)** | **55.2% (+1.5 VP)** |

Both columns use seeds the run never saw (from 3,000,000 and 3,100,000). The margin is against
the best other player.

`--players 3,4,5` mixes table sizes in one run, so one model serves them all. Run it with a
multiple of the sizes times the league's five opponents as `--workers`, so every size meets every
opponent:

```bash
uv run python -m tmbot.rl --init models/p3-1 --out runs/p345-1 --iterations 8 --workers 15 --eval-games 60 \
    --lam 0.8 --normalize --beta 1.0 --league --seed 130000000 --expansions corpera,prelude,prelude2 \
    --players 3,4,5 --draft
```

Iteration 8 (`p345-1`), drafted with Corporate Era, Prelude and Prelude 2, 200 unseen seeds per size:

| Players (parity) | `p3-1` vs heuristics | `p345-1` vs heuristics | `p345-1` vs `p3-1` |
| --- | --- | --- | --- |
| 2 (50%) | 83.8% (+19.7 VP) | **87.7% (+21.5 VP)** | |
| 3 (33%) | 65.2% (+4.8 VP) | **73.4% (+7.7 VP)** | **48.1% (-1.6 VP)** |
| 4 (25%) | 43.0% (-2.0 VP) | **57.4% (+1.7 VP)** | **41.2% (-2.8 VP)** |
| 5 (20%) | 30.8% (-5.3 VP) | **42.1% (-2.4 VP)** | **35.0% (-4.0 VP)** |

The heuristic columns share seeds from 3,000,000; the head-to-head uses seeds from 3,200,000.

`p345-1` funds an award in about 0.3% of the decisions that offer one, and lost a game against LLM
players by one point after passing its last generation with 70 M€ and an award it led still open.
Rules over its picks (fund an award it leads once about three generations are left; in the last
generation, take points instead of passing) made it weaker: 66.4% instead of 73.4% at three players
against two heuristics on the same 600 games. Spending alone (72.8%) and awards only in the
estimated last generation (71.7%) did not help either. In 30 logged games the award rule fired 29
times, mostly one to seven generations before the end, and the estimate of generations left ran
about one generation short. The rules are on the local branch `experiment/scoring-rules`.

### Other boards

Training and the tables above use Tharsis, the harness default. `--boards` picks another board for
`tmbot.play`, e.g. `--boards "amazonis planitia"`, or several that the seeds take in turn. `p345-1` at two players against the heuristic,
drafted, on the same 200 seeds from 3,000,000:

| Board | Win rate (parity 50%) | Margin |
| --- | --- | --- |
| Tharsis | **87.7%** | +21.5 VP |
| Amazonis Planitia | 42.6% | -3.2 VP |
| Elysium | 41.6% | -4.2 VP |
| Hellas | 35.7% | -5.4 VP |

It loses to the heuristic on every board it was not trained on. Each board has its own map,
milestones and awards. On Amazonis Planitia it also lost 139 to 206 against a human, after funding
two of the three awards that the human won.

### One model per board, or one for all

`--boards` in `tmbot.rl` rotates boards game by game. Two runs from `p345-1`
with the same budget (6 iterations of 1,800 two-player games), run side by side in about three
hours: a specialist on Amazonis Planitia alone, and a generic model on four boards, so it saw a
quarter as many Amazonis games:

```bash
uv run python -m tmbot.rl --init models/p345-1 --out runs/board-mix --iterations 6 --workers 20 \
    --eval-games 60 --lam 0.8 --normalize --beta 1.0 --league --seed 150000000 \
    --expansions corpera,prelude,prelude2 --players 2 --draft --boards "tharsis,amazonis planitia,elysium,hellas"
```

The specialist was `--out runs/board-amazonis --workers 10 --seed 140000000 --boards "amazonis planitia"`.
Both at iteration 6 against the heuristic at two players, on the same 200 seeds from 3,000,000:

| Board | `p345-1` | Specialist | Generic |
| --- | --- | --- | --- |
| Tharsis | 87.7% | 87.3% | **90.2%** |
| Amazonis Planitia | 42.6% | **58.5%** | 54.4% |
| Elysium | 41.6% | 48.0% | **51.0%** |
| Hellas | 35.7% | 49.7% | **51.7%** |
| Utopia Planitia (unseen) | 31.5% | 40.7% | 40.0% |
| Terra Cimmeria Nova (unseen) | 32.5% | 37.5% | 36.6% |
| Arabia Terra (unseen) | 27.8% | 36.0% | 30.6% |

On Amazonis Planitia the specialist beats the generic model head to head, 58.3% (+4.4 VP) on 200
seeds from 3,200,000. The specialist also improved on boards it never played: on Elysium and Hellas
it came within 3 points of the generic model, which trained on them, and on the unseen boards it did
as well or better. Neither model reached parity on the unseen boards.
Neither model has been measured at three to five players.

### All boards at two to five players

One model for every board and table size: the generic model above trained on all 12 boards at
two to five drafted players, 10 iterations (`all-1`), then 10 more from its last (`all-2`, seed
180000000), in under five hours:

```bash
uv run python -m tmbot.rl --init runs/board-mix/iter-06 --out runs/all-1 --iterations 10 --workers 20 \
    --eval-games 60 --lam 0.8 --normalize --beta 1.0 --league --seed 160000000 \
    --expansions corpera,prelude,prelude2 --players 2,3,4,5 --draft \
    --boards "tharsis,hellas,elysium,utopia planitia,vastitas borealis nova,terra cimmeria nova,amazonis planitia,arabia terra,vastitas borealis,amazonis p.,t. cimmeria,Hollandia"
```

`all-2` saw Tharsis in one game in 12 and lost 3 to 5 points there against `p345-1` at three to
five players. `all-3` fine-tuned it for 8 iterations (seed 200000000) with Tharsis listed six
times among the 17 entries of `--boards`, about a third of the games, in an hour and forty
minutes. Against the heuristics, 200 seeds per size from 3,000,000; on all boards the seeds take
the 12 boards in turn:

| Players (parity) | `p345-1`, all boards | `all-2` | `all-3` | `p345-1`, Tharsis | `all-2` | `all-3` |
| --- | --- | --- | --- | --- | --- | --- |
| 2 (50%) | 40.7% (-4.1 VP) | 63.7% (+8.7 VP) | **66.0% (+9.7 VP)** | 87.7% (+21.5 VP) | 89.0% (+22.7 VP) | **89.2% (+23.6 VP)** |
| 3 (33%) | 27.8% (-8.0 VP) | 42.0% (-2.2 VP) | **46.8% (-1.0 VP)** | 73.4% (+7.7 VP) | 70.1% (+7.4 VP) | **75.2% (+8.0 VP)** |
| 4 (25%) | 21.1% (-8.2 VP) | 29.7% (-5.3 VP) | **34.4% (-3.9 VP)** | **57.4% (+1.7 VP)** | 52.7% (+0.3 VP) | 56.8% (+1.2 VP) |
| 5 (20%) | 16.2% (-9.2 VP) | 21.7% (-6.9 VP) | **23.3% (-6.0 VP)** | **42.1% (-2.4 VP)** | 38.4% (-3.3 VP) | 40.3% (-2.6 VP) |

Head to head against `p345-1` on seeds from 3,200,000:

| Players (parity) | `all-2`, all boards | `all-3`, all boards | `all-3`, Tharsis |
| --- | --- | --- | --- |
| 2 (50%) | 84.5% (+27.7 VP) | **88.5% (+30.6 VP)** | 63.2% (+9.0 VP) |
| 3 (33%) | 67.0% (+8.3 VP) | **69.3% (+10.8 VP)** | 43.3% (-2.5 VP) |
| 4 (25%) | 45.4% (-0.6 VP) | **50.6% (+0.7 VP)** | 28.8% (-6.2 VP) |
| 5 (20%) | 37.7% (-3.2 VP) | **39.8% (-2.4 VP)** | 26.0% (-6.2 VP) |

The same evaluation of `p345-1` on all boards came out up to 0.7 points apart in two runs, so
evaluations are not exactly repeatable; on Tharsis alone it repeated exactly.

`all-3` beats `p345-1` head to head at every size, on all boards and on Tharsis, and wins more
against the heuristics everywhere except Tharsis at four and five players, where it is 0.6 and 1.8
points behind. It replaced `p345-1` as `models/current` (copied to `models/all-3`). Its margin over
the best heuristic is still negative at three to five players on all boards.

### Venus, Colonies, Turmoil and Promos

An expansion in `--expansions` that ends in `?` is on in about half the games, as each game's seed
decides, independently of the board. `mix-1` fine-tuned `all-3` for 10 iterations with Corporate
Era, Prelude and Prelude 2 in every game and Venus Next, Colonies, Turmoil and Promos each in about
half, so the games cover all 16 combinations, on `all-3`'s boards. It took about seven hours on an
M5, as these games run longer:

```bash
uv run python -m tmbot.rl --init models/all-3 --out runs/mix-1 --iterations 10 --workers 20 \
    --eval-games 60 --lam 0.8 --normalize --beta 1.0 --league --seed 220000000 \
    --expansions "corpera,prelude,prelude2,venus?,colonies?,turmoil?,promo?" --players 2,3,4,5 --draft \
    --boards "tharsis,hellas,tharsis,elysium,tharsis,utopia planitia,vastitas borealis nova,tharsis,terra cimmeria nova,amazonis planitia,tharsis,arabia terra,vastitas borealis,tharsis,amazonis p.,t. cimmeria,Hollandia"
```

Against the heuristics, 200 seeds per size from 3,000,000, the 12 boards in turn, with the draft.
"Mixed" is the training mix; "`all-3`'s" is Corporate Era, Prelude and Prelude 2:

| Players (parity) | `all-3`, mixed | `mix-1`, mixed | `all-3`, `all-3`'s | `mix-1`, `all-3`'s |
| --- | --- | --- | --- | --- |
| 2 (50%) | 50.7% (+1.5 VP) | **58.3% (+9.0 VP)** | 65.7% (+9.6 VP) | **67.5% (+11.0 VP)** |
| 3 (33%) | 28.6% (-9.6 VP) | **35.8% (-6.6 VP)** | 47.2% (-0.8 VP) | **51.5% (+0.2 VP)** |
| 4 (25%) | 19.5% (-10.9 VP) | **27.8% (-8.0 VP)** | 34.4% (-4.0 VP) | **37.6% (-3.4 VP)** |
| 5 (20%) | 13.5% (-12.1 VP) | **16.8% (-10.6 VP)** | 23.2% (-6.0 VP) | **27.8% (-5.5 VP)** |

`mix-1` head to head against `all-3`, seeds from 3,200,000:

| Players (parity) | Mixed | `all-3`'s |
| --- | --- | --- |
| 2 (50%) | 61.5% (+15.7 VP) | 55.2% (+3.9 VP) |
| 3 (33%) | 45.7% (-2.4 VP) | 37.2% (-5.6 VP) |
| 4 (25%) | 36.4% (-6.8 VP) | 27.6% (-7.1 VP) |
| 5 (20%) | 28.0% (-8.9 VP) | 23.7% (-7.8 VP) |

The extra expansions cost `all-3` 15 points of win rate at two players. `mix-1` wins more than
`all-3` against the heuristics at every size on both tables, and beats it head to head above parity
at every size on both. On `all-3`'s table its lead over parity is 1.7 to 2.9 standard errors,
counting games as independent, which the two seatings of a seed are not.
`all-3`'s own numbers repeat the table above within 0.5 points. `mix-1` (`runs/mix-1/iter-10`)
replaced `all-3` as `models/current` and in the Docker image.

## PyTorch and ONNX

The MLX code is the reference. A PyTorch model and trainer read and write the same model
directories (`model.safetensors`, `config.json`, `cards.json`), so a model trained by either plays,
serves and self-plays with the other. They need the `torch` extra, which the Docker image leaves out:

```bash
uv sync --extra torch
uv run python -m tmbot.torch_train data/shards --out models/imitation-torch --epochs 4
uv run python -m tmbot.rl --init models/all-3 --out runs/torch-1 --backend torch --iterations 6 --games 3000
uv run python -m tmbot.export_onnx models/all-3
```

- `tmbot.torch_train` takes the options of `tmbot.train`, plus `--device` (default: CUDA, then MPS,
  then the CPU).
- `tmbot.rl --backend torch` fine-tunes with PyTorch. Self-play and evaluation still run the model
  with MLX, on the CPU under Linux.
- `tmbot.export_onnx` writes `model.onnx` (5.1 MB, opset 20) into the model directory. Its inputs
  are the encoders' arrays with a `batch` axis, `choices` as the second axis of `choice_*` and
  `choice_mask`, and integer ids as int32. Its outputs are `logits` `[batch, choices]` and `value`
  `[batch, 2]` (win logit, VP margin / 20).
- `src/server/bots/Encoder.ts` ports the encoders to TypeScript: `encodeDecision` turns a decision
  into those inputs, named as in the graph, for onnxruntime in Node. On 13,048 decisions from
  harness games (two to five players, nine boards, every expansion, with and without the draft)
  every input equals the Python encoding exactly. `tests/test_encode_ts.py` repeats the check on
  two games.

Checked on `all-3`, over 2,048 decisions of its last self-play iteration:

| Compared with MLX on the CPU | Largest logit difference | Largest value difference | Same top choice |
| --- | --- | --- | --- |
| PyTorch | 7.6e-6 | 1.4e-5 | 2,048 of 2,048 |
| ONNX in onnxruntime | 3.1e-5 | 2.0e-5 | 2,048 of 2,048 |

MLX on the GPU differs from both by up to 0.16 in logits, since it multiplies float32 matrices at
lower precision; it still picks the same choice in all 2,048. The model service runs on the CPU.

One epoch fine-tuning `all-3` on those 280,000 decisions (learning rate 1e-4, AWR β 1.0,
normalized advantages), one run each on an M5:

| Backend | Wall time | Held-out agreement | Win prediction |
| --- | --- | --- | --- |
| MLX, GPU | 83 s | 88.6% | 75.4% |
| PyTorch, MPS | 62 s | 88.8% | 75.6% |

The runs are not step-for-step identical: PyTorch's AdamW corrects the moments' startup bias and
MLX's does not by default. PyTorch counts 1.19M parameters; MLX's 1.32M counts the card encoder
twice, as the state and choice encoders share it.

## Play against it

The game server can run a model itself, given a model directory that holds `model.onnx` (from
`tmbot.export_onnx`; `models/mix-1` has one). Port 8080 may be taken (for instance by a Docker
container), so this uses 8090 and serves the built client (`npm run build:client` once first):

```bash
PORT=8090 TMBOT_MODEL=ml/models/mix-1 npx tsx src/server/server.ts
```

It needs no Python: it encodes decisions in TypeScript and runs the model with `onnxruntime-web`,
an optional npm dependency that `npm ci` installs. The model loads in about 150 ms and answers in
under a millisecond per decision on an M5. Over 8,826 harness decisions it picked the same choice
as MLX in 8,823; in the other 3 the top two choices scored within 2e-6 of each other. A two-bot
game on Amazonis Planitia with it played 18 generations to the end in a few seconds.

Or serve the model from Python:

1. Serve a model (listens on 127.0.0.1 only):

   ```bash
   cd ml && uv run python -m tmbot.serve models/exp-1 --port 8765
   ```

2. Start the game server with `TMBOT_URL` pointing at it. Port 8080 may be taken (for instance
   by a Docker container), so this uses 8090 and serves the built client (`npm run build:client`
   once first):

   ```bash
   PORT=8090 TMBOT_URL=http://127.0.0.1:8765 npx tsx src/server/server.ts
   ```

3. Create a game at http://localhost:8090/new-game, with **Add bot** once for each bot (it seats
   "tmbot 1", "tmbot 2", ...; **Remove bot** takes the last one away) or by naming seats `tmbot`
   (any name starting with "tmbot" works). Each bot seat plays itself and sees only what its seat
   may see: its own hand and the public board. The buttons show only when the server plays bots,
   which it says at `api/tmbot` (`{"enabled": true}`).

To hand a seat of a game that already exists to the bot, use that seat's player link:

```bash
cd ml && uv run python -m tmbot.seat "http://localhost:8080/player?id=p1234abcd"
```

or open `http://localhost:8080/api/tmbot?id=p1234abcd` in a browser. Add `--release` (or
`&release=true`) to give the seat back. Assignments are saved in `db/tmbot-seats.json`, so they
survive restarts (in Docker, that file is in the `tm-db` volume).

`src/server/bots/BotDriver.ts` drives bot seats inside the game server: after a player's input,
after game creation, and on the clients' regular polls (which also resumes bots after a
restart). Each decision goes to the model: in process when `TMBOT_MODEL` names a directory with
`model.onnx`, or else to the model service at `TMBOT_URL`. If the model cannot answer, the
built-in heuristic decides instead, so a bot seat never blocks the game. Without either variable
nothing changes. `TMBOT_DELAY_MS` adds a pause between bot moves.

### With Docker

The container reaches a model served on the Mac through `host.docker.internal`. Set the URL in a
compose override (for instance the git-excluded `docker-compose.override.yml`):

```yaml
services:
  terraforming-mars:
    environment:
      TMBOT_URL: http://host.docker.internal:8765
```

then rebuild with `docker compose up -d --build`. Game data stays in the `tm-db` volume. The model
service itself runs on the Mac (step 1 above), not in the container; while it is down, bot seats
play with the heuristic.

`ml/Dockerfile` instead builds one image with the game server and `models/mix-1` (its
`model.onnx` and `cards.json`). `mix-1` and `all-3` are the only models tracked in git. The game
server runs the model itself, so the image has no Python:

```bash
docker build -f ml/Dockerfile -t tmbot .
docker run -d -p 127.0.0.1:8080:8080 -v tmbot-db:/usr/src/app/db tmbot
```

`TMBOT_MODEL` names the model directory inside the container, e.g. a mounted
`-v $PWD/ml/models/p345-1:/model -e TMBOT_MODEL=/model`. The directory needs a `model.onnx`
(`tmbot.export_onnx`); without one the server logs a warning and, unless `TMBOT_URL` names a
model service, bot seats stay off.

### Start the model service at login (macOS)

A launchd user agent, `~/Library/LaunchAgents/local.tmbot.serve.plist`, can run
`uv run --directory <repo>/ml python -m tmbot.serve models/current --port 8765` at login and
restart it if it stops, logging to `~/Library/Logs/tmbot-serve.log`. `models/current` is a
link to the model to serve (git-ignored, like all of `models/`).

```bash
launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/local.tmbot.serve.plist   # start now and at login
launchctl kickstart -k gui/$(id -u)/local.tmbot.serve                             # restart, e.g. after relinking
ln -sfn exp-2 ml/models/current                                                    # switch model, then restart
launchctl bootout gui/$(id -u)/local.tmbot.serve                                  # stop; delete the plist to remove
```

The model is strongest where it was trained. `mix-1` trained at two to five drafted players with
Corporate Era, Prelude and Prelude 2, and Venus Next, Colonies, Turmoil and Promos in about half the
games each, on all 12 boards.

## Record people's games

To learn from a strong player rather than from self-play, the game server can record the
decisions people make, in the same JSON lines as the harness's `--log`. Only players who share
are recorded, each under their own contributor id; see "Sharing" below. Lines go to
`TMBOT_RECORD`, or `db/human-decisions.jsonl` when it is unset. The image from `ml/Dockerfile`
sets it to `/usr/src/app/db/human-decisions.jsonl` on the `tmbot-db` volume.

Each answer a person sends becomes the decisions a bot seat would have been asked for the same
input (`src/server/harness/Replay.ts`): the same prompt, choices and observation, with the index
of the choice that leads to the person's answer. Inputs answered one part at a time, such as
buying ten initial cards or selling several patents, become one decision per card. Bot seats,
optional inputs and answers the game rejects are not recorded. An answer that no sequence of
choices builds becomes a `skip` line instead: an amount `expand` does not offer, or a payment
mix neither of its two payment strategies builds. A `result` line follows each game's last move,
and the server log then says how many decisions and skips the game gave.

```bash
docker cp $(docker ps -qf ancestor=tmbot):/usr/src/app/db/human-decisions.jsonl data/human/
jq -r 'select(.type == "skip") | "\(.inputType) \(.reason)"' data/human/human-decisions.jsonl | sort | uniq -c
uv run python -m tmbot.dataset data/human/human-decisions.jsonl --out data/human-shards
uv run python -m tmbot.train data/human-shards --init models/mix-1 --out models/human-1 --epochs 2
```

The dataset keeps only finished games, as for harness logs. Every recorded decision is a
person's, and their outcome (`won`, `margin`) trains the value head too. The engine's card
table matches the one `mix-1` was trained with, so `--init models/mix-1` loads. A few games
give a few hundred decisions each, far fewer than self-play, so fine-tuning will want a lower
`--lr` or a mix with self-play shards; that choice waits for enough recorded games.

In a two-player test against `mix-1` through the web client (draft, Corporate Era, Prelude,
Prelude 2), 50 decisions over three generations, including initial cards, the draft, card plays
paid with steel and titanium, an ocean, card actions and patents sold one at a time, all
matched a choice: no skips. Games with the undo option record a move even when it is undone.

### Train AI games

On a server with a model, the start screen offers **Train AI** beside New game. It opens the
create-game form with Train AI ticked and a bot seated; players, expansions and board are chosen as
usual, and the box can also be ticked from New game. In a Train AI game, each input a person
answers shows the bot's suggested answer above it, with a "Play it" button and a "Why?" box. A
suggested tile is highlighted on the board. The person either plays the suggestion or answers as
usual; whatever they type in the box goes with their answer. Each recorded decision then also holds `advice`:
`suggested`, the index the bot picked in that same decision (absent when its answer never asked
it), `followed`, true when the person sent the suggested answer, and `reason`, the text typed.
`tmbot.dataset` ignores these fields; they are there to study where and why the person disagrees.

```bash
jq -c 'select(.advice.followed == false) | {prompt: .decision.prompt, choice: .decision.choices[.choice].label, bot: .decision.choices[.advice.suggested].label, reason: .advice.reason}' \
  data/human/human-decisions.jsonl
```

### Sharing

Each player decides for themselves. On a server with a model, the player page shows a notice:
what is recorded (the game as they see it, the move they chose, the move the bot would have
picked), that the host may publish it, and that stopping later keeps their rows out of every
later release but cannot change models already trained on them or copies others downloaded. The
choice is remembered by the browser for every game on that server, and can be changed at any
time from the same place.

- **Default.** The host sets what applies before a player chooses: `TMBOT_SHARE=on` shares,
  anything else does not. Train AI games share by default. Under GDPR a default of sharing is not
  consent (consent needs a clear act), so a host who turns it on relies on another legal basis;
  off is the safe default. This is not legal advice.
- **Contributor id.** The browser makes a random id (`c` and 24 hex digits) only once the player
  shares, or the default is to share, keeps it in `localStorage` (so one id per server), and
  shows it so the player can save it. Choices and ids are kept in `TMBOT_CONSENT_FILE`
  (default `db/tmbot-consent.json`).
- **Stopping.** A player who stops sharing withdraws their id for good: it stays in the consent
  file's `withdrawn` list and its rows are never exported. Sharing again starts a new id.
- **Shadowing.** For a player who shares, the bot works out in the background, unseen, what it
  would have answered, so each recorded decision carries `advice.suggested` and
  `advice.followed` without the Train AI panel.

To export what may be published:

```bash
npx tsx src/server/bots/exportRecords.ts --out export.jsonl
```

It keeps the rows of contributors who share and have not withdrawn, and the results of their
games; replaces game ids with random ids; and sets each row's `contributor` to
`PREFIX-SUFFIX`: the player's contributor id and a random id for their seat in that game. All of
one contributor's rows match `PREFIX-*`. Seat links (player ids) never appear in the records.

