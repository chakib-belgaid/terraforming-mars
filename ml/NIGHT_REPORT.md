# Overnight training report (2026-11-28 → 29)

Ran 23:34-08:10 on the M5, all local on branch `harness/self-play`; nothing is pushed.

## Summary

The best model is now **`ml/models/exp-1`**: per-move (GAE) credit, λ 0.8, league self-play,
finished with 9 rounds of games that include Prelude, Venus, Colonies and Turmoil.
On 1,000 fresh games each:

| Model | vs heuristic, base game | vs heuristic, with expansions |
| --- | --- | --- |
| `gae-1` (start of the night) | 61.4%, +5.5 VP | |
| `gae-2` | 67.4%, +8.3 | 50.5%, -0.1 (200 games) |
| `base-3` | 74.2%, +13.8 | 55.7%, +5.3 |
| **`exp-1`** | **79.3%, +17.0** | **65.7%, +12.4** |

Head to head, `exp-1` beats `base-3` 54.9% (+3.7 VP) in the base game and 65.3% (+16.7 VP)
with expansions; `base-3` beats `gae-2` (where the night's training began) 73.0% (+12.9 VP).

What the night showed:

1. **League self-play** (playing recent checkpoints too) kept improving where the heuristic
   alone had become too weak a yardstick.
2. **Shorter credit horizons help:** λ 0.6-0.8 beat 0.95 and 0.99 by about 4 points head to
   head after 3 rounds each. Switching to λ 0.8 gave the largest gains of the night.
3. **Model size is not the bottleneck:** a 256-dim model (about 3x the parameters) trained on
   the same data did no better than the 128-dim one.
4. **Expansions need their own training, and it does not cost base-game skill:** the
   expansion run lifted expansion play by 10 points and base-game play by 5.

Caveats: all opponents are the heuristic and earlier models, so absolute strength against
people or LLMs is unknown. Only 2-player games were played. Moon, Pathfinders, Underworld, Ares
and CEOs were never trained on. Per-round numbers (200 games) carry about ±3.5 points of noise;
every headline number above is from 1,000 games.

Disk: `ml/runs/` holds 3.7 GB of checkpoints and shards (137 GB free). Everything except
`ml/models/` can be deleted once you have picked what to keep.

Still running at 09:00: 2 more expansion rounds from `exp-1` (`runs/exp-2`, log
`ml/data/rl-exp-2.log`, finishing about 09:05). They are unconfirmed; `exp-1` is the model to use.
It uses all CPU cores while running; stop it with `pkill -f tmbot.rl` if you need the machine.

## Where things stood at the start

| Model | Wins vs heuristic (1,000 fresh games) | VP margin |
| --- | --- | --- |
| imitation v2 | 23.5% | -14.9 |
| `awr-2` (whole-game credit, plateau) | 45.8% | -1.7 |
| `gae-1` (per-move GAE credit, λ 0.95) | 61.4% | +5.5 |

"Fresh games" are always seeds 3,000,000-3,000,499, each played from both seats. Per-round
numbers in the logs use 100 seeds (200 games) and carry about ±3.5 points of noise.

## Plan

1. League run: 6 GAE rounds from `gae-1`, with recent checkpoints as extra opponents.
2. λ sweep: compare λ 0.8 and 0.99 with 0.95.
3. Larger model (256-dim) trained on accumulated self-play data, then GAE rounds.
4. Generalization: the base-game model in games with expansions.
5. Keep training the best configuration until morning; confirm and summarize.

## Results

### League run (`runs/gae-2`, done 00:30)

6 GAE rounds from `gae-1` (λ 0.95, normalized, β 1). Self-play opponents: itself, the heuristic,
and the run's most recent earlier checkpoints. Each round is also scored head to head against
`gae-1`.

| Round | vs heuristic (200 games) | VP | vs `gae-1` (200 games) | VP |
| --- | --- | --- | --- | --- |
| 0 | 60.0% | +5.2 | | |
| 1 | 57.0% | +4.8 | 52.5% | +0.8 |
| 2 | 59.8% | +6.3 | 53.0% | +1.7 |
| 3 | 63.0% | +6.7 | 55.5% | +2.3 |
| 4 | 63.0% | +7.3 | 52.5% | +2.2 |
| 5 | 62.0% | +7.4 | 59.5% | +4.9 |
| 6 | 61.8% | +7.4 | 62.0% | +6.1 |

Confirmed on 1,000 fresh games, round 6 (`models/gae-2`):

| Opponent | Win rate | VP margin |
| --- | --- | --- |
| heuristic | **67.4%** | +8.3 |
| `gae-1` | **61.6%** | +6.5 |

The heuristic win rate flattens around 62-67% while head to head against the previous model
keeps rising: the heuristic is becoming too weak to measure progress, so later experiments are
judged head to head.

### Model size (done 02:05)

Two models trained from scratch on the same data, the last two league rounds' self-play
(1.1M decisions, normalized AWR, 3 epochs), then played against `gae-2` on 500 fresh games:

| Model | Parameters | Held-out agreement | vs `gae-2` | VP |
| --- | --- | --- | --- | --- |
| 128-dim (current size) | 1.3M | 73.7% | 47.7% | -0.5 |
| 256-dim, hidden 512 | about 4M | 73.9% | 49.2% | -0.8 |

The difference is within noise (about ±2.2 points over 500 games): at this data scale, model
size is not the bottleneck. Both recover `gae-2`'s strength from just two rounds of its data.
The rest of the night stays at 128-dim, which trains about 3x faster.

### Expansions, untrained (done 02:05)

`gae-2` was trained only on the base game with Corporate Era. In games that add Prelude, Venus,
Colonies and Turmoil, it plays the heuristic to a draw: **50.5%, -0.1 VP** over 200 games
(against 67.4% in the base game). Skills partly transfer; the expansions need training of their
own, which is planned for the second half of the night.

### λ sweep (done 03:20)

Three league runs from `gae-2`, 3 rounds each, identical except λ and the seed range.

| λ | Round 3 vs heuristic (200) | Round 3 vs `gae-2` (200) | Round 3 vs `gae-2`, 1,000 fresh games |
| --- | --- | --- | --- |
| 0.8 | 66.5%, +9.0 | 61.0%, +5.5 | **57.8%, +4.9** |
| 0.95 | 69.0%, +9.6 | 57.5%, +3.1 | 54.2%, +2.3 |
| 0.6 | 68.5%, +10.5 | 60.0%, +5.2 | **58.6%, +5.3** |
| 0.99 | 66.5%, +8.2 | 56.5%, +2.8 | 53.4%, +1.7 |

λ 0.6 and λ 0.8 tie when played directly (48.6% for 0.6, -0.1 VP, 999 games), and both beat
0.95 and 0.99. Crediting a move mostly with the value change over the next few decisions
learns faster than crediting it with the distant result. λ 0.8 is used from here on.

### Base game, λ 0.8 (`runs/base-3`, done 04:15)

6 league rounds from the λ 0.8 arm's round 3, λ 0.8, otherwise as before.

| Round | vs heuristic (200) | VP | vs start (200) | VP |
| --- | --- | --- | --- | --- |
| 0 | 66.5% | +9.0 | | |
| 1 | 69.5% | +9.5 | 53.0% | +0.8 |
| 2 | 69.5% | +10.1 | 56.5% | +2.8 |
| 3 | 72.0% | +11.6 | 57.8% | +5.0 |
| 4 | 77.0% | +12.3 | 63.0% | +6.3 |
| 5 | 76.0% | +12.6 | 65.0% | +7.4 |
| 6 | 77.0% | +12.7 | 63.5% | +7.6 |

Confirmed on 1,000 fresh games, round 6 (`models/base-3`):

| Opponent | Win rate | VP margin |
| --- | --- | --- |
| heuristic | **74.2%** | +13.8 |
| `gae-2` (tonight's starting model) | **73.0%** | +12.9 |

### Expansions (`runs/exp-1`, done 07:56)

9 league rounds from `base-3`, λ 0.8, every self-play and evaluation game with Prelude, Venus,
Colonies and Turmoil. Rounds took about 23 minutes (longer games). Stopped after round 9 to
leave time for confirmation.

| Round | vs heuristic, expansions (200) | VP | vs start, expansions (200) | VP |
| --- | --- | --- | --- | --- |
| 0 | 54.0% | +5.0 | | |
| 1 | 55.5% | +5.3 | 47.5% | +0.9 |
| 2 | 63.0% | +10.1 | 51.5% | +3.5 |
| 3 | 63.5% | +10.6 | 54.0% | +7.3 |
| 4 | 62.0% | +8.7 | 54.5% | +7.7 |
| 5 | 66.5% | +10.5 | 58.0% | +11.5 |
| 6 | 65.0% | +10.5 | 61.5% | +10.4 |
| 7 | 67.5% | +11.9 | 62.5% | +12.0 |
| 8 | 68.5% | +13.6 | 64.0% | +12.5 |
| 9 | 62.5% | +10.8 | 62.0% | +12.4 |

Confirmed on 1,000 fresh games, round 9 (`models/exp-1`):

| Opponent | Base game | With expansions |
| --- | --- | --- |
| heuristic | **79.3%, +17.0** | **65.7%, +12.4** |
| `base-3` | 54.9%, +3.7 | 65.3%, +16.7 |
| (for reference: `base-3` vs heuristic) | 74.2%, +13.8 | 55.7%, +5.3 |

## Reproduce the best model

From `models/awr-2` (the end of the earlier whole-game-credit runs):

```bash
cd ml
uv run python -m tmbot.rl --init models/awr-2 --out runs/gae-1 --iterations 6 --lam 0.95 --normalize --beta 1.0 --seed 30000000
uv run python -m tmbot.rl --init runs/gae-1/iter-06 --out runs/gae-2 --iterations 6 --lam 0.95 --normalize --beta 1.0 --league --seed 40000000
uv run python -m tmbot.rl --init runs/gae-2/iter-06 --out runs/lam-0.8 --iterations 3 --lam 0.8 --normalize --beta 1.0 --league --seed 50000000
uv run python -m tmbot.rl --init runs/lam-0.8/iter-03 --out runs/base-3 --iterations 6 --lam 0.8 --normalize --beta 1.0 --league --seed 90000000
uv run python -m tmbot.rl --init runs/base-3/iter-06 --out runs/exp-1 --iterations 9 --lam 0.8 --normalize --beta 1.0 --league --seed 100000000 --expansions corpera,prelude,venus,colonies,turmoil
```

Add `--games 3000` to each (the default is 1,800); everything else above is either shown or the
default (`--workers 9 --epochs 2 --lr 1e-4 --eval-games 100`). Each round takes 10-12 minutes,
or about 23 with expansions. Logs are in `ml/data/rl-*.log`.
