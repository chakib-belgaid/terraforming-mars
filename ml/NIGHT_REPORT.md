# Overnight training report (2026-11-28 → 29)

Started 23:34. Everything runs locally on branch `harness/self-play`; nothing is pushed.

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

### 1. League run (`runs/gae-2`, done 01:00)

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
