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

Most disagreements are in the action menu ("Take your first/next action": 65-68% agreement,
63% of decisions). Choices that target a player carry no player identity, so those decisions
are at chance, and spaces carry no bonus or adjacency information.
