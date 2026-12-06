# Heuristic features for tmbot

Status: proposal. Nothing here is built yet.

## Why

The bitter lesson favours general methods that scale with compute and data. tmbot has neither at
the scale where that holds: a strong player gives about 330 decisions per game, and self-play has
a blind spot it cannot leave by itself. So the proposal adds what the player knows as *inputs the
network may use or ignore*. Hard rules are out: coding the player's strategy into the heuristic, as
the decision maker, lost to `mix-1` in 81–90% of games.

## Evidence from the first Train AI game

One recorded game (2 players, Amazonis, draft, Corporate Era, Prelude, Prelude 2; human 193 VP,
`mix-1` 179 VP, 16 generations). In the 158 turns where a card action was available:

| | Took a card action | Played a project card | Converted plants |
| --- | --- | --- | --- |
| Human | 78 | 58 | 4 |
| `mix-1` suggestion | 11 | 101 | 24 |

`mix-1` never suggested Security Fleet (available 18 times, used 15), Electro Catapult (23, used 9)
or Business Network (76, used 11). Its card actions were mostly Space Mirrors. The player's
reasons name rules the model cannot see well today: use VP actions every generation so spare
resources are not wasted; place greenery where it touches few opponents; cluster your own
cities; block an opponent's greenery spots with a city when they terraform faster.

## What the model sees today

- **Cards** (`exportCards.ts` → `cards.py`): cost, type, tags, fixed VP, how VP vary
  (`resources`, `tags`, ...), resource type, requirements, production, stock, TR and global
  parameters raised, tiles placed, cards drawn. **Nothing about a card's action**: not whether it
  has one, what it spends or what it gives.
- **Choices** (`encode.py`, `ChoiceEncoder`): the move kind, up to 4 card ids, a space index,
  payment, amounts, a targeted player, and for a space its type, bonuses and neighbour counts:
  ocean, greenery, city, other tile, mine, opponents', empty land.
- **State**: generation, global parameters, phase, each player's TR, VP, stock, production, tags,
  tableau with resource counts, the board's tiles and owners, milestones and awards.

The gaps that matter for the rules above:

1. A "perform action" choice names the card, but the card's row says nothing about the action.
2. Neighbour counts do not say *whose* city or greenery a neighbour is, so "this greenery gives the
   opponent a point" or "this city scores my greeneries" cannot be read from one row.
3. Nothing describes the ring two spaces out, where cluster and blocking plans live.
4. Nothing estimates how many generations are left, which sets what an every-generation action is
   worth. The board is not named either.

## Proposed features

Each feature is computed from facts the engine already knows, and is optional input.

### A. Card actions (card table, static)

Exported per card from its declarative `action` behaviour where it has one, otherwise flagged:

- has an action; action is declarative (its effects below are known) or imperative (unknown);
- units the action spends (M€, steel, titanium, plants, energy, heat), and resources taken from a card;
- what it gives: units, resources added to a card (this card or another), TR, cards drawn,
  global parameter steps;
- VP per use, when the action adds resources to a card whose VP count them (Security Fleet,
  Ants, Birds, Physics Complex).

### B. Card actions (per choice, dynamic)

For a "perform action" choice:

- resources on the card now, and VP they are worth now;
- uses the player can still afford this generation (stock ÷ cost of one use);
- VP per use × estimated generations left (the worth of keeping the habit).

### C. Spaces (per choice, extends `SpaceFacts`)

- neighbour cities and greeneries split by owner: mine, opponents';
- for a greenery: VP it gives each side now (own city neighbours, opponent city neighbours);
- for a city: VP it scores now from neighbouring greeneries of anyone;
- second ring: empty land, my tiles, opponents' tiles two spaces out;
- empty land next to an opponent's city that this placement would take or block.

### D. Game (state)

- estimated generations left: steps of temperature, oxygen and oceans remaining, divided by the
  steps raised per generation so far;
- the board, as a hashed id like milestones and awards use.

## Seeding self-play

Self-play rarely shows an action card paying off, because its bots rarely keep one. Alongside the
features, a heuristic seat that values action cards (by the features in A) joins the opponents in
`tmbot.rl`, so the model meets games where those cards are played and used. Recorded human games
go into the same training data.

## Costs and risks

- **Two encoders.** `ml/tmbot/encode.py` trains; `src/server/bots/Encoder.ts` runs the ONNX model in
  the server. Every feature must be added to both, and their outputs compared on recorded decisions.
- **Model shape.** New inputs change the first layers' width, so `mix-1`'s weights do not load as
  they are. Widen those layers with zero weights for the new inputs: the widened model plays exactly
  like `mix-1` until training moves the new weights.
- **Leakage of the opponent's hand.** None of the features above use hidden information.

## How to test

Each group (A+B, C, D) is a separate change, trained from widened `mix-1` with the same data and
seed as a control without it:

1. Imitation on held-out human decisions: top-1 agreement overall, on card-action turns and on
   tile placements. The first game gives a baseline: 34% overall, 22% on action turns.
2. Strength: games against `mix-1` in the harness at 2 and 3 players, on Tharsis and Amazonis,
   from both seats (`tmbot.play`).
3. Behaviour: share of turns spent on card actions, and action cards in the final tableau,
   against the human figures above.

A group stays only if it helps 1 or 3 without hurting 2.

## Order

1. A + B (card actions): the clearest gap, with the most evidence.
2. Seeding self-play with the action-card heuristic.
3. C (spaces), once a few more Train AI games add tile placements (19 in the first game).
4. D (game), small, and useful to A + B's worth estimate.
