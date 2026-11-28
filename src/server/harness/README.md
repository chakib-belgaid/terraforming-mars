# Self-play harness

Plays full games in memory with the real engine (no HTTP, no database), for bots,
training data and self-play. A 2-player base game with random players takes about
20 ms.

## Run it

```bash
npx tsx src/server/harness/cli.ts --games 100 --seed 1
npx tsx src/server/harness/cli.ts --games 200 --seats heuristic,random    # baseline bot vs random
npx tsx src/server/harness/cli.ts --games 10 --expansions corpera,prelude,venus --log games.jsonl
(cd ml && uv run python -m tmbot.harness)        # Python drives seat 0, random plays seat 1
```

`--help` lists the options. The same seed and policies replay the same game.

## How decisions work

The engine asks a player for a `PlayerInput` tree (`OrOptions`, `SelectCard`, `SelectPayment`, ...).
`Choices.ts` turns it into a flat list of legal choices, each with a readable `label` and the
exact `response` the engine accepts:

- `OrOptions` are flattened, so a turn offers "Play project card > Comet [megacredits:21]",
  "Standard projects > Aquifer:SP [megacredits:18]", "Pass for this generation" side by side.
- Card plays and payments come with up to two payments: resources first, or M€ first.
- Inputs too large to list (keeping 10 starting cards, big `AndOptions`) become a sequence
  of smaller decisions, such as "add card X" until "done". The policy sees each step.
- Decisions with one legal choice are taken without asking the policy.

If the engine still rejects a response, the runner records it in `GameResult.rejections`,
stops offering that response, and asks again. Rejections point at enumeration gaps.

## Policies

- `random` and `first`: reference points.
- `heuristic` ([HeuristicPolicy.ts](HeuristicPolicy.ts)): scores every choice in M€ and picks the best.
  Production pays once per remaining generation, TR is a victory point plus income, and
  victory points grow dearer as the game ends. Cards are valued from their declarative
  `behavior`; cards without one are assumed fairly priced. `heuristic:N` adds up to N M€ of
  random jitter per choice, for varied self-play data.

Measured on 2-player base + Corporate Era: the heuristic beats random in 200 of 200 games from
either seat, and heuristic mirror games last 13.4 generations at about 87 VP per player,
close to human games. It is a baseline, not a strong player.

## Stdio protocol

With a `stdio` seat, the harness writes one JSON object per line to stdout:

- `{"type": "decision", "seat": 0, "decision": {...}}`, answered with `{"choice": n}` on stdin
- `{"type": "result", "result": {...}}` when a game ends
- `{"type": "done"}` after the last game

`decision.observation` is set with `--observe`: a compact `Observation` (about 4 KB) holding only
what the deciding player may know. `--observe-full` gives the web client's full view instead.

`exportCards.ts` writes a static feature record for every card. The Python package in
[ml/](../../../ml) turns logs and card records into training arrays.

## Known gaps

- Random self-play with fan expansions hits rare engine dead ends (about 1 game in 400),
  such as a space selection with no spaces. Those games are abandoned with the reason in
  `abandonReason`. Official expansions finished 300 of 300 games in testing.
- `SelectAmount` ranges wider than 11 values are sampled evenly, keeping both ends.
- Reds costs are reserved for project cards, not yet for standard projects.
