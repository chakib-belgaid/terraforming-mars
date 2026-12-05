import {Phase} from '@/common/Phase';
import {Game} from '@/server/Game';
import {IGame} from '@/server/IGame';
import {IPlayer} from '@/server/IPlayer';
import {PlayerInput} from '@/server/PlayerInput';
import {OrOptions} from '@/server/inputs/OrOptions';
import {expand, titleText} from '@/server/harness/Choices';
import {resetTableauCardState} from '@/server/harness/GameRunner';
import {describeSpaces, observe} from '@/server/harness/Observation';
import {DecisionContext} from '@/server/harness/Policy';
import {BotDecision, IModel, compositeValue} from './Model';

/** Settings for selective 1-ply or 2-action same-turn value-head lookahead. */
export type LookaheadConfig = {
  /** Maximum top policy candidates to simulate on ply 1. */
  topK: number;
  /** Skip lookahead when the top policy choice already has probability >= this threshold. */
  maxTopProb: number;
  /** Only simulate candidates with policy probability >= this threshold. */
  minCandidateProb: number;
  /** Multiplier on `(V(s') - V(s))` added to `log(p_i)`. */
  valueWeight: number;
  /** Search depth within the player's own turn: 1 for 1-ply, 2 for 2-action same-turn combos. */
  depth?: number;
  /** Maximum follow-up actions to simulate on ply 2 when depth >= 2. */
  secondPlyTopK?: number;
};

export const DEFAULT_LOOKAHEAD: LookaheadConfig = {
  topK: 4,
  maxTopProb: 0.90,
  minCandidateProb: 0.04,
  valueWeight: 1.5,
  depth: 2,
  secondPlyTopK: 3,
};

/** Parses `TMBOT_LOOKAHEAD` into a `LookaheadConfig`, or undefined when disabled. */
export function lookaheadFromEnvironment(
  env: Readonly<Record<string, string | undefined>> = process.env,
): LookaheadConfig | undefined {
  const raw = env.TMBOT_LOOKAHEAD?.trim().toLowerCase();
  if (raw === undefined || raw === '' || raw === '0' || raw === 'false' || raw === 'off') {
    return undefined;
  }
  if (raw === '1' || raw === 'true' || raw === 'on' || raw === '2ply') {
    return {...DEFAULT_LOOKAHEAD};
  }
  if (raw === '1ply') {
    return {...DEFAULT_LOOKAHEAD, depth: 1};
  }
  const n = Number(raw);
  if (Number.isInteger(n) && n >= 2) {
    return {...DEFAULT_LOOKAHEAD, topK: n};
  }
  return undefined;
}

function softmax(logits: Float32Array, length: number): Float64Array {
  let max = -Infinity;
  for (let i = 0; i < length; i++) {
    if (logits[i] > max) {
      max = logits[i];
    }
  }
  const probs = new Float64Array(length);
  let sum = 0;
  for (let i = 0; i < length; i++) {
    const e = Math.exp(logits[i] - max);
    probs[i] = e;
    sum += e;
  }
  for (let i = 0; i < length; i++) {
    probs[i] /= sum;
  }
  return probs;
}

function sigmoid(x: number): number {
  const clamped = Math.max(-30, Math.min(30, x));
  return 1 / (1 + Math.exp(-clamped));
}

function terminalCompositeReward(game: IGame, player: IPlayer): number {
  const standings = game.players.map((p) => ({
    player: p,
    vp: p.getVictoryPoints().total,
    mc: p.megaCredits,
  }));
  const mine = standings.find((s) => s.player === player);
  if (mine === undefined) {
    return 0;
  }
  const n = standings.length;
  let better = 0;
  let equal = 0;
  let bestOtherVp = -Infinity;
  for (const s of standings) {
    if (s.vp > mine.vp || (s.vp === mine.vp && s.mc > mine.mc)) {
      better++;
    } else if (s.vp === mine.vp && s.mc === mine.mc) {
      equal++;
    }
    if (s.player !== player && s.vp > bestOtherVp) {
      bestOtherVp = s.vp;
    }
  }
  const won = better === 0 ? 1 / equal : 0;
  const avgPos = better + (equal - 1) / 2;
  const rank = n <= 1 ? 1 : 1 - avgPos / (n - 1);
  const margin = mine.vp - (bestOtherVp === -Infinity ? 0 : bestOtherVp);
  return 0.7 * won + 0.2 * rank + 0.1 * sigmoid(margin / 10);
}

/* Evaluates the model's value head on `game` for `player` using a dummy 1-choice decision. */
async function evaluateState(model: IModel, game: IGame, player: IPlayer): Promise<number> {
  if (model.score === undefined) {
    return 0;
  }
  const dummy: BotDecision = {
    gameId: game.id,
    step: 0,
    generation: game.generation,
    phase: game.phase,
    color: player.color,
    prompt: 'Take your next action',
    choices: [{label: 'Pass for this generation', response: {type: 'option'}}],
    observation: observe(game, player),
  };
  const {value} = await model.score(dummy);
  return compositeValue(value);
}

/* True when `input` is `player`'s top-level action menu in `Phase.ACTION`, with no queued deferred actions. */
function isTopLevelActionInput(game: IGame, player: IPlayer, input: PlayerInput | undefined): input is OrOptions {
  if (
    input === undefined ||
    input.optional ||
    game.phase !== Phase.ACTION ||
    game.deferredActions.length > 0 ||
    game.activePlayer !== player ||
    input !== player.getWaitingFor() ||
    !(input instanceof OrOptions)
  ) {
    return false;
  }
  const title = titleText(input.title);
  return title === 'Take your first action' || title === 'Take your next action';
}

/* True when a deserialized input matches the live input's structure, guarding against index drift. */
function inputsMatch(a: PlayerInput | undefined, b: PlayerInput): boolean {
  if (a === undefined || a.type !== b.type || titleText(a.title) !== titleText(b.title)) {
    return false;
  }
  if (a instanceof OrOptions && b instanceof OrOptions) {
    return a.options.length === b.options.length &&
      a.options.every((opt, i) => opt.type === b.options[i].type && titleText(opt.title) === titleText(b.options[i].title));
  }
  return true;
}

/* True when `actor`'s simulated action completed cleanly in `Phase.ACTION` with no pending deferred input for any player. */
function isResolvedActionState(game: IGame, actor: IPlayer, beforeActionsThisGame: number): boolean {
  if (
    game.phase !== Phase.ACTION ||
    game.deferredActions.length > 0 ||
    actor.actionsTakenThisGame <= beforeActionsThisGame ||
    !isTopLevelActionInput(game, game.activePlayer, game.activePlayer.getWaitingFor())
  ) {
    return false;
  }
  return game.players.every((p) => {
    if (p === game.activePlayer) {
      return true;
    }
    const waiting = p.getWaitingFor();
    return waiting === undefined || waiting.optional === true;
  });
}

/**
 * Picks a choice by combining the policy prior with selective 1-ply value-head lookahead.
 *
 * Only runs when the policy is uncertain (`p_max < maxTopProb`) and simulates only complete,
 * deterministic top-K candidates in isolated ephemeral clones. Candidates that draw hidden cards
 * or pause on follow-up deferred inputs are never evaluated mid-action (their value delta stays 0).
 */
export async function chooseWithLookahead(
  model: IModel,
  decision: BotDecision,
  context: DecisionContext,
  config: LookaheadConfig = DEFAULT_LOOKAHEAD,
): Promise<number> {
  const n = decision.choices.length;
  if (
    model.score === undefined ||
    n < 2 ||
    !isTopLevelActionInput(context.game, context.player, context.input)
  ) {
    return model.choose(decision);
  }

  const {logits, value} = await model.score(decision);
  const probs = softmax(logits, n);
  let bestIdx = 0;
  for (let i = 1; i < n; i++) {
    if (probs[i] > probs[bestIdx]) {
      bestIdx = i;
    }
  }
  if (probs[bestIdx] >= config.maxTopProb) {
    return bestIdx;
  }

  // The top choice always competes, on its prior alone when it needs follow-up decisions to simulate.
  const candidates = Array.from({length: n}, (_, i) => i)
    .filter((i) => i === bestIdx || (probs[i] >= config.minCandidateProb && decision.choices[i].response !== undefined))
    .sort((a, b) => probs[b] - probs[a])
    .slice(0, config.topK);

  if (candidates.filter((i) => decision.choices[i].response !== undefined).length < 2) {
    return bestIdx;
  }

  const v0 = compositeValue(value);
  const snapshot = context.game.serialize();
  const beforeDeckSize = context.game.projectDeck.drawPile.length;
  const beforePreludeDeckSize = context.game.preludeDeck.drawPile.length;
  const beforeHandSize = context.player.cardsInHand.length;
  const beforeActionsThisGame = context.player.actionsTakenThisGame;
  const beforeActionsThisRound = context.player.actionsTakenThisRound;

  type EvalEntry = {
    idx: number;
    priorLog: number;
    v1?: number;
    v2?: number;
    turnEnded?: boolean;
    terminalDelta?: number;
  };
  const entries: Array<EvalEntry> = [];

  for (const idx of candidates) {
    const response = decision.choices[idx].response;
    const priorLog = Math.log(Math.max(probs[idx], 1e-12));
    if (response === undefined) {
      entries.push({idx, priorLog});
      continue;
    }
    const entry: EvalEntry = {idx, priorLog};
    try {
      const clone = Game.deserialize(structuredClone(snapshot), true);
      const clonedPlayer = clone.players.find((p) => p.id === context.player.id);
      if (clonedPlayer !== undefined && inputsMatch(clonedPlayer.getWaitingFor(), context.input)) {
        resetTableauCardState(clonedPlayer);
        clonedPlayer.process(response);
        // Never peek at newly drawn hidden cards: only score deterministic transitions.
        const drewHidden =
          clone.projectDeck.drawPile.length !== beforeDeckSize ||
          clone.preludeDeck.drawPile.length !== beforePreludeDeckSize ||
          clonedPlayer.cardsInHand.length > beforeHandSize;
        if (!drewHidden) {
          if (clone.phase === Phase.END) {
            entry.terminalDelta = terminalCompositeReward(clone, clonedPlayer) - v0;
          } else if (isResolvedActionState(clone, clonedPlayer, beforeActionsThisGame)) {
            const depth = config.depth ?? 1;
            const nextInput = clonedPlayer.getWaitingFor();
            const sameTurn =
              clone.activePlayer === clonedPlayer &&
              clonedPlayer.actionsTakenThisRound === beforeActionsThisRound + 1 &&
              isTopLevelActionInput(clone, clonedPlayer, nextInput);
            if (depth >= 2 && sameTurn && nextInput !== undefined) {
              resetTableauCardState(clonedPlayer);
              const nextChoices = expand(nextInput, clonedPlayer);
              const nextDecision: BotDecision = {
                gameId: clone.id,
                step: 0,
                generation: clone.generation,
                phase: clone.phase,
                color: clonedPlayer.color,
                prompt: titleText(nextInput.title),
                choices: nextChoices.map((c) => ({
                  label: c.label,
                  response: c.response,
                  ...(c.meta === undefined ? {} : {meta: c.meta}),
                })),
                observation: observe(clone, clonedPlayer),
                spaces: describeSpaces(clone, clonedPlayer, nextChoices.map((c) => c.response)),
              };
              const nextScore = await model.score(nextDecision);
              entry.v1 = compositeValue(nextScore.value);
              const nextProbs = softmax(nextScore.logits, nextChoices.length);
              const secondTopK = config.secondPlyTopK ?? 3;
              const nextCandidates = Array.from({length: nextChoices.length}, (_, j) => j)
                .filter((j) => nextProbs[j] >= config.minCandidateProb && nextChoices[j].response !== undefined)
                .sort((a, b) => nextProbs[b] - nextProbs[a])
                .slice(0, secondTopK);

              let bestV2 = -Infinity;
              let bestTerminalV2 = -Infinity;
              const snap2 = clone.serialize();
              const deckAfter1 = clone.projectDeck.drawPile.length;
              const preludeDeckAfter1 = clone.preludeDeck.drawPile.length;
              const handAfter1 = clonedPlayer.cardsInHand.length;
              const actionsAfter1 = clonedPlayer.actionsTakenThisGame;
              for (const j of nextCandidates) {
                const resp2 = nextChoices[j].response;
                if (resp2 === undefined) {
                  continue;
                }
                try {
                  const clone2 = Game.deserialize(structuredClone(snap2), true);
                  const p2 = clone2.players.find((p) => p.id === context.player.id);
                  if (p2 === undefined || !inputsMatch(p2.getWaitingFor(), nextInput)) {
                    continue;
                  }
                  resetTableauCardState(p2);
                  p2.process(resp2);
                  const drew2 =
                    clone2.projectDeck.drawPile.length !== deckAfter1 ||
                    clone2.preludeDeck.drawPile.length !== preludeDeckAfter1 ||
                    p2.cardsInHand.length > handAfter1;
                  if (drew2) {
                    continue;
                  }
                  if (clone2.phase === Phase.END) {
                    const tv = terminalCompositeReward(clone2, p2);
                    if (tv > bestTerminalV2) {
                      bestTerminalV2 = tv;
                    }
                  } else if (isResolvedActionState(clone2, p2, actionsAfter1)) {
                    const v2 = await evaluateState(model, clone2, p2);
                    if (v2 > bestV2) {
                      bestV2 = v2;
                    }
                  }
                } catch {
                  continue;
                }
              }

              if (bestTerminalV2 > -Infinity && bestTerminalV2 >= bestV2) {
                entry.terminalDelta = bestTerminalV2 - v0;
              } else if (bestV2 > -Infinity) {
                entry.v2 = bestV2;
              }
            } else {
              // Only compare states in the same ACTION phase to avoid cross-phase value-head bias.
              entry.v1 = await evaluateState(model, clone, clonedPlayer);
              entry.turnEnded = !sameTurn;
            }
          }
        }
      }
    } catch {
      // Keep prior-only entry when simulation throws.
    }
    entries.push(entry);
  }

  // Only apply 2-ply comparison when at least two candidates have valid 2-ply states (apples-to-apples),
  // while retaining ply-1 values of turn-ending moves (Pass / End Turn) that already sit at turn-end.
  // Zero-center non-terminal deterministic deltas so non-drawing actions never bias against card draw.
  const v2Entries = entries.filter((e) => e.terminalDelta === undefined && e.v2 !== undefined);
  const useV2 = v2Entries.length >= 2;
  const nonTerminalValue = (e: EvalEntry): number | undefined => {
    if (!useV2) {
      return e.v1;
    }
    if (e.v2 !== undefined) {
      return 0.3 * (e.v1 ?? e.v2) + 0.7 * e.v2;
    }
    return e.turnEnded ? e.v1 : undefined;
  };
  const nonTerminalVals: Array<number> = [];
  for (const e of entries) {
    if (e.terminalDelta !== undefined) {
      continue;
    }
    const v = nonTerminalValue(e);
    if (v !== undefined) {
      nonTerminalVals.push(v);
    }
  }
  const meanNonTerminal = nonTerminalVals.length >= 2 ?
    nonTerminalVals.reduce((acc, v) => acc + v, 0) / nonTerminalVals.length :
    undefined;

  const terminalWeight = Math.max(config.valueWeight * 4, 6.0);
  let chosenIdx = bestIdx;
  let chosenScore = -Infinity;
  for (const e of entries) {
    let score = e.priorLog;
    if (e.terminalDelta !== undefined) {
      // Exact game-ending VP scores carry no value-head bootstrap error.
      score += terminalWeight * e.terminalDelta;
    } else if (meanNonTerminal !== undefined) {
      const val = nonTerminalValue(e);
      if (val !== undefined) {
        score += config.valueWeight * (val - meanNonTerminal);
      }
    }
    if (score > chosenScore) {
      chosenIdx = e.idx;
      chosenScore = score;
    }
  }

  return chosenIdx;
}
