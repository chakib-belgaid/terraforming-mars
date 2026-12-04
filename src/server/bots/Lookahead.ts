import {Phase} from '@/common/Phase';
import {Game} from '@/server/Game';
import {IGame} from '@/server/IGame';
import {IPlayer} from '@/server/IPlayer';
import {resetTableauCardState} from '@/server/harness/GameRunner';
import {observe} from '@/server/harness/Observation';
import {DecisionContext} from '@/server/harness/Policy';
import {BotDecision, IModel, compositeValue} from './Model';

/** Settings for selective 1-ply value-head lookahead. */
export type LookaheadConfig = {
  /** Maximum top policy candidates to simulate. */
  topK: number;
  /** Skip lookahead when the top policy choice already has probability >= this threshold. */
  maxTopProb: number;
  /** Only simulate candidates with policy probability >= this threshold. */
  minCandidateProb: number;
  /** Multiplier on `(V(s') - V(s))` added to `log(p_i)`. */
  valueWeight: number;
};

export const DEFAULT_LOOKAHEAD: LookaheadConfig = {
  topK: 4,
  maxTopProb: 0.85,
  minCandidateProb: 0.05,
  valueWeight: 1.5,
};

/** Parses `TMBOT_LOOKAHEAD` into a `LookaheadConfig`, or undefined when disabled. */
export function lookaheadFromEnvironment(
  env: Readonly<Record<string, string | undefined>> = process.env,
): LookaheadConfig | undefined {
  const raw = env.TMBOT_LOOKAHEAD?.trim().toLowerCase();
  if (raw === undefined || raw === '' || raw === '0' || raw === 'false' || raw === 'off') {
    return undefined;
  }
  if (raw === '1' || raw === 'true' || raw === 'on') {
    return {...DEFAULT_LOOKAHEAD};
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

/**
 * Picks a choice by combining the policy prior with selective 1-ply value-head lookahead.
 *
 * Only runs when the policy is uncertain (`p_max < maxTopProb`) and simulates only complete,
 * deterministic top-K candidates in isolated ephemeral clones. Candidates that draw hidden cards
 * are never peeked at (their value delta stays 0).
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
    context.game.phase !== Phase.ACTION ||
    context.game.deferredActions.length > 0 ||
    context.input !== context.player.getWaitingFor()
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

  const candidates = Array.from({length: n}, (_, i) => i)
    .filter((i) => probs[i] >= config.minCandidateProb && decision.choices[i].response !== undefined)
    .sort((a, b) => probs[b] - probs[a])
    .slice(0, config.topK);

  if (candidates.length < 2) {
    return bestIdx;
  }

  const v0 = compositeValue(value);
  const snapshot = context.game.serialize();
  const beforeDeckSize = context.game.projectDeck.drawPile.length;
  const beforeHandSize = context.player.cardsInHand.length;

  let chosenIdx = bestIdx;
  let chosenScore = Math.log(Math.max(probs[bestIdx], 1e-12));
  const evaluated = new Set<number>();

  for (const idx of candidates) {
    const response = decision.choices[idx].response;
    if (response === undefined) {
      continue;
    }
    let delta = 0;
    let weight = config.valueWeight;
    try {
      const clone = Game.deserialize(structuredClone(snapshot));
      clone.ephemeral = true;
      const clonedPlayer = clone.players.find((p) => p.id === context.player.id);
      if (clonedPlayer !== undefined && clonedPlayer.getWaitingFor()?.type === context.input.type) {
        resetTableauCardState(clonedPlayer);
        clonedPlayer.process(response);
        // Never peek at newly drawn hidden cards: only score deterministic transitions.
        const drewHidden =
          clone.projectDeck.drawPile.length !== beforeDeckSize ||
          clonedPlayer.cardsInHand.length > beforeHandSize;
        if (!drewHidden) {
          if (clone.phase === Phase.END) {
            delta = terminalCompositeReward(clone, clonedPlayer) - v0;
            // Exact game-ending VP scores carry no value-head bootstrap error.
            weight = Math.max(config.valueWeight * 4, 6.0);
          } else if (clone.phase === Phase.ACTION && clone.deferredActions.length === 0) {
            // Only compare states in the same ACTION phase to avoid cross-phase value-head bias.
            delta = (await evaluateState(model, clone, clonedPlayer)) - v0;
          }
        }
      }
    } catch {
      continue;
    }
    const score = Math.log(Math.max(probs[idx], 1e-12)) + weight * delta;
    evaluated.add(idx);
    if (!evaluated.has(chosenIdx) || score > chosenScore) {
      chosenIdx = idx;
      chosenScore = score;
    }
  }

  return chosenIdx;
}
