import Database from 'better-sqlite3';
import {Phase} from '@/common/Phase';
import {CardResource} from '@/common/CardResource';
import {Game} from '@/server/Game';
import {installHarnessEnvironment} from '@/server/harness/Environment';
import {expand, titleText} from '@/server/harness/Choices';
import {describeSpaces, observe} from '@/server/harness/Observation';
import {resetTableauCardState} from '@/server/harness/GameRunner';
import {BotDecision, OnnxModel} from '@/server/bots/Model';
import {chooseWithLookahead, DEFAULT_LOOKAHEAD} from '@/server/bots/Lookahead';

installHarnessEnvironment();

const HIGH_VALUE_DRAFT_CARDS = new Set([
  'Earth Catapult',
  'Research Outpost',
  'Anti-Gravity Technology',
  'AI Central',
  'Inventors\' Guild',
  'Mars University',
  'Olympus Conference',
  'Viral Enhancers',
  'Decomposers',
  'Predators',
]);

const KEY_ENABLERS = new Set([
  'Viral Enhancers',
  'Decomposers',
  'Earth Catapult',
  'Research Outpost',
  'Anti-Gravity Technology',
  'Advanced Alloys',
  'Earth Office',
  'Mars University',
  'Olympus Conference',
  'Optimal Aerobraking',
]);

const ANIMAL_DELIVERY = new Set([
  'Large Convoy',
  'Imported Hydrogen',
  'Imported Nitrogen',
]);

function softmax(logits: Float32Array, n: number): Float64Array {
  let max = -Infinity;
  for (let i = 0; i < n; i++) {
    if (logits[i] > max) max = logits[i];
  }
  const probs = new Float64Array(n);
  let sum = 0;
  for (let i = 0; i < n; i++) {
    probs[i] = Math.exp(logits[i] - max);
    sum += probs[i];
  }
  for (let i = 0; i < n; i++) probs[i] /= sum;
  return probs;
}

async function main() {
  const args = process.argv.slice(2);
  const useLookahead = args.includes('--lookahead');
  const modelDir = args.find((arg) => !arg.startsWith('--')) ?? 'ml/models/v2-ppo-full';
  const dbPath = 'db/game.db';
  const gameIds = ['gf550c2943074', 'g1e84cc1c87bb', 'g8172b0755bad'];

  const model = new OnnxModel(modelDir);
  const db = new Database(dbPath, {readonly: true});

  let draftEliteSeen = 0;
  let draftElitePicked = 0;
  let earlyAwardOpp = 0;
  let earlyAwardBlunders = 0;
  let enablerOpp = 0;
  let enablerTop1 = 0;
  let enablerProbSum = 0;
  let animalDeliveryOpp = 0;
  let animalDeliveryBlunders = 0;
  let humanCardPlayMatched = 0;
  let humanCardPlayTop1 = 0;
  let humanCardPlayTop3 = 0;
  const details: Array<string> = [];

  for (const gameId of gameIds) {
    const rows = db.prepare('SELECT save_id, game FROM games WHERE game_id = ? ORDER BY save_id ASC').all(gameId) as Array<{save_id: number, game: string}>;
    const parsed = rows.map((r) => ({saveId: r.save_id, data: JSON.parse(r.game)}));

    for (let idx = 0; idx < parsed.length; idx++) {
      let game: Game;
      try {
        game = Game.deserialize(structuredClone(parsed[idx].data), true);
      } catch {
        continue;
      }

      const maxT = game.max.temperature;
      const maxO = game.max.oxygen;
      const maxOc = game.max.oceans;
      const left = Math.max(0, (maxT - game.getTemperature()) / 2) +
        Math.max(0, maxO - game.getOxygenLevel()) +
        Math.max(0, maxOc - game.board.getOceanSpaces().length);
      const total = (maxT + 30) / 2 + maxO + maxOc;
      const progress = total > 0 ? (total - left) / total : 1;

      for (const player of game.players) {
        const input = player.getWaitingFor();
        if (input === undefined || input.optional) {
          continue;
        }
        resetTableauCardState(player);
        const choices = expand(input, player);
        if (choices.length < 2) {
          continue;
        }

        const decision: BotDecision = {
          gameId,
          step: parsed[idx].saveId,
          generation: game.generation,
          phase: game.phase,
          color: player.color,
          prompt: titleText(input.title),
          choices: choices.map((c) => ({label: c.label, response: c.response, ...(c.meta ? {meta: c.meta} : {})})),
          observation: observe(game, player),
          spaces: describeSpaces(game, player, choices.map((c) => c.response)),
        };

        const {logits} = await model.score(decision);
        const probs = softmax(logits, choices.length);
        let chosen = 0;
        if (useLookahead && game.phase === Phase.ACTION && game.deferredActions.length === 0) {
          chosen = await chooseWithLookahead(model, decision, {game, player, input, choices}, DEFAULT_LOOKAHEAD);
        } else {
          for (let i = 1; i < choices.length; i++) {
            if (logits[i] > logits[chosen]) chosen = i;
          }
        }
        const chosenLabel = choices[chosen].label;

        // 1. Draft check for elite engine cards.
        if (game.phase === Phase.DRAFTING || game.phase === Phase.INITIAL_DRAFTING) {
          const cardOf = (c: {response?: unknown, label: string}): string => {
            const resp = c.response as {type?: string, cards?: Array<string>} | undefined;
            if (resp?.type === 'card' && Array.isArray(resp.cards) && resp.cards.length === 1) {
              return resp.cards[0];
            }
            return c.label.startsWith('cards ') ? c.label.slice('cards '.length) : c.label;
          };
          const chosenCard = cardOf(choices[chosen]);
          const eliteIdxs = choices
            .map((c, i) => ({card: cardOf(c), i}))
            .filter(({card}) => HIGH_VALUE_DRAFT_CARDS.has(card));
          if (eliteIdxs.length > 0 && eliteIdxs.length < choices.length) {
            draftEliteSeen++;
            if (HIGH_VALUE_DRAFT_CARDS.has(chosenCard)) {
              draftElitePicked++;
            } else if (details.length < 30) {
              details.push(`[DRAFT MISS] ${gameId} G${game.generation} (${player.name}): picked "${chosenCard}" over [${eliteIdxs.map((e) => `${e.card}(${(probs[e.i] * 100).toFixed(0)}%)`).join(', ')}]`);
            }
          }
        }

        if (game.phase === Phase.ACTION) {
          // 2. Premature award funding check.
          const awardIdxs = choices.map((c, i) => ({c, i})).filter(({c}) => c.label.startsWith('Fund an award'));
          if (awardIdxs.length > 0 && progress < 0.50 && game.generation <= 7) {
            earlyAwardOpp++;
            if (chosenLabel.startsWith('Fund an award')) {
              earlyAwardBlunders++;
              details.push(`[EARLY AWARD] ${gameId} G${game.generation} (prog ${(progress * 100).toFixed(0)}%, ${player.name}): chose "${chosenLabel}"`);
            }
          }

          // 3. Enabler-first play ordering check.
          const playChoices = choices
            .map((c, i) => ({c, i, card: (c.response as {response?: {card?: string}} | undefined)?.response?.card}))
            .filter((x) => x.card !== undefined && x.c.label.startsWith('Play project card'));
          const enablerChoices = playChoices.filter((x) => KEY_ENABLERS.has(x.card!));
          const otherPlayChoices = playChoices.filter((x) => !KEY_ENABLERS.has(x.card!));
          if (enablerChoices.length > 0 && otherPlayChoices.length > 0 && progress < 0.85) {
            enablerOpp++;
            const chosenCard = playChoices.find((x) => x.i === chosen)?.card;
            const pEnab = enablerChoices.reduce((acc, x) => acc + probs[x.i], 0);
            enablerProbSum += pEnab;
            if (chosenCard !== undefined && KEY_ENABLERS.has(chosenCard)) {
              enablerTop1++;
            } else if (details.length < 30) {
              details.push(`[ENABLER DELAY] ${gameId} G${game.generation} (${player.name}): chose "${chosenLabel}" while playable enabler [${enablerChoices.map((e) => `${e.card}(${(probs[e.i] * 100).toFixed(0)}%)`).join(', ')}]`);
            }
          }

          // 4. Animal-delivery without animal target check.
          const animalDelChoices = playChoices.filter((x) => ANIMAL_DELIVERY.has(x.card!));
          const hasAnimalTarget = player.getResourceCards(CardResource.ANIMAL).length > 0;
          if (animalDelChoices.length > 0 && !hasAnimalTarget && progress < 0.80) {
            animalDeliveryOpp++;
            const chosenCard = playChoices.find((x) => x.i === chosen)?.card;
            if (chosenCard !== undefined && ANIMAL_DELIVERY.has(chosenCard)) {
              animalDeliveryBlunders++;
              details.push(`[NO ANIMAL TARGET] ${gameId} G${game.generation} (${player.name}): fired "${chosenCard}" with 0 animal targets`);
            }
          }

          // 5. Human card-play agreement (for Red, the human winner).
          if (player.color === 'red' && idx + 1 < parsed.length && playChoices.length >= 2) {
            const nextPlayer = parsed[idx + 1].data.players.find((p: {color: string}) => p.color === 'red');
            if (nextPlayer !== undefined) {
              const prevTab = new Set(player.tableau.asArray().map((c) => c.name));
              const nextPlayed = (nextPlayer.playedCards ?? nextPlayer.tableau ?? []) as Array<{name: string}>;
              const newlyPlayed = nextPlayed
                .map((c) => c.name)
                .filter((name) => !prevTab.has(name));
              if (newlyPlayed.length === 1) {
                const actualCard = newlyPlayed[0];
                const matchingPlay = playChoices.find((x) => x.card === actualCard);
                if (matchingPlay !== undefined) {
                  humanCardPlayMatched++;
                  // Rank unique cards by best logit.
                  const bestByCard = new Map<string, number>();
                  for (const pc of playChoices) {
                    const prev = bestByCard.get(pc.card!) ?? -Infinity;
                    if (logits[pc.i] > prev) bestByCard.set(pc.card!, logits[pc.i]);
                  }
                  const ranked = [...bestByCard.entries()].sort((a, b) => b[1] - a[1]).map(([name]) => name);
                  const rank = ranked.indexOf(actualCard);
                  if (rank === 0) humanCardPlayTop1++;
                  if (rank >= 0 && rank < 3) humanCardPlayTop3++;
                }
              }
            }
          }
        }
      }
    }
  }

  db.close();
  console.log(`\n=== Human-Game Diagnostic Benchmark: ${modelDir}${useLookahead ? ' (+lookahead)' : ''} ===`);
  console.log(`Elite Draft Pick Rate:      ${draftElitePicked}/${draftEliteSeen} (${(100 * draftElitePicked / Math.max(1, draftEliteSeen)).toFixed(1)}%)`);
  console.log(`Early Award Blunders:       ${earlyAwardBlunders}/${earlyAwardOpp} (${(100 * earlyAwardBlunders / Math.max(1, earlyAwardOpp)).toFixed(1)}%) [lower is better]`);
  console.log(`Enabler-First Play Rate:    ${enablerTop1}/${enablerOpp} (${(100 * enablerTop1 / Math.max(1, enablerOpp)).toFixed(1)}%), avg prob ${(100 * enablerProbSum / Math.max(1, enablerOpp)).toFixed(1)}%`);
  console.log(`Premature Animal-Deliv:     ${animalDeliveryBlunders}/${animalDeliveryOpp} (${(100 * animalDeliveryBlunders / Math.max(1, animalDeliveryOpp)).toFixed(1)}%) [lower is better]`);
  console.log(`Human Card-Play Agreement:  top1 ${humanCardPlayTop1}/${humanCardPlayMatched} (${(100 * humanCardPlayTop1 / Math.max(1, humanCardPlayMatched)).toFixed(1)}%), top3 ${humanCardPlayTop3}/${humanCardPlayMatched} (${(100 * humanCardPlayTop3 / Math.max(1, humanCardPlayMatched)).toFixed(1)}%)`);
  console.log(`\nSample findings (${details.length}):`);
  for (const line of details.slice(0, 15)) {
    console.log('  ' + line);
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
