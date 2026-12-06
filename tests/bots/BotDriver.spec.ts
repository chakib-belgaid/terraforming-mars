import {expect} from 'chai';
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';
import {BotDriver} from '@/server/bots/BotDriver';
import {DEFAULT_LOOKAHEAD, chooseWithLookahead, lookaheadFromEnvironment} from '@/server/bots/Lookahead';
import {BotDecision, IModel, ModelScore, OnnxModel, ServiceModel} from '@/server/bots/Model';
import {expand} from '@/server/harness/Choices';
import {observe} from '@/server/harness/Observation';
import {Color} from '@/common/Color';
import {Phase} from '@/common/Phase';
import {TileType} from '@/common/TileType';
import {Asteroid} from '@/server/cards/base/Asteroid';
import {EarthCatapult} from '@/server/cards/base/EarthCatapult';
import {Fish} from '@/server/cards/base/Fish';
import {LargeConvoy} from '@/server/cards/base/LargeConvoy';
import {Sponsors} from '@/server/cards/base/Sponsors';
import {Helion} from '@/server/cards/corporation/Helion';
import {Game} from '@/server/Game';
import {IGame} from '@/server/IGame';
import {Player} from '@/server/Player';
import {SelectInitialCards} from '@/server/inputs/SelectInitialCards';
import {SeededRandom} from '@/common/utils/Random';
import {GameLoader} from '@/server/database/GameLoader';
import {testGame} from '../TestGame';
import {GameOptions} from '@/server/game/GameOptions';
import {Consent} from '@/server/bots/Consent';

function newGame(options: Partial<GameOptions> = {}): [IGame, Player, Player] {
  const human = new Player('human', 'red', false, 0, 'p-red-bot-test');
  const bot = new Player('tmbot', 'blue', false, 0, 'p-blue-bot-test');
  const game = Game.newInstance('g-bot-test', [human, bot], human.id, 's-bot-test', options, new SeededRandom(0.25));
  return [game, human, bot];
}

/* A fetch that answers every decision with `choice` and records what it was asked. */
function fakeService(choice: number, asked: Array<unknown>): typeof fetch {
  return (async (_url: unknown, init?: {body?: unknown}) => {
    asked.push(JSON.parse(String(init?.body)));
    return new Response(JSON.stringify({choice}), {status: 200});
  }) as typeof fetch;
}

const unreachable = (async () => {
  throw new Error('connection refused');
}) as typeof fetch;

describe('BotDriver', () => {
  it('recognizes bot seats by name', () => {
    const [, human, bot] = newGame();
    const driver = new BotDriver(new ServiceModel('http://model', unreachable), 0);

    expect(driver.isBot(bot)).is.true;
    expect(driver.isBot(human)).is.false;
  });

  it('plays a seat assigned to it, and remembers the assignment', async () => {
    const human = new Player('alice', 'red', false, 0, 'p-red-assign');
    const other = new Player('bob', 'green', false, 0, 'p-green-assign');
    const game = Game.newInstance('g-assign', [human, other], human.id, 's-assign', {}, new SeededRandom(0.5));
    const file = path.join(fs.mkdtempSync(path.join(os.tmpdir(), 'tmbot-')), 'seats.json');
    const driver = new BotDriver(new ServiceModel('http://model', unreachable), 0, file);

    driver.assign(other);
    await driver.play(game);

    expect(other.getWaitingFor()).is.undefined;
    expect(human.getWaitingFor()).instanceOf(SelectInitialCards);
    expect(new BotDriver(new ServiceModel('http://model', unreachable), 0, file).isBot(other)).is.true;

    driver.release(other);
    expect(new BotDriver(new ServiceModel('http://model', unreachable), 0, file).isBot(other)).is.false;
  });

  it('does nothing without a model service', async () => {
    const [game, , bot] = newGame();
    const driver = new BotDriver(undefined);

    driver.wake(game);
    await new Promise((resolve) => setImmediate(resolve));

    expect(driver.enabled).is.false;
    expect(bot.getWaitingFor()).instanceOf(SelectInitialCards);
  });

  it('plays its seat with the model service and leaves the human alone', async () => {
    const [game, human, bot] = newGame();
    const asked: Array<unknown> = [];

    await new BotDriver(new ServiceModel('http://model', fakeService(0, asked)), 0).play(game);

    expect(bot.getWaitingFor()).is.undefined;
    expect(bot.pickedCorporationCard).is.not.undefined;
    expect(human.getWaitingFor()).instanceOf(SelectInitialCards);
    expect(asked).is.not.empty;
    const decision = (asked[0] as {decision: {color: string, observation: {hand: unknown}}}).decision;
    expect(decision.color).eq('blue');
    expect(decision.observation).to.have.property('hand');
  });

  it('plays each bot seat from that seat alone', async () => {
    const human = new Player('human', 'red', false, 0, 'p-red-two-bots');
    const first = new Player('tmbot 1', 'blue', false, 0, 'p-blue-two-bots');
    const second = new Player('tmbot 2', 'green', false, 0, 'p-green-two-bots');
    const game = Game.newInstance('g-two-bots', [human, first, second], human.id, 's-two-bots', {}, new SeededRandom(0.5));
    const offered = new Map<Color, Array<string>>();
    const model: IModel = {
      description: 'a model that checks what each seat is shown',
      name: 'seat-checker',
      async choose(decision: BotDecision): Promise<number> {
        const seat = game.players.find((player) => player.color === decision.color);
        expect(seat).is.not.undefined;
        if (seat !== undefined) {
          expect(decision.observation).deep.eq(observe(game, seat));
        }
        if (decision.prompt === 'Select corporation') {
          offered.set(decision.color, decision.choices.map((choice) => choice.label));
        }
        return 0;
      },
    };

    await new BotDriver(model, 0).play(game);

    expect(first.getWaitingFor()).is.undefined;
    expect(second.getWaitingFor()).is.undefined;
    expect(human.getWaitingFor()).instanceOf(SelectInitialCards);
    for (const bot of [first, second]) {
      expect(offered.get(bot.color)).deep.eq(bot.dealtCorporationCards.map((card) => `cards ${card.name}`));
    }
  });

  it('falls back to the heuristic when the service is unreachable', async () => {
    const [game, , bot] = newGame();

    await new BotDriver(new ServiceModel('http://model', unreachable), 0).play(game);

    expect(bot.getWaitingFor()).is.undefined;
    expect(bot.pickedCorporationCard).is.not.undefined;
  });

  it('drafts once and leaves the optional repick alone while others draft', async () => {
    const human = new Player('human', 'red', false, 0, 'p-red-draft');
    const bot = new Player('tmbot', 'blue', false, 0, 'p-blue-draft');
    const game = Game.newInstance('g-draft', [human, bot], human.id, 's-draft', {initialDraftVariant: true}, new SeededRandom(0.75));
    const asked: Array<unknown> = [];

    await new BotDriver(new ServiceModel('http://model', fakeService(0, asked)), 0).play(game);

    expect(asked).has.length(1);
    expect(bot.getWaitingFor()?.optional).is.true;
    expect(human.needsToDraft).is.true;
  });

  it('suggests an answer to a person in a Train AI game, without changing the game', async () => {
    const [, human] = newGame({trainAi: true});
    const driver = new BotDriver(new ServiceModel('http://model', fakeService(0, [])), 0);
    const input = human.getWaitingFor();

    const suggestion = await driver.suggest(human);

    expect(human.getWaitingFor()).eq(input);
    expect(suggestion?.requestId).eq(human.requestId);
    expect(suggestion?.steps[0].prompt).eq('Select corporation');
    expect(driver.suggestionFor(human)).eq(suggestion);
    human.process(suggestion!.response);
    expect(human.pickedCorporationCard?.name).eq(human.dealtCorporationCards[0].name);
    expect(driver.suggestionFor(human)).is.undefined;
  });

  it('suggests nothing outside Train AI games', async () => {
    const [game, human] = newGame();
    const driver = new BotDriver(new ServiceModel('http://model', fakeService(0, [])), 0);

    expect(driver.advises(game)).is.false;
    expect(await driver.suggest(human)).is.undefined;
  });

  it('works out, unseen, what it would answer for a person who shares', async () => {
    const [game, human] = newGame();
    const consent = new Consent(false);
    const driver = new BotDriver(new ServiceModel('http://model', fakeService(0, [])), 0, undefined, consent);
    await driver.shadow(game);
    expect(driver.suggestionFor(human), 'not sharing').is.undefined;

    consent.update(human, 'c0123456789abcdef0123', true);
    await driver.shadow(game);

    expect(driver.suggestionFor(human)?.requestId).eq(human.requestId);
    expect(human.getWaitingFor()).instanceOf(SelectInitialCards);
  });

  it('ignores answers outside the choices', async () => {
    const [game, , bot] = newGame();

    await new BotDriver(new ServiceModel('http://model', fakeService(10_000, [])), 0).play(game);

    expect(bot.pickedCorporationCard).is.not.undefined;
  });

  it('uses 1-ply lookahead to prefer higher-value deterministic outcomes without mutating the live game', async () => {
    const [game, player] = testGame(2);
    game.generation = 2;
    game.phase = Phase.ACTION;
    player.megaCredits = 10;
    player.heat = 8;
    player.takeAction();
    const input = player.getWaitingFor();
    expect(input).is.not.undefined;
    const choices = expand(input!, player);
    const passIdx = choices.findIndex((c) => c.label === 'Pass for this generation');
    const heatIdx = choices.findIndex((c) => c.label === 'Convert 8 heat into temperature');
    expect(passIdx).is.greaterThanOrEqual(0);
    expect(heatIdx).is.greaterThanOrEqual(0);

    // Policy slightly prefers passing, but value head rewards raising TR/temperature.
    const model: IModel = {
      description: 'value-guided test model',
      name: 'value-guided',
      async choose(): Promise<number> {
        return passIdx;
      },
      async score(decision: BotDecision): Promise<ModelScore> {
        const logits = new Float32Array(decision.choices.length).fill(-10);
        if (decision.choices.length === choices.length) {
          logits[passIdx] = 0.05;
          logits[heatIdx] = 0.0;
        } else {
          logits[0] = 0;
        }
        const tr = decision.observation.players[0]?.terraformRating ?? 20;
        const winLogit = (tr - 20) * 2.0;
        return {logits, value: new Float32Array([winLogit, 0, winLogit])};
      },
    };
    const decision: BotDecision = {
      gameId: game.id,
      step: 0,
      generation: game.generation,
      phase: game.phase,
      color: player.color,
      prompt: 'Take your first action',
      choices: choices.map((c) => ({label: c.label, response: c.response})),
      observation: observe(game, player),
    };
    const trBefore = player.terraformRating;
    const tempBefore = game.getTemperature();

    const picked = await chooseWithLookahead(model, decision, {game, player, input: input!, choices}, DEFAULT_LOOKAHEAD);

    expect(picked).eq(heatIdx);
    // Live game must remain completely untouched by search clones.
    expect(player.terraformRating).eq(trBefore);
    expect(game.getTemperature()).eq(tempBefore);
    expect(lookaheadFromEnvironment({TMBOT_LOOKAHEAD: '0'})).is.undefined;
    expect(lookaheadFromEnvironment({TMBOT_LOOKAHEAD: '1'})?.topK).eq(4);
    expect(lookaheadFromEnvironment({TMBOT_LOOKAHEAD: '1'})?.depth).eq(2);
    expect(lookaheadFromEnvironment({TMBOT_LOOKAHEAD: '1ply'})?.depth).eq(1);
    expect(lookaheadFromEnvironment({TMBOT_LOOKAHEAD: '6'})?.topK).eq(6);
  });

  it('keeps the policy top choice when lookahead cannot simulate it', async () => {
    const {EarthCatapult} = await import('@/server/cards/base/EarthCatapult');
    const {Sponsors} = await import('@/server/cards/base/Sponsors');
    const [game, player] = testGame(2);
    game.generation = 2;
    game.phase = Phase.ACTION;
    player.heat = 8;
    // With two cards, Sell patents picks them one at a time, so the menu cannot answer it in one response.
    player.cardsInHand = [new EarthCatapult(), new Sponsors()];
    player.takeAction();
    const input = player.getWaitingFor();
    expect(input).is.not.undefined;
    const choices = expand(input!, player);
    const sellIdx = choices.findIndex((c) => c.label.startsWith('Sell patents'));
    const passIdx = choices.findIndex((c) => c.label === 'Pass for this generation');
    const heatIdx = choices.findIndex((c) => c.label === 'Convert 8 heat into temperature');
    expect(choices[sellIdx]?.response).is.undefined;
    expect(passIdx).is.greaterThanOrEqual(0);
    expect(heatIdx).is.greaterThanOrEqual(0);

    // Lookahead cannot simulate selling patents, and every outcome it can simulate looks the same.
    const model: IModel = {
      description: 'flat-value test model',
      name: 'flat-value',
      async choose(): Promise<number> {
        return sellIdx;
      },
      async score(decision: BotDecision): Promise<ModelScore> {
        const logits = new Float32Array(decision.choices.length).fill(-10);
        if (decision.choices.length === choices.length) {
          logits[sellIdx] = 1;
          logits[passIdx] = 0;
          logits[heatIdx] = 0;
        }
        return {logits, value: new Float32Array([0, 0, 0])};
      },
    };
    const decision: BotDecision = {
      gameId: game.id,
      step: 0,
      generation: game.generation,
      phase: game.phase,
      color: player.color,
      prompt: 'Take your first action',
      choices: choices.map((c) => ({label: c.label, response: c.response})),
      observation: observe(game, player),
    };

    const picked = await chooseWithLookahead(model, decision, {game, player, input: input!, choices}, DEFAULT_LOOKAHEAD);

    expect(picked).eq(sellIdx);
  });

  it('never saves lookahead clones', async () => {
    const {EarthCatapult} = await import('@/server/cards/base/EarthCatapult');
    const {Sponsors} = await import('@/server/cards/base/Sponsors');
    // With undo, every resumed action saves the game, so clones that resume as live games would save.
    const [game, player] = testGame(2, {undoOption: true});
    game.generation = 2;
    game.phase = Phase.ACTION;
    player.megaCredits = 27;
    player.cardsInHand = [new EarthCatapult(), new Sponsors()];
    player.takeAction();
    const input = player.getWaitingFor();
    expect(input).is.not.undefined;
    const choices = expand(input!, player);
    const model: IModel = {
      description: 'flat test model',
      name: 'flat',
      async choose(): Promise<number> {
        return 0;
      },
      async score(decision: BotDecision): Promise<ModelScore> {
        const logits = new Float32Array(decision.choices.length).fill(-10);
        decision.choices.forEach((c, i) => {
          if (c.label.includes('Sponsors') || c.label.includes('Earth Catapult')) {
            logits[i] = 0;
          }
        });
        const tableau = decision.observation.players[0]?.tableau.length ?? 0;
        return {logits, value: new Float32Array([tableau, 0, tableau])};
      },
    };
    const decision: BotDecision = {
      gameId: game.id,
      step: 0,
      generation: game.generation,
      phase: game.phase,
      color: player.color,
      prompt: 'Take your first action',
      choices: choices.map((c) => ({label: c.label, response: c.response})),
      observation: observe(game, player),
    };

    const loader = GameLoader.getInstance();
    const saveGame = loader.saveGame;
    const saved: Array<IGame> = [];
    loader.saveGame = async (g: IGame) => {
      saved.push(g);
    };
    try {
      await chooseWithLookahead(model, decision, {game, player, input: input!, choices}, DEFAULT_LOOKAHEAD);
    } finally {
      loader.saveGame = saveGame;
    }

    expect(saved).is.empty;
  });

  it('uses 2-action turn lookahead to discover discount play-order combos (Earth Catapult -> Sponsors)', async () => {
    const {EarthCatapult} = await import('@/server/cards/base/EarthCatapult');
    const {Sponsors} = await import('@/server/cards/base/Sponsors');
    const [game, player] = testGame(2);
    game.generation = 2;
    game.phase = Phase.ACTION;
    // With 27 M€: Earth Catapult (23) -> Sponsors (6 - 2 = 4) plays BOTH cards in one turn,
    // whereas Sponsors (6) first leaves 21 M€ and cannot afford Earth Catapult (23)!
    player.megaCredits = 27;
    player.cardsInHand = [new EarthCatapult(), new Sponsors()];
    player.takeAction();
    const input = player.getWaitingFor();
    expect(input).is.not.undefined;
    const choices = expand(input!, player);
    const ecIdx = choices.findIndex((c) => c.label.includes('Earth Catapult'));
    const spIdx = choices.findIndex((c) => c.label.includes('Sponsors'));
    expect(ecIdx).is.greaterThanOrEqual(0);
    expect(spIdx).is.greaterThanOrEqual(0);

    // Policy slightly prefers Sponsors first, and value head rewards having more cards + MC production in play.
    const model: IModel = {
      description: '2-ply combo test model',
      name: '2-ply-combo',
      async choose(): Promise<number> {
        return spIdx;
      },
      async score(decision: BotDecision): Promise<ModelScore> {
        const logits = new Float32Array(decision.choices.length).fill(-10);
        decision.choices.forEach((c, i) => {
          if (c.label.includes('Sponsors')) {
            logits[i] = 0.15;
          } else if (c.label.includes('Earth Catapult')) {
            logits[i] = 0.0;
          } else if (c.label === 'End Turn' || c.label === 'Pass for this generation') {
            logits[i] = -0.2;
          }
        });
        const me = decision.observation.players[0];
        const playedCount = me?.tableau.length ?? 0;
        const mcProd = me?.production.megacredits ?? 0;
        // Centered around 0: 1-ply favors Sponsors (+2 MC prod) over Earth Catapult (+0 MC prod),
        // while 2-ply discovers Earth Catapult -> Sponsors (2 cards + 2 MC prod).
        const winLogit = (playedCount - 1) * 1.8 + mcProd * 0.35 - 0.5;
        return {logits, value: new Float32Array([winLogit, 0, winLogit])};
      },
    };
    const decision: BotDecision = {
      gameId: game.id,
      step: 0,
      generation: game.generation,
      phase: game.phase,
      color: player.color,
      prompt: 'Take your first action',
      choices: choices.map((c) => ({label: c.label, response: c.response})),
      observation: observe(game, player),
    };

    const picked1Ply = await chooseWithLookahead(model, decision, {game, player, input: input!, choices}, {...DEFAULT_LOOKAHEAD, depth: 1});
    expect(picked1Ply).eq(spIdx);

    const picked2Ply = await chooseWithLookahead(model, decision, {game, player, input: input!, choices}, DEFAULT_LOOKAHEAD);
    expect(picked2Ply).eq(ecIdx);
    // Live game must remain untouched.
    expect(player.megaCredits).eq(27);
    expect(player.cardsInHand.length).eq(2);
    expect(player.tableau.length).eq(0);
  });

  it('skips lookahead on mid-action deferred OrOptions instead of replaying against the top-level menu', async () => {
    const [game, player] = testGame(2);
    game.generation = 5;
    game.phase = Phase.ACTION;
    player.megaCredits = 0;
    player.heat = 8;
    player.playedCards.push(new Fish());
    const orInput = new LargeConvoy().bespokePlay(player);
    expect(orInput).is.not.undefined;
    player.setWaitingFor(orInput!, () => {});
    const choices = expand(orInput!, player);
    let scoreCalls = 0;
    const model: IModel = {
      description: 'mid-action guard test model',
      name: 'mid-action-guard',
      async choose(): Promise<number> {
        return 1;
      },
      async score(): Promise<ModelScore> {
        scoreCalls++;
        throw new Error('score should not be called for a mid-action OrOptions');
      },
    };
    const decision: BotDecision = {
      gameId: game.id,
      step: 0,
      generation: game.generation,
      phase: game.phase,
      color: player.color,
      prompt: 'Select one option',
      choices: choices.map((c) => ({label: c.label, response: c.response})),
      observation: observe(game, player),
    };

    const picked = await chooseWithLookahead(model, decision, {game, player, input: orInput!, choices}, DEFAULT_LOOKAHEAD);

    expect(picked).eq(1);
    expect(scoreCalls).eq(0);
  });

  it('does not evaluate half-resolved deferred actions or trigger spurious 2-ply on them', async () => {
    const [game, player, opp] = testGame(2);
    game.generation = 2;
    game.phase = Phase.ACTION;
    player.actionsTakenThisRound = 1;
    player.megaCredits = 18;
    player.heat = 8;
    opp.plants = 3;
    player.cardsInHand = [new Asteroid()];
    player.takeAction();
    const input = player.getWaitingFor()!;
    const choices = expand(input, player);
    const aqIdx = choices.findIndex((c) => c.label.includes('Aquifer'));
    const astIdx = choices.findIndex((c) => c.label.includes('Asteroid ['));
    const endIdx = choices.findIndex((c) => c.label === 'End Turn');
    expect(aqIdx).is.greaterThanOrEqual(0);
    expect(astIdx).is.greaterThanOrEqual(0);
    expect(endIdx).is.greaterThanOrEqual(0);

    const evaluatedStates: Array<{mc: number, temp: number, prompt: string}> = [];
    const model: IModel = {
      description: 'half-resolved guard test model',
      name: 'half-resolved-guard',
      async choose(): Promise<number> {
        return aqIdx;
      },
      async score(decision: BotDecision): Promise<ModelScore> {
        const logits = new Float32Array(decision.choices.length).fill(-10);
        if (decision.choices.length === choices.length) {
          logits[aqIdx] = 0.05;
          logits[astIdx] = 0.02;
          logits[endIdx] = 0.0;
        } else {
          logits.fill(0);
          evaluatedStates.push({
            mc: decision.observation.players[0].stock.megacredits,
            temp: decision.observation.temperature,
            prompt: decision.prompt,
          });
        }
        const p = decision.observation.players[0];
        const winLogit = (p.terraformRating - 20) + p.stock.megacredits * 0.1;
        return {logits, value: new Float32Array([winLogit, 0, winLogit])};
      },
    };
    const decision: BotDecision = {
      gameId: game.id,
      step: 0,
      generation: game.generation,
      phase: game.phase,
      color: player.color,
      prompt: 'Take your next action',
      choices: choices.map((c) => ({label: c.label, response: c.response})),
      observation: observe(game, player),
    };

    const picked = await chooseWithLookahead(model, decision, {game, player, input, choices}, DEFAULT_LOOKAHEAD);

    expect(picked).eq(aqIdx);
    // Only End Turn resolves cleanly without pausing on a deferred input; Aquifer and Asteroid stay prior-only.
    expect(evaluatedStates).deep.eq([{mc: 18, temp: -30, prompt: 'Take your next action'}]);
  });

  it('does not evaluate Helion funding an award before payment resolves', async () => {
    const [game, player] = testGame(2);
    game.generation = 2;
    game.phase = Phase.ACTION;
    player.playedCards.push(new Helion());
    player.canUseHeatAsMegaCredits = true;
    player.megaCredits = 10;
    player.heat = 4;
    player.takeAction();
    const input = player.getWaitingFor()!;
    const choices = expand(input, player);
    const awardIdx = choices.findIndex((c) => c.label.startsWith('Fund an award'));
    const passIdx = choices.findIndex((c) => c.label === 'Pass for this generation');
    expect(awardIdx).is.greaterThanOrEqual(0);
    expect(passIdx).is.greaterThanOrEqual(0);

    const evaluatedFundedCounts: Array<number | undefined> = [];
    const model: IModel = {
      description: 'helion award guard test model',
      name: 'helion-award-guard',
      async choose(): Promise<number> {
        return passIdx;
      },
      async score(decision: BotDecision): Promise<ModelScore> {
        const logits = new Float32Array(decision.choices.length).fill(-10);
        if (decision.choices.length === choices.length) {
          logits[awardIdx] = 0.0;
          logits[passIdx] = 0.05;
        } else {
          logits[0] = 0;
          evaluatedFundedCounts.push(decision.observation.awardFundedCount);
        }
        const funded = decision.observation.awardFundedCount ?? 0;
        return {logits, value: new Float32Array([funded * 3, 0, funded * 3])};
      },
    };
    const decision: BotDecision = {
      gameId: game.id,
      step: 0,
      generation: game.generation,
      phase: game.phase,
      color: player.color,
      prompt: 'Take your first action',
      choices: choices.map((c) => ({label: c.label, response: c.response})),
      observation: observe(game, player),
    };

    const picked = await chooseWithLookahead(model, decision, {game, player, input, choices}, {...DEFAULT_LOOKAHEAD, depth: 1});

    expect(picked).eq(passIdx);
    expect(evaluatedFundedCounts).deep.eq([0]);
  });

  it('keeps Pass v1 in 2-ply lookahead instead of dropping it when two other moves have 2-ply rollouts', async () => {
    const [game, player] = testGame(2);
    game.generation = 2;
    game.phase = Phase.ACTION;
    player.megaCredits = 10;
    player.heat = 8;
    player.cardsInHand = [new Sponsors()];
    player.takeAction();
    const input = player.getWaitingFor()!;
    const choices = expand(input, player);
    const passIdx = choices.findIndex((c) => c.label === 'Pass for this generation');
    const heatIdx = choices.findIndex((c) => c.label === 'Convert 8 heat into temperature');
    const spIdx = choices.findIndex((c) => c.label.includes('Sponsors'));

    const model: IModel = {
      description: 'pass-vs-2ply test model',
      name: 'pass-vs-2ply',
      async choose(): Promise<number> {
        return passIdx;
      },
      async score(decision: BotDecision): Promise<ModelScore> {
        const logits = new Float32Array(decision.choices.length).fill(-10);
        if (decision.choices.length === choices.length) {
          logits[passIdx] = 0.05;
          logits[heatIdx] = 0.0;
          logits[spIdx] = 0.0;
        } else {
          decision.choices.forEach((c, i) => {
            if (c.label.includes('Sponsors') || c.label.includes('Convert 8 heat') || c.label === 'End Turn') {
              logits[i] = 0;
            }
          });
        }
        const p = decision.observation.players[0];
        const winLogit = p.passed ? -2.0 : ((p.terraformRating - 20) + p.production.megacredits) * 1.5;
        return {logits, value: new Float32Array([winLogit, 0, winLogit])};
      },
    };
    const decision: BotDecision = {
      gameId: game.id,
      step: 0,
      generation: game.generation,
      phase: game.phase,
      color: player.color,
      prompt: 'Take your first action',
      choices: choices.map((c) => ({label: c.label, response: c.response})),
      observation: observe(game, player),
    };

    const picked = await chooseWithLookahead(model, decision, {game, player, input, choices}, DEFAULT_LOOKAHEAD);

    expect(picked).eq(spIdx);
  });

  it('does not let a losing ply-2 terminal choice override a better non-terminal ply-2 choice', async () => {
    const [game, player, opp] = testGame(2);
    game.generation = 10;
    game.phase = Phase.ACTION;
    (game as unknown as {temperature: number, oxygenLevel: number}).temperature = 8;
    (game as unknown as {oxygenLevel: number}).oxygenLevel = 14;
    for (const s of game.board.getAvailableSpacesForOcean(player).slice(0, 9)) {
      game.simpleAddTile(player, s, {tileType: TileType.OCEAN});
    }
    opp.terraformRating = 31;
    player.terraformRating = 28;
    game.playerHasPassed(opp);
    player.megaCredits = 100;
    player.cardsInHand = [new EarthCatapult(), new Sponsors()];
    player.takeAction();
    const input = player.getWaitingFor()!;
    const choices = expand(input, player);
    const ecIdx = choices.findIndex((c) => c.label.includes('Earth Catapult'));
    const spIdx = choices.findIndex((c) => c.label.includes('Sponsors'));

    const model: IModel = {
      description: 'ply2-terminal-max test model',
      name: 'ply2-terminal-max',
      async choose(): Promise<number> {
        return ecIdx;
      },
      async score(decision: BotDecision): Promise<ModelScore> {
        const logits = new Float32Array(decision.choices.length).fill(-10);
        const hasEC = decision.observation.players[0].tableau.some((c) => c.name === 'Earth Catapult');
        const hasSp = decision.observation.players[0].tableau.some((c) => c.name === 'Sponsors');
        decision.choices.forEach((c, i) => {
          if (c.label.includes('Earth Catapult')) {
            logits[i] = 0.3;
          } else if (c.label.includes('Sponsors')) {
            logits[i] = 0.0;
          } else if (c.label === 'Pass for this generation') {
            logits[i] = (hasEC && !hasSp) ? -1.0 : -10;
          }
        });
        const winLogit = hasEC ? 2.5 : (hasSp ? 0.0 : 1.0);
        return {logits, value: new Float32Array([winLogit, 0, winLogit])};
      },
    };
    const decision: BotDecision = {
      gameId: game.id,
      step: 0,
      generation: game.generation,
      phase: game.phase,
      color: player.color,
      prompt: 'Take your first action',
      choices: choices.map((c) => ({label: c.label, response: c.response})),
      observation: observe(game, player),
    };

    const picked = await chooseWithLookahead(model, decision, {game, player, input, choices}, DEFAULT_LOOKAHEAD);

    expect(picked).eq(ecIdx);
  });

  it('routes bot seats by difficulty tier: easy heuristic, medium tier model, hard primary model', async () => {
    const human = new Player('human', 'red', false, 0, 'p-red-tiers');
    const easyBot = new Player('tmbot 1 (easy)', 'blue', false, 0, 'p-blue-tiers');
    const mediumBot = new Player('tmbot 2 (medium)', 'green', false, 0, 'p-green-tiers');
    const hardBot = new Player('tmbot 3', 'yellow', false, 0, 'p-yellow-tiers');
    const game = Game.newInstance('g-tiers', [human, easyBot, mediumBot, hardBot], human.id, 's-tiers', {}, new SeededRandom(0.5));
    const hardAsked: Array<Color> = [];
    const mediumAsked: Array<Color> = [];
    const hardModel: IModel = {
      description: 'hard test model',
      name: 'hard',
      choose: (d) => {
        hardAsked.push(d.color);
        return Promise.resolve(0);
      },
    };
    const mediumModel: IModel = {
      description: 'medium test model',
      name: 'medium',
      choose: (d) => {
        mediumAsked.push(d.color);
        return Promise.resolve(0);
      },
    };
    const driver = new BotDriver(hardModel, 0, undefined, new Consent(false), undefined, {medium: mediumModel});

    expect(driver.difficulties).deep.eq(['easy', 'medium', 'hard']);
    await driver.play(game);

    expect(easyBot.getWaitingFor()).is.undefined;
    expect(mediumBot.getWaitingFor()).is.undefined;
    expect(hardBot.getWaitingFor()).is.undefined;
    expect(hardAsked).is.not.empty;
    expect(mediumAsked).is.not.empty;
    expect(hardAsked.every((c) => c === 'yellow')).is.true;
    expect(mediumAsked.every((c) => c === 'green')).is.true;
  });

  it('falls back to the primary model when a medium seat runs without a medium tier model', async () => {
    const human = new Player('human', 'red', false, 0, 'p-red-med-fallback');
    const mediumBot = new Player('tmbot 1 (medium)', 'blue', false, 0, 'p-blue-med-fallback');
    const game = Game.newInstance('g-med-fallback', [human, mediumBot], human.id, 's-med-fallback', {}, new SeededRandom(0.5));
    const asked: Array<Color> = [];
    const primary: IModel = {
      description: 'primary model',
      name: 'primary',
      choose: (d) => {
        asked.push(d.color);
        return Promise.resolve(0);
      },
    };
    const driver = new BotDriver(primary, 0);

    expect(driver.difficulties).deep.eq(['easy', 'hard']);
    await driver.play(game);

    expect(mediumBot.getWaitingFor()).is.undefined;
    expect(asked).is.not.empty;
    expect(asked.every((c) => c === 'blue')).is.true;
  });

  it('gates advisor mode to single-human tables (solo or human vs bots) and blocks multi-human tables', async () => {
    const model = new ServiceModel('http://model', fakeService(0, []));
    const driver = new BotDriver(model, 0);

    const soloHuman = new Player('alice', 'red', false, 0, 'p-red-solo-adv');
    const soloGame = Game.newInstance('g-solo-adv', [soloHuman], soloHuman.id, 's-solo-adv', {trainAi: true}, new SeededRandom(0.5));
    expect(driver.advises(soloGame)).is.true;

    const alice = new Player('alice', 'red', false, 0, 'p-red-multi-adv');
    const bob = new Player('bob', 'green', false, 0, 'p-green-multi-adv');
    const bot = new Player('tmbot 1', 'blue', false, 0, 'p-blue-multi-adv');
    const multiGame = Game.newInstance('g-multi-adv', [alice, bob, bot], alice.id, 's-multi-adv', {trainAi: true}, new SeededRandom(0.5));
    expect(driver.advises(multiGame)).is.false;
    expect(await driver.suggest(alice)).is.undefined;
  });

  it('keeps advisor suggestions invariant to hidden opponent hands and unseen deck order', async () => {
    const [game, human, opp] = testGame(2, {trainAi: true});
    // Seat opponent as a bot so single-human advisor mode is active.
    (opp as {name: string}).name = 'tmbot 1';
    game.generation = 3;
    game.phase = Phase.ACTION;
    human.megaCredits = 30;
    human.cardsInHand = [new Sponsors(), new Asteroid(), new Fish()];
    opp.cardsInHand = [new EarthCatapult(), new LargeConvoy()];
    human.takeAction();

    const onnx = new OnnxModel(path.join('ml', 'models', 'v2-ppo-val'));
    const observedBefore: Array<BotDecision> = [];
    const spyBefore: IModel = {
      description: 'spy-before',
      name: 'spy-before',
      choose: (d) => {
        observedBefore.push(d);
        return onnx.choose(d);
      },
    };
    const first = await new BotDriver(spyBefore, 0).suggest(human);
    expect(first).is.not.undefined;

    // Mutate only hidden state (opponent hand contents & unseen project deck order), preserving hand size.
    opp.cardsInHand = [new Asteroid(), new Sponsors()];
    game.projectDeck.drawPile.reverse();

    const observedAfter: Array<BotDecision> = [];
    const spyAfter: IModel = {
      description: 'spy-after',
      name: 'spy-after',
      choose: (d) => {
        observedAfter.push(d);
        return onnx.choose(d);
      },
    };
    const second = await new BotDriver(spyAfter, 0).suggest(human);
    expect(second).is.not.undefined;

    expect(observedAfter.map((d) => d.observation)).deep.eq(observedBefore.map((d) => d.observation));
    expect(second!.response).deep.eq(first!.response);
    expect(second!.steps).deep.eq(first!.steps);
  });
});
