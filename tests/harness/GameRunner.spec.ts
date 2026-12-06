import {expect} from 'chai';
import {DEFAULT_EXPANSIONS} from '@/common/cards/GameModule';
import {GameOptions} from '@/server/game/GameOptions';
import {GameResult, gameWinners, playerResult, runGame} from '@/server/harness/GameRunner';
import {Decision, RandomPolicy} from '@/server/harness/Policy';
import {Observation} from '@/server/harness/Observation';
import {testGame} from '../TestGame';

function play(seed: number, expansions: Partial<GameOptions['expansions']> = {}, onDecision?: (d: Decision, c: number) => void): Promise<GameResult> {
  return runGame(
    {seed, gameOptions: {expansions: {...DEFAULT_EXPANSIONS, ...expansions}}},
    [new RandomPolicy(seed * 31), new RandomPolicy(seed * 31 + 1)],
    onDecision);
}

describe('GameRunner', () => {
  it('plays random base games to the end', async () => {
    for (let seed = 1; seed <= 10; seed++) {
      const result = await play(seed);

      expect(result.abandonReason, `seed ${seed}`).is.undefined;
      expect(result.finished).is.true;
      expect(result.rejections).is.empty;
      expect(result.winners).is.not.empty;
    }
  }).timeout(20000);

  it('plays random games with expansions to the end', async () => {
    const expansions = {prelude: true, venus: true, colonies: true, turmoil: true, promo: true};
    for (let seed = 1; seed <= 5; seed++) {
      const result = await play(seed, expansions);

      expect(result.abandonReason, `seed ${seed}`).is.undefined;
      expect(result.finished).is.true;
    }
  }).timeout(20000);

  it('replays the same game from the same seed', async () => {
    const first: Array<string> = [];
    const second: Array<string> = [];
    const a = await play(7, {}, (decision, choice) => first.push(decision.choices[choice].label));
    const b = await play(7, {}, (decision, choice) => second.push(decision.choices[choice].label));

    expect(second).deep.eq(first);
    expect(b.players).deep.eq(a.players);
  });

  it('plays different games from different seeds', async () => {
    const a = await play(1);
    const b = await play(2);

    expect(b.players).not.deep.eq(a.players);
  });

  it('abandons games that run too long', async () => {
    const result = await runGame({seed: 1, maxGenerations: 1}, [new RandomPolicy(1), new RandomPolicy(2)]);

    expect(result.finished).is.false;
    expect(result.abandonReason).eq('Exceeded 1 generations');
  });

  it('includes the player view when observing', async () => {
    let observation: unknown;
    await runGame({seed: 3, observe: 'full', maxDecisions: 1}, [new RandomPolicy(1), new RandomPolicy(2)], (decision) => {
      observation = decision.observation;
    });

    expect(observation).to.have.property('thisPlayer');
  });

  it('includes a compact view that hides opponents\' hands', async () => {
    const observations: Array<Observation> = [];
    await runGame({seed: 3, observe: true, maxDecisions: 60}, [new RandomPolicy(1), new RandomPolicy(2)], (decision) => {
      observations.push(decision.observation as Observation);
    });
    const observation = observations[observations.length - 1];

    expect(observation.players).has.length(2);
    expect(observation.hand).has.length(observation.players[0].handSize);
    expect(JSON.stringify(observation)).has.length.lessThan(10000);
  });

  it('uses solo win criteria in gameWinners for solo games', () => {
    const [soloLoss, lossPlayer] = testGame(1, {}, '-gr-solo-loss');
    expect(gameWinners(soloLoss, [playerResult(lossPlayer)])).deep.eq([]);

    const [soloWin, winPlayer] = testGame(1, {soloTR: true}, '-gr-solo-win');
    winPlayer.setTerraformRating(63);
    expect(gameWinners(soloWin, [playerResult(winPlayer)])).deep.eq([winPlayer.color]);
  });
});
