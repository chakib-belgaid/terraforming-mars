import {expect} from 'chai';
import {expand} from '@/server/harness/Choices';
import {runGame} from '@/server/harness/GameRunner';
import {DEFAULT_WEIGHTS, HeuristicPolicy, RUSH_WEIGHTS, Valuation} from '@/server/harness/HeuristicPolicy';
import {Decision, RandomPolicy} from '@/server/harness/Policy';
import {IGame} from '@/server/IGame';
import {PlayerInput} from '@/server/PlayerInput';
import {OrOptions} from '@/server/inputs/OrOptions';
import {SelectOption} from '@/server/inputs/SelectOption';
import {SelectSpace} from '@/server/inputs/SelectSpace';
import {TileType} from '@/common/TileType';
import {MAX_TEMPERATURE} from '@/common/constants';
import {setTemperature} from '../TestingUtils';
import {testGame} from '../TestGame';
import {TestPlayer} from '../TestPlayer';

/* Runs `policy` on `input` and returns the label of its pick. */
function pickLabel(policy: HeuristicPolicy, game: IGame, player: TestPlayer, input: PlayerInput): string {
  const choices = expand(input, player);
  const decision: Decision = {
    gameId: game.id,
    step: 0,
    generation: game.generation,
    phase: game.phase,
    color: player.color,
    prompt: '',
    choices: choices.map((choice) => ({label: choice.label, response: choice.response})),
  };
  return choices[policy.choose(decision, {game, player, input, choices})].label;
}

describe('HeuristicPolicy', () => {
  let game: IGame;
  let player: TestPlayer;

  beforeEach(() => {
    [game, player] = testGame(2);
  });

  it('beats random play', async () => {
    for (let seed = 1; seed <= 10; seed++) {
      const result = await runGame({seed}, [new HeuristicPolicy(seed), new RandomPolicy(seed)]);

      expect(result.winners, `seed ${seed}`).deep.eq([result.players[0].color]);
    }
  }).timeout(20000);

  it('values production less as the game ends', () => {
    const early = new Valuation(game, player).production('megacredits');
    setTemperature(game, MAX_TEMPERATURE - 2);
    const late = new Valuation(game, player).production('megacredits');

    expect(late).lessThan(early);
  });

  it('converts heat rather than passing while temperature can rise', () => {
    const input = new OrOptions(
      new SelectOption('Pass for this generation'),
      new SelectOption('Convert 8 heat into temperature'));

    expect(pickLabel(new HeuristicPolicy(), game, player, input)).eq('Convert 8 heat into temperature');
  });

  it('places greenery next to its own city', () => {
    const [city, ...rest] = game.board.getAvailableSpacesOnLand(player);
    game.simpleAddTile(player, city, {tileType: TileType.CITY});
    const neighbor = game.board.getAdjacentSpaces(city).find((space) => rest.includes(space));
    const far = rest.find((space) => !game.board.getAdjacentSpaces(city).includes(space) && space.bonus.length === 0);
    if (neighbor === undefined || far === undefined) {
      throw new Error('board has no suitable spaces');
    }
    const input = new SelectSpace('Select space for greenery tile', [far, neighbor]);

    expect(pickLabel(new HeuristicPolicy(), game, player, input)).eq(`space ${neighbor.id}`);
  });

  it('supports the RUSH_WEIGHTS preset with higher terraforming tempo than DEFAULT_WEIGHTS', async () => {
    const defVal = new Valuation(game, player, DEFAULT_WEIGHTS);
    const rushVal = new Valuation(game, player, RUSH_WEIGHTS);
    expect(rushVal.globalStep('temperature', 1)).greaterThan(defVal.globalStep('temperature', 1));

    const result = await runGame({seed: 7}, [
      new HeuristicPolicy(7, 0, RUSH_WEIGHTS),
      new RandomPolicy(7),
    ]);
    expect(result.finished).is.true;
    expect(result.winners).deep.eq([result.players[0].color]);
  }).timeout(10000);
});
