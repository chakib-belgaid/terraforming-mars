import {expect} from 'chai';
import {BoardName} from '@/common/boards/BoardName';
import {Color} from '@/common/Color';
import {CardName} from '@/common/cards/CardName';
import {Tag} from '@/common/cards/Tag';
import {Units} from '@/common/Units';
import {Payment} from '@/common/inputs/Payment';
import {CardTable} from '@/server/bots/CardTable';
import {
  ADJACENT, AWARD_FEATURES, CHOICE_FEATURES, GLOBAL_FEATURES, MAX_HAND, MAX_PLAYERS, PLAYER_FEATURES, SPACE_BONUS,
  SPACE_COORDS, TARGET, TILE_CITY,
  bucket, choiceSkeleton, encodeChoices, encodeDecision, encodeState, promptId, spaceIndex,
} from '@/server/bots/Encoder';
import {Observation, PublicPlayer} from '@/server/harness/Observation';
import {ChoiceView} from '@/server/harness/Policy';

// The fixture of ml/tests/test_encode.py, so both test suites check the same encodings.

function player(color: Color, tableau: ReadonlyArray<string> = []): PublicPlayer {
  return {
    color, terraformRating: 20, victoryPoints: 20, stock: {...Units.EMPTY}, production: {...Units.EMPTY},
    steelValue: 2, titaniumValue: 3, tags: {[Tag.SPACE]: 1}, tableau: tableau.map((name) => ({name, resources: 0})),
    handSize: 1, passed: false, colonies: 0, fleetSize: 1,
  };
}

const OBSERVATION: Observation = {
  generation: 3, phase: 'action', temperature: -20, oxygen: 2, oceans: 1, venus: 0, deckSize: 150,
  players: [player('red', ['Comet']), player('blue')],
  hand: ['Asteroid'], preludes: [],
  board: [{space: '05', tile: 'CITY', owner: 'blue'}],
  milestones: [{name: 'Mayor', claimedBy: 'red'}],
  awards: [{name: 'Banker', fundedBy: undefined, scores: [3, 5]}],
  rulingParty: undefined,
};

const TABLE = new CardTable([{name: 'Asteroid'}, {name: 'Comet'}]);

describe('Encoder', () => {
  it('hashes names to the same buckets as Python', () => {
    // Values from ml/tmbot/encode.py `bucket`.
    expect(bucket('Take your next action', 256)).eq(2);
    expect(bucket('Mayor', 256)).eq(109);
    expect(bucket('Banker', 4096)).eq(3921);
    expect(bucket('Play project card|projectCard', 4096)).eq(2815);
  });

  it('maps space ids', () => {
    expect(spaceIndex('05')).eq(5);
    expect(spaceIndex('m05')).eq(105);
    expect(spaceIndex('weird')).eq(114);
    expect(spaceIndex('999')).eq(159);
  });

  it('drops specifics from choice kinds', () => {
    const a = choiceSkeleton('Play project card > Asteroid [megacredits:14]', {type: 'or', response: {type: 'projectCard'}});
    const b = choiceSkeleton('Play project card > Comet [megacredits:21]', {type: 'or', response: {type: 'projectCard'}});
    expect(a).eq('Play project card|projectCard');
    expect(b).eq(a);
    expect(choiceSkeleton('Fund an award (8 M€) > Banker', {type: 'or', response: {type: 'or', response: {type: 'option'}}}))
      .eq('Fund an award (# M€)|Banker');
    // Python's \d also matches digits outside 0-9.
    expect(choiceSkeleton('Fund an award (٨ M€) > Banker', {type: 'or', response: {type: 'option'}}))
      .eq('Fund an award (# M€)|Banker');
    expect(choiceSkeleton('Sell patents > cards (one at a time)', undefined)).eq('Sell patents|deferred');
  });

  it('ids prompts without their numbers', () => {
    expect(promptId('Select 2 card(s) to keep')).eq(76);
    expect(promptId('cards 3 of 7: pick another')).eq(bucket('cards: pick another', 256));
  });

  it('encodes state shapes and owners', () => {
    const state = encodeState(TABLE, OBSERVATION);

    expect(state.globals.dims).deep.eq([GLOBAL_FEATURES]);
    expect(state.players.dims).deep.eq([MAX_PLAYERS, PLAYER_FEATURES]);
    expect(Array.from(state.player_mask.data)).deep.eq([1, 1, 0, 0, 0]);
    expect(state.hand.dims).deep.eq([MAX_HAND]);
    expect(state.hand.data[0]).eq(TABLE.id('Asteroid'));
    expect(state.tableau.data[0]).eq(TABLE.id('Comet'));
    expect(state.board_tile.data[5]).eq(TILE_CITY);
    expect(state.board_owner.data[5]).eq(2); // the first opponent
    expect(state.milestone_owner.data[0]).eq(1); // the observer
    expect(state.award_features.dims).deep.eq([8, AWARD_FEATURES]);
    expect(state.award_features.data[0]).eq(Math.fround(0.15));
    expect(state.award_features.data[1]).eq(Math.fround(0.25));
  });

  it('encodes cards, payments and spaces of choices', () => {
    const choices: ReadonlyArray<ChoiceView> = [
      {label: 'Pass for this generation', response: {type: 'or', index: 0, response: {type: 'option'}}},
      {label: 'Play project card > Asteroid [megacredits:14]', response: {
        type: 'or', index: 1, response: {type: 'projectCard', card: CardName.ASTEROID, payment: Payment.of({megacredits: 14})},
      }},
      {label: 'space 05', response: {type: 'space', spaceId: '05'}},
      {label: 'Sell patents > cards (one at a time)', response: undefined},
    ];
    const encoded = encodeChoices(TABLE, choices);

    expect(encoded.numeric.dims).deep.eq([4, CHOICE_FEATURES]);
    expect(encoded.cards.data[4]).eq(TABLE.id('Asteroid'));
    expect(encoded.numeric.data[CHOICE_FEATURES]).eq(Math.fround(14 / 20));
    expect(encoded.numeric.data[2 * CHOICE_FEATURES + SPACE_COORDS]).eq(1); // names a space
    expect(encoded.numeric.data.subarray(3 * CHOICE_FEATURES).some((x) => x !== 0)).is.true;
    expect(new Set(encoded.kind.data).size).eq(4);
  });

  it('encodes targeted players and space facts', () => {
    const choices: ReadonlyArray<ChoiceView> = [
      {label: 'player blue', response: {type: 'player', player: 'blue'}},
      {label: 'delegate NEUTRAL', response: {type: 'delegate', player: 'NEUTRAL'}},
      {label: 'space 05', response: {type: 'space', spaceId: '05'}},
    ];
    const spaces = {'05': {
      type: 'land', bonus: ['STEEL', 'STEEL'],
      adjacent: {ocean: 2, greenery: 0, city: 0, otherTile: 0, mine: 1, opponents: 0, emptyLand: 3},
    }};
    const numeric = encodeChoices(TABLE, choices, {colors: ['red', 'blue'], spaces}).numeric.data;

    expect(numeric[TARGET + 1]).eq(1); // the first opponent
    expect(numeric[CHOICE_FEATURES + TARGET + MAX_PLAYERS]).eq(1);
    expect(numeric[2 * CHOICE_FEATURES + SPACE_BONUS + 1]).eq(1); // two steel bonuses
    expect(numeric[2 * CHOICE_FEATURES + ADJACENT]).eq(Math.fround(2 / 6));
  });

  it('names and shapes inputs as the exported model', () => {
    const inputs = encodeDecision(TABLE, {
      prompt: 'Take your next action',
      choices: [{label: 'Pass for this generation', response: {type: 'option'}}, {label: 'space 05', response: {type: 'space', spaceId: '05'}}],
      observation: OBSERVATION,
    });

    expect(Object.keys(inputs)).deep.eq([
      'state_globals', 'state_players', 'state_player_mask', 'state_hand', 'state_preludes', 'state_pending',
      'state_tableau', 'state_tableau_resources', 'state_tableau_tapped', 'state_board_tile', 'state_board_owner',
      'state_board_coords', 'state_milestones', 'state_milestone_owner', 'state_milestone_features', 'state_awards',
      'state_award_owner', 'state_award_features', 'state_colonies', 'state_colony_features', 'state_parties',
      'choice_kind', 'choice_cards', 'choice_colony', 'choice_entity_name', 'choice_numeric', 'prompt', 'choice_mask',
    ]);
    expect(inputs.state_players.dims).deep.eq([1, MAX_PLAYERS, PLAYER_FEATURES]);
    expect(inputs.choice_numeric.dims).deep.eq([1, 2, CHOICE_FEATURES]);
    expect(inputs.prompt.type).eq('int32');
    expect(Array.from(inputs.prompt.data)).deep.eq([2]);
    expect(Array.from(inputs.choice_mask.data)).deep.eq([1, 1]);
  });

  it('matches Terra Cimmeria BoardName in its dedicated board slot rather than other', () => {
    const state = encodeState(TABLE, {...OBSERVATION, boardName: BoardName.TERRA_CIMMERIA});
    const boardOneHot = Array.from(state.globals.data.slice(GLOBAL_FEATURES - 9));
    expect(boardOneHot[6]).eq(1);
    expect(boardOneHot[8]).eq(0);
  });
});
