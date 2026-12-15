import {expect} from 'chai';
import {BoardName} from '@/common/boards/BoardName';
import {Color} from '@/common/Color';
import {CardName} from '@/common/cards/CardName';
import {Tag} from '@/common/cards/Tag';
import {Units} from '@/common/Units';
import {Payment} from '@/common/inputs/Payment';
import {CardTable} from '@/server/bots/CardTable';
import {
  ADJACENT, AWARD_FEATURES, AWARD_V4, AWARD_V4_STATE_OFFSET, BOARD_OFFSET, CHOICE_FEATURES, ENDGAME_OFFSET,
  GLOBAL_FEATURES, MA_CONTEXT, MAP_SUMMARY_OFFSET, MAX_HAND, MAX_PLAYERS, PLAYER_FEATURES, SPACE_BONUS,
  SPACE_COORDS, SPACE_TWO_HOP, TARGET, TILE_CITY,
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

  // The slots are inputs of trained models, so a board keeps its slot when it is renamed.
  const OTHER_BOARD = 8;
  const boardSlots: ReadonlyArray<{board: BoardName, formerly: string, slot: number}> = [
    {board: BoardName.THARSIS, formerly: 'tharsis', slot: 0},
    {board: BoardName.HELLAS, formerly: 'hellas', slot: 1},
    {board: BoardName.ELYSIUM, formerly: 'elysium', slot: 2},
    {board: BoardName.ARABIA_TERRA, formerly: 'arabia terra', slot: 3},
    {board: BoardName.VASTITAS_BOREALIS_FAN, formerly: 'vastitas borealis', slot: 4},
    {board: BoardName.AMAZONIS_PLANITIA, formerly: 'amazonis planitia', slot: 5},
    {board: BoardName.TERRA_CIMMERIA_FAN, formerly: 't. cimmeria', slot: 6},
    {board: BoardName.UTOPIA_PLANITIA, formerly: 'utopia planitia', slot: 7},
    {board: BoardName.VASTITAS_BOREALIS, formerly: 'vastitas borealis nova', slot: OTHER_BOARD},
    {board: BoardName.TERRA_CIMMERIA, formerly: 'terra cimmeria nova', slot: OTHER_BOARD},
    {board: BoardName.AMAZONIS_PLANITIA_FAN, formerly: 'amazonis p.', slot: OTHER_BOARD},
    {board: BoardName.HOLLANDIA, formerly: 'Hollandia', slot: OTHER_BOARD},
  ];
  for (const {board, formerly, slot} of boardSlots) {
    it(`encodes ${board} in board slot ${slot} under its current and former names`, () => {
      for (const boardName of [board, formerly]) {
        const state = encodeState(TABLE, {...OBSERVATION, boardName});
        const boardOneHot = Array.from(state.globals.data.slice(BOARD_OFFSET, BOARD_OFFSET + OTHER_BOARD + 1));
        expect(boardOneHot.indexOf(1)).eq(slot);
        expect(boardOneHot.filter((x) => x !== 0)).deep.eq([1]);
      }
    });
  }

  it('encodes v4 award tie fix, 2p/3p margins, categories, and opponent catch-up projection', () => {
    const me: PublicPlayer = {
      ...player('red'),
      production: {...Units.EMPTY, heat: 1, energy: 0},
    };
    const opp1: PublicPlayer = {
      ...player('blue'),
      production: {...Units.EMPTY, heat: 5, energy: 2},
    };
    const opp2: PublicPlayer = {
      ...player('green'),
      production: {...Units.EMPTY, heat: 0, energy: 0},
    };

    // 2p tied 0-0 and 5-5 awards must NOT set is_leading = 1; strict lead must.
    const obs2p: Observation = {
      ...OBSERVATION,
      players: [me, opp1],
      awards: [
        {name: 'Banker', fundedBy: undefined, scores: [0, 0]},
        {name: 'Miner', fundedBy: undefined, scores: [5, 5]},
        {name: 'Thermalist', fundedBy: undefined, scores: [12, 10]},
      ],
    };
    const state2p = encodeState(TABLE, obs2p);
    const af = state2p.award_features.data;

    // 0-0 tie: is_leading = 0, relLead = 0, isTied = 1, is2p = 1, Banker category = PRODUCTION (1)
    expect(af[MAX_PLAYERS + 1]).eq(0);
    expect(af[AWARD_V4_STATE_OFFSET]).eq(0);
    expect(af[AWARD_V4_STATE_OFFSET + 1]).eq(1);
    expect(af[AWARD_V4_STATE_OFFSET + 2]).eq(1);
    expect(af[AWARD_V4_STATE_OFFSET + 3]).eq(0);
    expect(af[AWARD_V4_STATE_OFFSET + 9 + 1]).eq(1);

    // 5-5 tie: is_leading = 0, isTied = 1, Miner category = STOCK (2)
    const row1 = AWARD_FEATURES;
    expect(af[row1 + MAX_PLAYERS + 1]).eq(0);
    expect(af[row1 + AWARD_V4_STATE_OFFSET + 1]).eq(1);
    expect(af[row1 + AWARD_V4_STATE_OFFSET + 9 + 2]).eq(1);

    // Thermalist 12 vs 10: strictly leading now, but trailing heat+energy prod (1 vs 7) -> negative projectedLead
    const row2 = 2 * AWARD_FEATURES;
    expect(af[row2 + MAX_PLAYERS + 1]).eq(1);
    expect(af[row2 + AWARD_V4_STATE_OFFSET]).eq(Math.fround(2 / 12));
    expect(af[row2 + AWARD_V4_STATE_OFFSET + 1]).eq(0);
    expect(af[row2 + AWARD_V4_STATE_OFFSET + 7]).lessThan(0);
    expect(af[row2 + AWARD_V4_STATE_OFFSET + 8]).eq(0);

    // 3p award choice: is2p = 0, secondPlaceMargin = 8 - 6 = +2, milestone tie still keeps lead >= 0
    const obs3p: Observation = {
      ...OBSERVATION,
      players: [me, opp1, opp2],
      milestones: [{name: 'Mayor', claimedBy: undefined, scores: [3, 3, 1], canClaim: true}],
      awards: [{name: 'Thermalist', fundedBy: undefined, scores: [8, 10, 6]}],
      awardFundingCost: 8,
    };
    const choices: ReadonlyArray<ChoiceView> = [
      {label: 'Claim a milestone > Mayor', response: {type: 'option'}},
      {label: 'Fund an award (8 M€) > Thermalist', response: {type: 'option'}},
    ];
    const encoded = encodeDecision(TABLE, {prompt: 'Take your next action', choices, observation: obs3p});
    const num = encoded.choice_numeric.data;
    // Claim milestone tie keeps is_leading = 1
    expect(num[MA_CONTEXT + 4]).eq(1);
    // Fund award trailing 8 vs [10, 6]: is_leading = 0, is2p = 0, secondPlaceMargin = +2/20, STOCK category = 1
    const c1 = CHOICE_FEATURES;
    expect(num[c1 + MA_CONTEXT + 4]).eq(0);
    expect(num[c1 + AWARD_V4 + 1]).eq(0);
    expect(num[c1 + AWARD_V4 + 2]).eq(0);
    expect(num[c1 + AWARD_V4 + 3]).eq(Math.fround(2 / 20));
    expect(num[c1 + AWARD_V4 + 5]).lessThan(0);
    expect(num[c1 + AWARD_V4 + 6]).lessThan(0);
    expect(num[c1 + AWARD_V4 + 8 + 2]).eq(1);
  });

  it('encodes v4 mapSummary, space twoHop, and endgame hand-vs-budget features', () => {
    // Missing mapSummary defaults cleanly to zeros
    const withoutMap = encodeState(TABLE, OBSERVATION).globals.data;
    expect(Array.from(withoutMap.slice(MAP_SUMMARY_OFFSET, MAP_SUMMARY_OFFSET + 11))).deep.eq(new Array(11).fill(0));

    // Populated mapSummary and final-gen hoarding hand (9 cards vs 1 card)
    const hoardingPlayer: PublicPlayer = {
      ...player('red'),
      handSize: 9,
      stock: {...Units.EMPTY, megacredits: 10},
      production: {...Units.EMPTY, megacredits: 0},
    };
    const leanPlayer: PublicPlayer = {
      ...hoardingPlayer,
      handSize: 1,
    };
    const baseFinal: Observation = {
      ...OBSERVATION,
      generation: 10,
      temperature: 8,
      oxygen: 14,
      oceans: 9,
      mapSummary: {
        emptyLand: 20, totalLand: 50, legalCityCount: 15, bestCityAdjGreenery: 3, citySpots2PlusGreenery: 4,
        bestCityAdjEmpty: 5, bestCityAdjOcean: 2, openSlotsMyCities: 6, openSlotsOppCities: 9,
        bestGreeneryNetCityVp: 2, myCityVp: 8, bestOppCityVp: 4,
      },
    };
    const gHoard = encodeState(TABLE, {...baseFinal, players: [hoardingPlayer, player('blue')]}).globals.data;
    const gLean = encodeState(TABLE, {...baseFinal, players: [leanPlayer, player('blue')]}).globals.data;

    expect(gHoard[MAP_SUMMARY_OFFSET]).eq(Math.fround(20 / 50));
    expect(gHoard[MAP_SUMMARY_OFFSET + 1]).eq(Math.fround(15 / 50));
    expect(gHoard[MAP_SUMMARY_OFFSET + 2]).eq(Math.fround(3 / 6));
    expect(gHoard[MAP_SUMMARY_OFFSET + 8]).eq(Math.fround(2 / 3));
    expect(gHoard[MAP_SUMMARY_OFFSET + 9]).eq(Math.fround(8 / 20));
    // Final gen: estGensLeftP = 0 -> isFinalGen = 1, isNearEndgame = 1, is2pGame = 1
    expect(gHoard[ENDGAME_OFFSET]).eq(0);
    expect(gHoard[ENDGAME_OFFSET + 1]).eq(1);
    expect(gHoard[ENDGAME_OFFSET + 2]).eq(1);
    expect(gHoard[ENDGAME_OFFSET + 3]).eq(1);
    // Hoarding hand spikes handToBudget and excessHand compared to lean hand
    expect(gHoard[ENDGAME_OFFSET + 5]).greaterThan(gLean[ENDGAME_OFFSET + 5]);
    expect(gHoard[ENDGAME_OFFSET + 6]).greaterThan(gLean[ENDGAME_OFFSET + 6]);

    // Empty-player guard (e.g. blank ONNX trace observation) stays finite and zero
    const gEmpty = encodeState(TABLE, {...OBSERVATION, players: []}).globals.data;
    expect(gEmpty[ENDGAME_OFFSET + 3]).eq(0);
    expect(gEmpty[ENDGAME_OFFSET + 4]).eq(0);
    expect(gEmpty[ENDGAME_OFFSET + 5]).eq(0);
    expect(gEmpty[ENDGAME_OFFSET + 6]).eq(0);

    // Space twoHop features in choice_numeric
    const spaces = {'05': {
      type: 'land', bonus: [],
      adjacent: {ocean: 0, greenery: 1, city: 0, otherTile: 0, mine: 0, opponents: 0, emptyLand: 4},
      twoHop: {
        isLegalCity: 1 as const,
        adjLegalCitySpots: 3,
        adjBlockedHighVpCitySpots: 1,
        adjCityBlockedByMine: 2,
        twoHopMyCity: 2,
        twoHopOppCity: 1,
        twoHopGreenery: 4,
      },
    }};
    const num = encodeChoices(TABLE, [{label: 'space 05', response: {type: 'space', spaceId: '05'}}], {spaces}).numeric.data;
    expect(num[SPACE_TWO_HOP]).eq(1);
    expect(num[SPACE_TWO_HOP + 1]).eq(Math.fround(3 / 6));
    expect(num[SPACE_TWO_HOP + 2]).eq(Math.fround(1 / 6));
    expect(num[SPACE_TWO_HOP + 3]).eq(Math.fround(2 / 6));
    expect(num[SPACE_TWO_HOP + 4]).eq(Math.fround(2 / 6));
    expect(num[SPACE_TWO_HOP + 5]).eq(Math.fround(1 / 6));
    expect(num[SPACE_TWO_HOP + 6]).eq(Math.fround(4 / 12));
  });
});
