import {expect} from 'chai';
import {InputResponse} from '@/common/inputs/InputResponse';
import {HEAT_FOR_TEMPERATURE} from '@/common/constants';
import {Ask, Choice, decide, expand} from '@/server/harness/Choices';
import {IGame} from '@/server/IGame';
import {OrOptions} from '@/server/inputs/OrOptions';
import {SelectOption} from '@/server/inputs/SelectOption';
import {SelectSpace} from '@/server/inputs/SelectSpace';
import {SelectCard} from '@/server/inputs/SelectCard';
import {SelectAmount} from '@/server/inputs/SelectAmount';
import {GainResources} from '@/server/inputs/GainResources';
import {AndOptions} from '@/server/inputs/AndOptions';
import {PlayerInput} from '@/server/PlayerInput';
import {message} from '@/server/logs/MessageBuilder';
import {StormCraftIncorporated} from '@/server/cards/colonies/StormCraftIncorporated';
import {SelectProjectCardToPlay} from '@/server/inputs/SelectProjectCardToPlay';
import {Psychrophiles} from '@/server/cards/prelude/Psychrophiles';
import {Decomposers} from '@/server/cards/base/Decomposers';
import {SoilEnrichment} from '@/server/cards/promo/SoilEnrichment';
import {Dirigibles} from '@/server/cards/venusNext/Dirigibles';
import {StratosphericBirds} from '@/server/cards/venusNext/StratosphericBirds';
import {testGame} from '../TestGame';
import {TestPlayer} from '../TestPlayer';

/* Answers each decision by choosing, in turn, the label in `labels`. */
function scripted(labels: Array<string>): Ask {
  return async (_prompt, choices) => {
    const label = labels.shift();
    const index = choices.findIndex((choice) => choice.label === label);
    if (index === -1) {
      throw new Error(`No choice ${label} among ${choices.map((choice) => choice.label).join(' | ')}`);
    }
    return index;
  };
}

function responses(choices: ReadonlyArray<Choice>): Array<InputResponse | undefined> {
  return choices.map((choice) => choice.response);
}

describe('Choices', () => {
  let game: IGame;
  let player: TestPlayer;

  beforeEach(() => {
    [game, player] = testGame(1);
  });

  it('flattens OrOptions into one choice per answer', () => {
    const [a, b] = game.board.getAvailableSpacesOnLand(player);
    const input = new OrOptions(
      new SelectOption('Pass'),
      new SelectSpace('Place city', [a, b]));

    const choices = expand(input, player);

    expect(choices.map((choice) => choice.label)).deep.eq(['Pass', `Place city > space ${a.id}`, `Place city > space ${b.id}`]);
    expect(responses(choices)).deep.eq([
      {type: 'or', index: 0, response: {type: 'option'}},
      {type: 'or', index: 1, response: {type: 'space', spaceId: a.id}},
      {type: 'or', index: 1, response: {type: 'space', spaceId: b.id}},
    ]);
  });

  it('lists every allowed subset of a small card selection', () => {
    const cards = game.projectDeck.drawN(game, 3);
    const input = new SelectCard('Buy', 'Buy', cards, {min: 0, max: 2});

    expect(expand(input, player)).has.length(1 + 3 + 3);
  });

  it('picks from a large card selection one card at a time', async () => {
    const cards = game.projectDeck.drawN(game, 10);
    const input = new SelectCard('Keep', 'Keep', cards, {min: 0, max: 10});

    expect(expand(input, player)).has.length(1);
    const response = await decide(input, player, scripted([`add ${cards[3].name}`, `add ${cards[0].name}`, 'done']));

    expect(response).deep.eq({type: 'card', cards: [cards[3].name, cards[0].name]});
  });

  it('does not offer excluded answers', async () => {
    const input = new SelectAmount('Amount', 'Save', 0, 2);
    const excluded = new Set([JSON.stringify({type: 'amount', amount: 1})]);

    const response = await decide(input, player, async (_prompt, choices) => {
      expect(choices.map((choice) => choice.label)).deep.eq(['amount 0', 'amount 2']);
      return 1;
    }, undefined, excluded);

    expect(response).deep.eq({type: 'amount', amount: 2});
  });

  it('only offers resource splits that GainResources accepts', () => {
    const fresh = () => new GainResources(player, 2, '');
    const choices = expand(fresh(), player);

    expect(choices).has.length(21);
    for (const choice of choices) {
      expect(() => fresh().process(choice.response as InputResponse, player), choice.label).to.not.throw();
    }
  });

  it('only offers heat mixes that Stormcraft Incorporated accepts', () => {
    const stormcraft = new StormCraftIncorporated();
    player.playedCards.push(stormcraft);
    const fresh = () => {
      player.heat = 10;
      stormcraft.resourceCount = 10;
      return stormcraft.spendHeat(player, HEAT_FOR_TEMPERATURE);
    };
    const choices = expand(fresh(), player);

    expect(choices.map((choice) => choice.label)).deep.eq([
      'heat:0 floaters:4', 'heat:2 floaters:3', 'heat:4 floaters:2', 'heat:6 floaters:1', 'heat:8 floaters:0',
    ]);
    for (const choice of choices) {
      expect(() => fresh().process(choice.response as InputResponse, player), choice.label).to.not.throw();
    }
  });

  it('leaves Soil Enrichment the microbe it removes', () => {
    const psychrophiles = new Psychrophiles();
    player.playedCards.push(psychrophiles);
    psychrophiles.resourceCount = 3;
    player.megaCredits = 2;
    const soilEnrichment = new SoilEnrichment();
    player.cardsInHand.push(soilEnrichment);
    const input = new SelectProjectCardToPlay(player, [soilEnrichment]);

    const choices = expand(input, player);

    expect(choices.map((choice) => choice.label)).deep.eq(['Soil Enrichment [megacredits:2 microbes:2]']);
    expect(() => input.process(choices[0].response as InputResponse, player)).to.not.throw();
  });

  it('spends every Psychrophiles microbe on Soil Enrichment when another card has one', () => {
    const psychrophiles = new Psychrophiles();
    const decomposers = new Decomposers();
    player.playedCards.push(psychrophiles, decomposers);
    psychrophiles.resourceCount = 3;
    decomposers.resourceCount = 1;
    player.megaCredits = 2;
    const soilEnrichment = new SoilEnrichment();
    player.cardsInHand.push(soilEnrichment);
    const input = new SelectProjectCardToPlay(player, [soilEnrichment]);

    const choices = expand(input, player);

    expect(choices.map((choice) => choice.label)).deep.eq([
      'Soil Enrichment [microbes:3]', 'Soil Enrichment [megacredits:2 microbes:2]',
    ]);
    expect(() => input.process(choices[0].response as InputResponse, player)).to.not.throw();
  });

  it('leaves Stratospheric Birds the floater it removes', () => {
    const dirigibles = new Dirigibles();
    player.playedCards.push(dirigibles);
    dirigibles.resourceCount = 3;
    player.megaCredits = 6;
    const birds = new StratosphericBirds();
    player.cardsInHand.push(birds);
    const input = new SelectProjectCardToPlay(player, [birds]);

    const choices = expand(input, player);

    expect(choices.map((choice) => choice.label)).deep.eq(['Stratospheric Birds [megacredits:6 floaters:2]']);
    expect(() => input.process(choices[0].response as InputResponse, player)).to.not.throw();
  });

  it('asks the parts of a large AndOptions in turn', async () => {
    const spaces = game.board.getAvailableSpacesOnLand(player).slice(0, 12);
    const parts: Array<PlayerInput> = [new SelectSpace('First', spaces), new SelectSpace('Second', spaces)];
    const input = new AndOptions(...parts);

    expect(expand(input, player)).has.length(1);
    const response = await decide(input, player, scripted([`space ${spaces[1].id}`, `space ${spaces[2].id}`]));

    expect(response).deep.eq({type: 'and', responses: [
      {type: 'space', spaceId: spaces[1].id},
      {type: 'space', spaceId: spaces[2].id},
    ]});
  });

  it('preserves child message metadata when flattening AndOptions', () => {
    const pay = new SelectOption(message('Pay ${0} M€', (b) => b.number(9)));
    const target = new SelectOption(message('Remove plants from ${0}', (b) => b.player(player)));
    const input = new AndOptions(pay, target);

    const choices = expand(input, player);

    expect(choices).has.length(1);
    expect(choices[0].meta).deep.eq({amount: 9, target: player.color});
  });
});
