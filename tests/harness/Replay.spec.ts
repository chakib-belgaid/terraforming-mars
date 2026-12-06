import {expect} from 'chai';
import {InputResponse} from '@/common/inputs/InputResponse';
import {Payment} from '@/common/inputs/Payment';
import {CardName} from '@/common/cards/CardName';
import {replay, ReplayedDecision, sameResponse} from '@/server/harness/Replay';
import {IGame} from '@/server/IGame';
import {OrOptions} from '@/server/inputs/OrOptions';
import {SelectOption} from '@/server/inputs/SelectOption';
import {SelectSpace} from '@/server/inputs/SelectSpace';
import {SelectCard} from '@/server/inputs/SelectCard';
import {SelectAmount} from '@/server/inputs/SelectAmount';
import {GainResources} from '@/server/inputs/GainResources';
import {SelectInitialCards} from '@/server/inputs/SelectInitialCards';
import {Game} from '@/server/Game';
import {Player} from '@/server/Player';
import {SeededRandom} from '@/common/utils/Random';
import {cast} from '@/common/utils/utils';
import {testGame} from '../TestGame';
import {TestPlayer} from '../TestPlayer';

function picked(decisions: ReadonlyArray<ReplayedDecision>): Array<string> {
  return decisions.map((decision) => decision.choices[decision.choice].label);
}

describe('Replay', () => {
  let game: IGame;
  let player: TestPlayer;

  beforeEach(() => {
    [game, player] = testGame(1);
  });

  it('finds the choice that sends the answer', async () => {
    const [a, b] = game.board.getAvailableSpacesOnLand(player);
    const input = new OrOptions(new SelectOption('Pass'), new SelectSpace('Place', [a, b]));
    const answer: InputResponse = {type: 'or', index: 1, response: {type: 'space', spaceId: b.id}};

    const decisions = await replay(input, player, answer);

    expect(decisions).has.length(1);
    expect(picked(decisions ?? [])).deep.eq([`Place > space ${b.id}`]);
  });

  it('matches payments listing unspent resources, and cards in any order', () => {
    expect(sameResponse(
      {type: 'projectCard', card: CardName.ALGAE, payment: Payment.of({megacredits: 10})},
      {type: 'projectCard', card: CardName.ALGAE, payment: {...Payment.EMPTY, megacredits: 10}})).is.true;
    expect(sameResponse(
      {type: 'projectCard', card: CardName.ALGAE, payment: Payment.of({megacredits: 10})},
      {type: 'projectCard', card: CardName.ALGAE, payment: Payment.of({megacredits: 8, steel: 1})})).is.false;
    expect(sameResponse(
      {type: 'card', cards: [CardName.ALGAE, CardName.BIRDS]},
      {type: 'card', cards: [CardName.BIRDS, CardName.ALGAE]})).is.true;
  });

  it('follows cards picked one at a time, then stops', async () => {
    const cards = game.projectDeck.drawN(game, 10);
    const input = new SelectCard('Buy', undefined, cards, {min: 0, max: 10});
    const answer: InputResponse = {type: 'card', cards: [cards[7].name, cards[2].name]};

    const decisions = await replay(input, player, answer);

    expect(picked(decisions ?? [])).deep.eq([`add ${cards[7].name}`, `add ${cards[2].name}`, 'done']);
  });

  it('adds resources one at a time when there are too many splits to list', async () => {
    const input = new GainResources(player, 5, '');
    const amounts = [2, 0, 0, 3, 0, 0];
    const answer: InputResponse = {type: 'and', responses: amounts.map((amount) => ({type: 'amount', amount}))};

    const decisions = await replay(input, player, answer);

    expect(picked(decisions ?? [])).deep.eq(['add Megacredits', 'add Megacredits', 'add Plants', 'add Plants', 'add Plants']);
  });

  it('replays the initial selection part by part', async () => {
    const human = new Player('human', 'red', false, 0, 'p-red-replay');
    const other = new Player('other', 'blue', false, 0, 'p-blue-replay');
    Game.newInstance('g-replay', [human, other], human.id, 's-replay', {}, new SeededRandom(0.5));
    const input = cast(human.getWaitingFor(), SelectInitialCards);
    const corporation = human.dealtCorporationCards[1].name;
    const projects = human.dealtProjectCards.slice(0, 2).map((card) => card.name);
    const answer: InputResponse = {type: 'initialCards', responses: [
      {type: 'card', cards: [corporation]},
      {type: 'card', cards: projects},
    ]};

    const decisions = await replay(input, human, answer);

    expect(picked(decisions ?? [])).deep.eq([`cards ${corporation}`, ...projects.map((name) => `add ${name}`), 'done']);
    expect(decisions?.map((d) => d.pendingCards)).deep.eq([undefined, [corporation], [corporation, projects[0]], [corporation, ...projects]]);
  });

  it('gives up on an answer no choice builds', async () => {
    const input = new SelectAmount('How many', undefined, 0, 20);

    expect(await replay(input, player, {type: 'amount', amount: 3})).is.undefined;
    expect(await replay(input, player, {type: 'amount', amount: 4})).has.length(1);
  });

  it('asks nothing when the only choice is forced', async () => {
    expect(await replay(new SelectOption('OK'), player, {type: 'option'})).deep.eq([]);
  });
});
