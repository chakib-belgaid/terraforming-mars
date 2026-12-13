import {IGame} from '@/server/IGame';
import {IPlayer} from '@/server/IPlayer';
import {PlayerInput} from '@/server/PlayerInput';
import {ICard, isIActionCard} from '@/server/cards/ICard';
import {IProjectCard} from '@/server/cards/IProjectCard';
import {isIStandardProjectCard, IStandardProjectCard} from '@/server/cards/IStandardProjectCard';
import {isICorporationCard} from '@/server/cards/corporation/ICorporationCard';
import {Behavior} from '@/server/behavior/Behavior';
import {Counter} from '@/server/behavior/Counter';
import {Countable} from '@/server/behavior/Countable';
import {Space} from '@/server/boards/Space';
import {OrOptions} from '@/server/inputs/OrOptions';
import {AndOptions} from '@/server/inputs/AndOptions';
import {SelectCard} from '@/server/inputs/SelectCard';
import {SelectCardToPlay} from '@/server/inputs/SelectCardToPlay';
import {SelectOption} from '@/server/inputs/SelectOption';
import {SelectSpace} from '@/server/inputs/SelectSpace';
import {SelectPayment} from '@/server/inputs/SelectPayment';
import {SelectAmount} from '@/server/inputs/SelectAmount';
import {SelectPlayer} from '@/server/inputs/SelectPlayer';
import {SelectResource} from '@/server/inputs/SelectResource';
import {SelectResources} from '@/server/inputs/SelectResources';
import {SelectProductionToLose} from '@/server/inputs/SelectProductionToLose';
import {InputResponse} from '@/common/inputs/InputResponse';
import {Payment} from '@/common/inputs/Payment';
import {SpendableResource} from '@/common/inputs/Spendable';
import {Units} from '@/common/Units';
import {CardType} from '@/common/cards/CardType';
import {CardResource} from '@/common/CardResource';
import {Tag} from '@/common/cards/Tag';
import {TileType} from '@/common/TileType';
import {SpaceBonus} from '@/common/boards/SpaceBonus';
import {SpaceType} from '@/common/boards/SpaceType';
import {AWARD_COSTS, MILESTONE_COST} from '@/common/constants';
import {SeededRandom} from '@/common/utils/Random';
import {asArray} from '@/common/utils/utils';
import {Choice, expand, titleText} from './Choices';
import {Decision, DecisionContext, IPolicy, seededRandom} from './Policy';

type UnitKey = keyof Units;

/** Tunable weights of the heuristic, in M€. */
export type HeuristicWeights = {
  /** Extra worth of each terraforming step, for bringing the end of the game closer. */
  tempo: number;
  /** Further worth of each terraforming step for a player ahead on points, who wants the game to end. */
  leaderTempo: number;
  /** Extra worth, per remaining generation, of a card with a repeatable action. */
  engine?: number;
  /** Most generations a card that collects VP resources is expected to collect for (8). */
  accrual?: number;
  /** Factor on the worth of titanium production (1). */
  titanium?: number;
  /** M€ taken off the worth of every standard project. */
  standardProject?: number;
  /** Further M€ taken off the city standard project. */
  citySP?: number;
  /** Extra M€ worth per remaining generation per 1 M€ of global card discount. */
  discountWeight?: number;
  /** Extra M€ worth per remaining generation for a card with a card-drawing blue action. */
  drawActionWeight?: number;
  /** Extra M€ worth per remaining generation for a card with an ongoing trigger (onCardPlayed/onTilePlaced/onResourceAdded). */
  triggerWeight?: number;
  /** Worth of drawing one card in M€ (default 3). */
  cardDrawValue?: number;
  /** Minimum global progress fraction [0, 1] before funding awards without a large lead (default 0). */
  awardMinProgress?: number;
  /** Ordering bonus when playing an enabler/discount/trigger while other cards remain in hand. */
  playEnablerFirstBonus?: number;
};

export const DEFAULT_WEIGHTS: HeuristicWeights = {tempo: 6, leaderTempo: 6};

/** Deterministic TR-rusher preset: pushes global parameters hard, minimizes card hoarding and slow engine accrual. */
export const RUSH_WEIGHTS: HeuristicWeights = {
  tempo: 14,
  leaderTempo: 10,
  accrual: 4,
  standardProject: 0,
  cardDrawValue: 1.8,
  awardMinProgress: 0.45,
};

/** Engine-building heuristic preset: keeps solid tempo while prioritizing card draw, discounts, triggers, and patient award timing. */
export const ENGINE_WEIGHTS: HeuristicWeights = {
  tempo: 6,
  leaderTempo: 6,
  engine: 0,
  accrual: 10,
  discountWeight: 1.0,
  drawActionWeight: 1.6,
  triggerWeight: 0.6,
  cardDrawValue: 3.8,
  awardMinProgress: 0.50,
  playEnablerFirstBonus: 3.5,
};

/** Global parameter steps a 2-player game typically completes per generation, before any are observed. */
const MIN_STEPS_PER_GENERATION = 4;

/**
 * Estimates, in M€, what game effects are worth to one player at the current point of the game.
 *
 * Values follow common Terraforming Mars rules of thumb: production pays once per remaining
 * generation, TR is a victory point plus income, and victory points grow dearer as the game ends.
 */
export class Valuation {
  /** Production phases left, including the current generation's. */
  public readonly generationsLeft: number;
  /** M€ worth of one victory point. */
  public readonly victoryPoint: number;

  /** Extra worth of each terraforming step beyond its TR. */
  private readonly tempo: number;

  constructor(public readonly game: IGame, public readonly player: IPlayer, private readonly weights: HeuristicWeights = DEFAULT_WEIGHTS) {
    this.generationsLeft = Valuation.estimateGenerationsLeft(game);
    this.victoryPoint = 3 + 12 / this.generationsLeft;
    const mine = player.getVictoryPoints().total;
    const leading = game.players.every((p) => p === player || p.getVictoryPoints().total < mine);
    this.tempo = weights.tempo + (leading ? weights.leaderTempo : 0);
  }

  private static stepsLeft(game: IGame): {done: number, left: number} {
    const temperature = (game.max.temperature - game.getTemperature()) / 2;
    const oxygen = game.max.oxygen - game.getOxygenLevel();
    const oceans = game.max.oceans - game.board.getOceanSpaces().length;
    const left = Math.max(temperature, 0) + Math.max(oxygen, 0) + Math.max(oceans, 0);
    const total = (game.max.temperature + 30) / 2 + game.max.oxygen + game.max.oceans;
    return {done: total - left, left};
  }

  private static estimateGenerationsLeft(game: IGame): number {
    const {done, left} = Valuation.stepsLeft(game);
    const rate = Math.max(MIN_STEPS_PER_GENERATION, done / Math.max(game.generation - 1, 1));
    return Math.min(Math.max(Math.ceil(left / rate), 1), 15);
  }

  private get temperatureOpen(): boolean {
    return this.game.getTemperature() < this.game.max.temperature;
  }

  private get oxygenOpen(): boolean {
    return this.game.getOxygenLevel() < this.game.max.oxygen;
  }

  private get oceansOpen(): boolean {
    return this.game.canAddOcean();
  }

  /** Worth of one step of terraform rating. */
  public tr(): number {
    return this.victoryPoint + this.generationsLeft - 1;
  }

  /** Worth of one unit of `key` in stock. */
  public stock(key: UnitKey): number {
    switch (key) {
    case 'megacredits': return 1;
    case 'steel': return 1.6;
    case 'titanium': return 2.4;
    case 'plants': return this.greenery() / 8;
    case 'energy': return 1;
    case 'heat': return this.temperatureOpen ? (this.tr() + this.tempo) / 8 : 0.2;
    }
  }

  /** Worth of one step of production of `key`. */
  public production(key: UnitKey): number {
    const perGeneration = key === 'energy' ? 1.3 : key === 'heat' ? this.stock('heat') : this.stock(key);
    return perGeneration * this.generationsLeft * (key === 'titanium' ? this.weights.titanium ?? 1 : 1);
  }

  /** Worth of spending `payment`. */
  public payment(payment: Payment): number {
    let total = 0;
    for (const [key, amount] of Object.entries(payment) as Array<[SpendableResource, number]>) {
      if (amount > 0) {
        total += amount * (key in Units.EMPTY ? this.stock(key as UnitKey) : 1);
      }
    }
    return total;
  }

  /** Worth of placing a greenery, before its space is chosen. */
  public greenery(): number {
    return this.victoryPoint + (this.oxygenOpen ? this.tr() + this.tempo : 0) + 1;
  }

  /** Worth of placing a city, before its space is chosen. */
  public city(): number {
    return this.victoryPoint * 1.5 + 2;
  }

  /** Worth of placing an ocean, before its space is chosen. */
  public ocean(): number {
    return (this.oceansOpen ? this.tr() + this.tempo : 0) + 2;
  }

  /** Worth of raising one global parameter by `steps`. */
  public globalStep(parameter: 'temperature' | 'oxygen' | 'venus', steps: number): number {
    const open = parameter === 'temperature' ? this.temperatureOpen :
      parameter === 'oxygen' ? this.oxygenOpen :
        this.game.getVenusScaleLevel() < this.game.max.venus;
    return open ? steps * (this.tr() + this.tempo) : 0;
  }

  // Engine behavior types mark absent fields with null.
  private count(countable: Countable | null | undefined, card: ICard): number {
    if (countable === undefined || countable === null) {
      return 0;
    }
    try {
      return new Counter(this.player, card).count(countable);
    } catch {
      return 0;
    }
  }

  private units(
    units: Partial<Record<UnitKey, Countable | null>> | null | undefined,
    card: ICard,
    value: (key: UnitKey) => number): number {
    if (units === undefined || units === null) {
      return 0;
    }
    let total = 0;
    for (const key of Units.keys) {
      total += this.count(units[key], card) * value(key);
    }
    return total;
  }

  /** Worth of a card's declarative `behavior`. Effects the behavior cannot describe are not counted. */
  public behavior(behavior: Behavior | undefined, card: ICard): number {
    if (behavior === undefined) {
      return 0;
    }
    let total = 0;
    total += this.units(behavior.production, card, (key) => this.production(key));
    total += this.units(behavior.stock, card, (key) => this.stock(key));
    if (behavior.standardResource !== undefined) {
      const count = typeof behavior.standardResource === 'number' ? behavior.standardResource : behavior.standardResource.count;
      total += count * 2;
    }
    total += this.count(behavior.tr, card) * this.tr();
    if (behavior.global !== undefined) {
      total += this.globalStep('temperature', behavior.global.temperature ?? 0);
      total += this.globalStep('oxygen', behavior.global.oxygen ?? 0);
      total += this.globalStep('venus', behavior.global.venus ?? 0);
    }
    if (behavior.city !== undefined) {
      total += this.city();
    }
    if (behavior.greenery !== undefined) {
      total += this.greenery();
    }
    if (behavior.ocean !== undefined) {
      total += (behavior.ocean.count ?? 1) * this.ocean();
    }
    if (behavior.tile !== undefined) {
      total += 2;
    }
    if (behavior.drawCard !== undefined) {
      const draw = behavior.drawCard;
      const drawVal = this.weights.cardDrawValue ?? 3;
      total += typeof draw === 'number' ? draw * drawVal : (draw.keep ?? this.count(draw.count, card)) * (drawVal + 0.5);
    }
    total += this.count(behavior.addResources, card) * this.resourceOn(card);
    if (behavior.addResourcesToAnyCard !== undefined) {
      total += 1.5;
    }
    if (behavior.decreaseAnyProduction !== undefined) {
      total += 2 * behavior.decreaseAnyProduction.count;
    }
    total += (behavior.removeAnyPlants ?? 0) * 0.5;
    if (behavior.titaniumValue !== undefined || behavior.steelValue !== undefined) {
      total += this.generationsLeft * 1.5;
    }
    if (behavior.colonies?.buildColony !== undefined) {
      total += 8;
    }
    total += (behavior.colonies?.addTradeFleet ?? 0) * 6;
    if (behavior.turmoil?.sendDelegates !== undefined) {
      total += this.count(behavior.turmoil.sendDelegates.count, card) * 2;
    }
    if (behavior.spend !== undefined) {
      const spend = behavior.spend;
      total -= this.units(spend, card, (key) => this.stock(key));
      total -= (spend.resourcesHere ?? 0) * this.resourceOn(card);
      total -= (spend.cards ?? 0) * 3;
    }
    if (behavior.lose !== undefined) {
      total -= this.units(behavior.lose.production, card, (key) => this.production(key));
      total -= this.units(behavior.lose.stock, card, (key) => this.stock(key));
    }
    if (behavior.or !== undefined) {
      total += Math.max(0, ...behavior.or.behaviors.map((b) => this.behavior(b, card)));
    }
    return total;
  }

  /** Worth of one resource on `card`: its share of the card's victory points, or a small default. */
  public resourceOn(card: ICard): number {
    const vp = card.victoryPoints;
    if (typeof vp === 'object' && vp.resourcesHere !== undefined) {
      return this.victoryPoint / (vp.per ?? 1);
    }
    return 1;
  }

  private victoryPoints(card: ICard): number {
    const vp = card.victoryPoints;
    if (vp === undefined) {
      return 0;
    }
    if (typeof vp === 'number') {
      return vp * this.victoryPoint;
    }
    if (vp === 'special') {
      return 2 * this.victoryPoint;
    }
    if (vp.resourcesHere !== undefined) {
      // Resources accrue roughly once per remaining generation.
      return Math.min(this.generationsLeft, this.weights.accrual ?? 8) / (vp.per ?? 1) * this.victoryPoint;
    }
    return this.victoryPoint;
  }

  /** Worth of having `card` in play, ignoring what it costs. */
  public card(card: ICard): number {
    let total = this.behavior(card.behavior, card) + this.victoryPoints(card);
    if (card.type !== CardType.EVENT) {
      for (const tag of card.tags) {
        total += tag === Tag.SCIENCE || tag === Tag.JOVIAN ? 1.5 : 1;
      }
    }
    if (card.type === CardType.ACTIVE) {
      // Repeatable actions and ongoing effects.
      total += this.generationsLeft * 1.5;
    }
    if (isIActionCard(card)) {
      total += this.generationsLeft * (this.weights.engine ?? 0);
      if ((this.weights.drawActionWeight ?? 0) > 0) {
        const actionBeh = (card as {properties?: {action?: Behavior}}).properties?.action;
        const draws = actionBeh?.drawCard !== undefined ||
          (card.name === 'Inventors\' Guild' || card.name === 'Business Network' || card.name === 'Restricted Area' || card.name === 'Hi-Tech Lab');
        if (draws) {
          total += this.generationsLeft * (this.weights.drawActionWeight ?? 0);
        }
      }
    }
    if ((this.weights.discountWeight ?? 0) > 0 && card.cardDiscount !== undefined) {
      for (const d of asArray(card.cardDiscount)) {
        const factor = d.tag === undefined ? 1.0 : 0.4;
        total += d.amount * factor * this.generationsLeft * (this.weights.discountWeight ?? 0);
      }
    }
    if ((this.weights.triggerWeight ?? 0) > 0) {
      const hasTrigger =
        typeof card.onCardPlayed === 'function' ||
        typeof card.onCardPlayedByAnyPlayer === 'function' ||
        typeof card.onTilePlaced === 'function' ||
        typeof card.onResourceAdded === 'function';
      if (hasTrigger) {
        total += this.generationsLeft * (this.weights.triggerWeight ?? 0);
      }
    }
    if (card.behavior === undefined && card.victoryPoints === undefined && card.type !== CardType.ACTIVE) {
      // Nothing to read; assume the card is fairly priced.
      total += (card as IProjectCard).cost ?? 0;
    }
    return total;
  }

  /** Worth of keeping `card` in hand: what playing it is likely to gain over its price. */
  public hand(card: IProjectCard): number {
    const net = this.card(card) - card.cost;
    return card.requirements.length > 0 ? net * 0.8 - 1 : net;
  }

  /** Worth of using a standard project, ignoring what it costs. */
  public standardProject(card: IStandardProjectCard): number {
    const city = card.name.toLowerCase().startsWith('city');
    return this.standardProjectWorth(card) - (this.weights.standardProject ?? 0) - (city ? this.weights.citySP ?? 0 : 0);
  }

  private standardProjectWorth(card: IStandardProjectCard): number {
    const name = card.name.toLowerCase();
    if (name.startsWith('power plant')) {
      return this.production('energy');
    }
    if (name.startsWith('asteroid')) {
      return this.globalStep('temperature', 1);
    }
    if (name.startsWith('aquifer')) {
      return this.ocean();
    }
    if (name.startsWith('greenery')) {
      return this.greenery();
    }
    if (name.startsWith('city')) {
      return this.city() + this.production('megacredits');
    }
    if (name.startsWith('air scrapping')) {
      return this.globalStep('venus', 1);
    }
    if (name.startsWith('build colony')) {
      return 8 + this.generationsLeft;
    }
    return 0;
  }

  /** Worth of placing a `kind` tile on `space`, beyond the tile's own worth. */
  public space(space: Space, kind: 'city' | 'greenery' | 'ocean' | 'other'): number {
    let total = 0;
    for (const bonus of space.bonus) {
      switch (bonus) {
      case SpaceBonus.STEEL: total += this.stock('steel'); break;
      case SpaceBonus.TITANIUM: total += this.stock('titanium'); break;
      case SpaceBonus.PLANT: total += this.stock('plants'); break;
      case SpaceBonus.HEAT: total += this.stock('heat'); break;
      case SpaceBonus.DRAW_CARD: total += 3; break;
      default: total += 1;
      }
    }
    // Moon spaces live on their own board.
    const board = this.game.board.spaces.includes(space) ? this.game.board : this.game.moonData?.moon;
    const adjacent = board?.getAdjacentSpaces(space) ?? [];
    for (const neighbor of adjacent) {
      const tile = neighbor.tile?.tileType;
      if (tile === TileType.OCEAN) {
        total += 2;
      }
      const mine = neighbor.player === this.player;
      if (kind === 'greenery' && tile === TileType.CITY && mine) {
        total += this.victoryPoint;
      }
      if (kind === 'city') {
        if (tile === TileType.GREENERY) {
          total += this.victoryPoint;
        } else if (tile === undefined && neighbor.spaceType === SpaceType.LAND) {
          total += 0.5;
        }
      }
      if (kind === 'greenery' && mine) {
        total += 0.3;
      }
    }
    return total;
  }

  /** Worth of funding `awardName` now. */
  public award(awardName: string): number {
    const award = this.game.awards.find((a) => a.name === awardName);
    if (award === undefined) {
      return -10;
    }
    const mine = award.getScore(this.player);
    const best = Math.max(...this.game.players.filter((p) => p !== this.player).map((p) => award.getScore(p)), 0);
    const minProgress = this.weights.awardMinProgress ?? 0;
    if (minProgress > 0) {
      const {done, left} = Valuation.stepsLeft(this.game);
      const progress = (done + left) > 0 ? done / (done + left) : 1;
      if (progress < minProgress && mine - best < 6) {
        return -25;
      }
    }
    const chance = mine > best ? 0.75 : mine === best ? 0.4 : 0.1;
    const second = this.game.players.length > 2 ? (1 - chance) * 0.5 * 2 : 0;
    const cost = AWARD_COSTS[this.game.fundedAwards.length] ?? AWARD_COSTS[AWARD_COSTS.length - 1];
    return (chance * 5 + second) * this.victoryPoint - cost;
  }

  /** Worth of claiming a milestone, net of its cost. */
  public milestone(): number {
    return 5 * this.victoryPoint - MILESTONE_COST;
  }

  /** Worth of picking `corporation` at the start of the game. */
  public corporation(corporation: ICard): number {
    const starting = isICorporationCard(corporation) ? corporation.startingMegaCredits : 0;
    return starting + this.behavior(corporation.behavior, corporation) + this.generationsLeft;
  }
}

function tileKind(prompt: string): 'city' | 'greenery' | 'ocean' | 'other' {
  const lower = prompt.toLowerCase();
  if (lower.includes('city')) {
    return 'city';
  }
  if (lower.includes('greenery')) {
    return 'greenery';
  }
  if (lower.includes('ocean')) {
    return 'ocean';
  }
  return 'other';
}

/* How many cards a one-at-a-time pick has already taken, read from its prompt. */
function pickedSoFar(prompt: string): number {
  const match = /^cards (.*): pick another$/.exec(prompt);
  if (match === null || match[1] === '(none)') {
    return 0;
  }
  return match[1].split(', ').length;
}

/**
 * Rule-based policy that scores every choice in M€ and picks the best.
 *
 * Meant as a baseline opponent and a source of imitation data, not as a strong player.
 * `noise` adds up to that many M€ of random jitter to each score, for varied self-play.
 */
export class HeuristicPolicy implements IPolicy {
  private readonly rng: SeededRandom;

  constructor(seed: number = 0, private readonly noise: number = 0, private readonly weights: HeuristicWeights = DEFAULT_WEIGHTS) {
    this.rng = seededRandom(seed);
  }

  public choose(decision: Decision, context: DecisionContext): number {
    const valuation = new Valuation(context.game, context.player, this.weights);
    let best = 0;
    let bestScore = -Infinity;
    context.choices.forEach((choice, i) => {
      const score = this.scoreChoice(valuation, context.input, choice, decision.prompt) +
        (this.noise > 0 ? this.rng.next() * this.noise : 0);
      if (score > bestScore) {
        best = i;
        bestScore = score;
      }
    });
    return best;
  }

  /** Scores one choice for `input`, in M€. Exposed for tests. */
  public scoreChoice(valuation: Valuation, input: PlayerInput, choice: Choice, prompt: string): number {
    if (choice.response !== undefined) {
      return this.scoreResponse(valuation, input, choice.response, [], prompt);
    }
    return this.scoreDeferred(valuation, choice.input ?? input, prompt);
  }

  private scoreResponse(v: Valuation, input: PlayerInput, response: InputResponse, path: Array<string>, prompt: string): number {
    const title = titleText(input.title);
    if (input instanceof OrOptions && response.type === 'or') {
      const child = input.options[response.index];
      return child === undefined ? 0 : this.scoreResponse(v, child, response.response, [...path, title], prompt);
    }
    if (input instanceof AndOptions && response.type === 'and') {
      return input.options.reduce((acc, option, i) => {
        const part = response.responses[i];
        return acc + (part === undefined ? 0 : this.scoreResponse(v, option, part, [...path, title], prompt));
      }, 0);
    }
    if (input instanceof SelectCardToPlay && response.type === 'projectCard') {
      const card = input.cards.find((c) => c.name === response.card);
      if (card === undefined) {
        return 0;
      }
      let worth = isIStandardProjectCard(card) ? v.standardProject(card) : v.card(card);
      // Engine style: play enablers/discounts/triggers before other cards in hand, and hold animal-delivery events until an animal target exists.
      if ((this.weights.playEnablerFirstBonus ?? 0) > 0) {
        const isEnabler =
          card.cardDiscount !== undefined ||
          typeof card.onCardPlayed === 'function' ||
          typeof card.onCardPlayedByAnyPlayer === 'function' ||
          typeof card.onTilePlaced === 'function' ||
          card.resourceType === CardResource.ANIMAL;
        if (isEnabler && v.player.cardsInHand.length > 1) {
          worth += this.weights.playEnablerFirstBonus ?? 0;
        }
        if (
          v.generationsLeft > 2 &&
          (card.name === 'Large Convoy' || card.name === 'Imported Hydrogen' || card.name === 'Imported Nitrogen') &&
          v.player.getResourceCards(CardResource.ANIMAL).length === 0
        ) {
          worth -= 18;
        }
      }
      return worth - v.payment(response.payment);
    }
    if (input instanceof SelectOption) {
      return this.scoreOption(v, title, path);
    }
    if (input instanceof SelectCard && response.type === 'card') {
      const cards = response.cards.map((name) => input.cards.find((c) => c.name === name)).filter((c) => c !== undefined);
      return this.scoreCards(v, input, cards, title, prompt);
    }
    if (input instanceof SelectSpace && response.type === 'space') {
      const space = input.spaces.find((s) => s.id === response.spaceId);
      return space === undefined ? 0 : v.space(space, tileKind(title));
    }
    if (input instanceof SelectPayment && response.type === 'payment') {
      return -v.payment(response.payment);
    }
    if (input instanceof SelectAmount && response.type === 'amount') {
      return response.amount * 0.1;
    }
    if (input instanceof SelectPlayer && response.type === 'player') {
      const target = v.game.players.find((p) => p.color === response.player);
      if (target === undefined) {
        return 0;
      }
      return target === v.player ? -10 : target.getVictoryPoints().total / 10;
    }
    if (input instanceof SelectResource && response.type === 'resource') {
      return v.stock(response.resource);
    }
    if (input instanceof SelectResources && response.type === 'resources') {
      return Units.keys.reduce((acc, key) => acc + response.units[key] * v.stock(key), 0);
    }
    if (input instanceof SelectProductionToLose && response.type === 'productionToLose') {
      return -Units.keys.reduce((acc, key) => acc + response.units[key] * v.production(key), 0);
    }
    return 0;
  }

  private scoreOption(v: Valuation, title: string, path: ReadonlyArray<string>): number {
    const parent = path[path.length - 1] ?? '';
    if (parent === 'Claim a milestone') {
      return v.milestone();
    }
    if (parent.startsWith('Fund an award')) {
      return v.award(title);
    }
    if (title === 'Convert 8 heat into temperature') {
      return v.globalStep('temperature', 1);
    }
    if (title.includes('plants into greenery')) {
      return v.greenery();
    }
    if (title === 'Pass for this generation' || title === 'End Turn' || title.startsWith('Don\'t') || title.startsWith('Do not')) {
      return 0;
    }
    return 0.3;
  }

  private scoreCards(v: Valuation, input: SelectCard<ICard>, cards: ReadonlyArray<ICard>, title: string, prompt: string): number {
    const lower = title.toLowerCase();
    const project = (card: ICard) => v.hand(card as IProjectCard);
    if (input.config.selectBlueCardAction) {
      return cards.reduce((acc, card) => {
        let bonus = (card.resourceType !== undefined ? v.resourceOn(card) : 0) + 3;
        if ((this.weights.drawActionWeight ?? 0) > 0) {
          const actionBeh = (card as {properties?: {action?: Behavior}}).properties?.action;
          if (actionBeh?.drawCard !== undefined || card.name === 'Inventors\' Guild' || card.name === 'Business Network' || card.name === 'Restricted Area') {
            bonus += 5;
          }
        }
        return acc + bonus;
      }, 0);
    }
    if (title === 'Sell patents') {
      return cards.reduce((acc, card) => acc + 1 - Math.max(0, project(card)), 0);
    }
    if (lower.includes('corporation')) {
      return cards.reduce((acc, card) => acc + v.corporation(card), 0);
    }
    if (lower.includes('prelude') || lower.includes('ceo')) {
      return cards.reduce((acc, card) => acc + v.card(card), 0);
    }
    if (lower.includes('discard')) {
      return -cards.reduce((acc, card) => acc + project(card), 0);
    }
    if (lower.includes('buy') || lower.includes('initial')) {
      // Each card costs 3 M€; later picks must clear a higher bar to keep money for playing cards.
      const already = pickedSoFar(prompt);
      return cards.reduce((acc, card, i) => acc + project(card) - 3 - 0.7 * (already + i), 0);
    }
    if (lower.includes('resource') || lower.includes('add')) {
      return cards.reduce((acc, card) => acc + v.resourceOn(card) + (v.player.tableau.has(card.name) ? 1 : -1), 0);
    }
    return cards.reduce((acc, card) => acc + (isICorporationCard(card) ? v.corporation(card) : project(card)), 0);
  }

  /* Scores a choice that leads to more decisions as the best of the choices it leads to. */
  private scoreDeferred(v: Valuation, input: PlayerInput, prompt: string, depth = 0): number {
    if (input instanceof SelectCard && titleText(input.title) === 'Sell patents') {
      return input.cards.reduce((acc, card) => acc + Math.max(0, 1 - Math.max(0, v.hand(card as IProjectCard))), 0);
    }
    if (depth > 2) {
      return 0.5;
    }
    let best = -Infinity;
    for (const choice of expand(input, v.player)) {
      const score = choice.response !== undefined ?
        this.scoreResponse(v, input, choice.response, [], prompt) :
        this.scoreDeferred(v, choice.input ?? input, prompt, depth + 1);
      best = Math.max(best, score);
    }
    return best === -Infinity ? 0 : best;
  }
}
