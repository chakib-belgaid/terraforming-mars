import {PlayerInput} from '@/server/PlayerInput';
import {IPlayer} from '@/server/IPlayer';
import {InputResponse} from '@/common/inputs/InputResponse';
import {Message} from '@/common/logs/Message';
import {LogMessageDataType} from '@/common/logs/LogMessageDataType';
import {Payment, PaymentOptions} from '@/common/inputs/Payment';
import {Units} from '@/common/Units';
import {CardName} from '@/common/cards/CardName';
import {ChoiceMeta} from './Policy';
import {ICard} from '@/server/cards/ICard';
import {IProjectCard} from '@/server/cards/IProjectCard';
import {isIStandardProjectCard, IStandardProjectCard} from '@/server/cards/IStandardProjectCard';
import {OrOptions} from '@/server/inputs/OrOptions';
import {AndOptions} from '@/server/inputs/AndOptions';
import {SelectInitialCards} from '@/server/inputs/SelectInitialCards';
import {SelectCard} from '@/server/inputs/SelectCard';
import {SelectCardToPlay} from '@/server/inputs/SelectCardToPlay';
import {SelectPayment} from '@/server/inputs/SelectPayment';
import {SelectOption} from '@/server/inputs/SelectOption';
import {SelectAmount} from '@/server/inputs/SelectAmount';
import {SelectSpace} from '@/server/inputs/SelectSpace';
import {SelectPlayer} from '@/server/inputs/SelectPlayer';
import {SelectDelegate} from '@/server/inputs/SelectDelegate';
import {SelectParty} from '@/server/inputs/SelectParty';
import {SelectColony} from '@/server/inputs/SelectColony';
import {SelectGlobalEvent} from '@/server/inputs/SelectGlobalEvent';
import {SelectResource} from '@/server/inputs/SelectResource';
import {SelectResources} from '@/server/inputs/SelectResources';
import {SelectProductionToLose} from '@/server/inputs/SelectProductionToLose';
import {SelectClaimedUndergroundToken} from '@/server/inputs/SelectClaimedUndergroundToken';
import {ShiftAresGlobalParameters} from '@/server/inputs/ShiftAresGlobalParameters';
import {UndoActionOption} from '@/server/inputs/UndoActionOption';
import {DeltaProjectInput} from '@/server/delta/DeltaProjectInput';
import {TurmoilHandler} from '@/server/turmoil/TurmoilHandler';
import {REDS_RULING_POLICY_COST} from '@/common/constants';
import {buildPayments} from './Payments';

/**
 * One legal answer to a `PlayerInput`, as offered to a policy.
 *
 * Exactly one of `response` and `resolve` is set: a complete answer, or a choice that needs follow-up decisions.
 */
export type Choice = {
  /** Human-readable description, stable for a given game state. */
  label: string;
  /** The complete answer, when choosing this needs no more decisions. */
  response?: InputResponse;
  /** Asks the follow-up decisions this choice needs and returns the complete answer. */
  resolve?: (ask: Ask) => Promise<InputResponse>;
  /** The input the follow-up decisions answer. Set when `resolve` is. */
  input?: PlayerInput;
  /** Structured metadata extracted from the choice's message (target player, amount, card, etc.). */
  meta?: ChoiceMeta;
};

/**
 * Asks a policy to pick one of `choices` for the decision described by `prompt`, returning its index.
 *
 * `input` is the engine input the choices answer, or a part of it.
 */
export type Ask = (
  prompt: string,
  choices: ReadonlyArray<Choice>,
  input: PlayerInput,
  pendingCards?: ReadonlyArray<string>,
) => Promise<number>;

/** Bounds on how many choices one decision may offer before it is split into smaller decisions. */
export type ChoiceLimits = {
  /** The most choices one decision offers. Larger inputs are asked as a sequence of smaller decisions. */
  maxChoices: number;
  /** The most values offered for a `SelectAmount`. Larger ranges are sampled evenly, always keeping min and max. */
  maxAmounts: number;
};

export const DEFAULT_LIMITS: ChoiceLimits = {maxChoices: 128, maxAmounts: 11};

/** Describes `title` as plain text, leaving `${n}` placeholders in place. */
export function titleText(title: string | Message): string {
  return typeof title === 'string' ? title : title.message;
}

function extractMessageMeta(title: string | Message): ChoiceMeta | undefined {
  if (typeof title === 'string' || title.data.length === 0) {
    return undefined;
  }
  const meta: ChoiceMeta = {};
  let hasAny = false;
  for (const datum of title.data) {
    switch (datum.type) {
    case LogMessageDataType.PLAYER:
      meta.target ??= datum.value;
      hasAny = true;
      break;
    case LogMessageDataType.CARD:
      meta.card ??= datum.value;
      hasAny = true;
      break;
    case LogMessageDataType.AWARD:
      meta.award ??= datum.value;
      hasAny = true;
      break;
    case LogMessageDataType.MILESTONE:
      meta.milestone ??= datum.value;
      hasAny = true;
      break;
    case LogMessageDataType.COLONY:
      meta.colony ??= datum.value;
      hasAny = true;
      break;
    case LogMessageDataType.PARTY:
      meta.party ??= datum.value;
      hasAny = true;
      break;
    case LogMessageDataType.STRING:
    case LogMessageDataType.RAW_STRING:
      if (meta.amount === undefined && /^-?\d+$/.test(datum.value)) {
        meta.amount = Number(datum.value);
        hasAny = true;
      }
      break;
    default:
      break;
    }
  }
  return hasAny ? meta : undefined;
}

function mergeMeta(parent: ChoiceMeta | undefined, child: ChoiceMeta | undefined): ChoiceMeta | undefined {
  if (parent === undefined) {
    return child;
  }
  if (child === undefined) {
    return parent;
  }
  return {...parent, ...child};
}

function withPending(ask: Ask, base: ReadonlyArray<string>): Ask {
  return (prompt, choices, input, extra) => {
    const combined = extra === undefined || extra.length === 0 ? base : [...base, ...extra];
    return ask(prompt, choices, input, combined.length > 0 ? combined : undefined);
  };
}

function formatPayment(payment: Payment): string {
  const parts = Object.entries(payment)
    .filter(([, amount]) => amount > 0)
    .map(([resource, amount]) => `${resource}:${amount}`);
  return parts.length === 0 ? 'free' : parts.join(' ');
}

function choose(n: number, k: number): number {
  let result = 1;
  for (let i = 1; i <= k; i++) {
    result = result * (n - k + i) / i;
  }
  return Math.round(result);
}

function* subsets<T>(items: ReadonlyArray<T>, size: number, start = 0): Generator<Array<T>> {
  if (size === 0) {
    yield [];
    return;
  }
  for (let i = start; i <= items.length - size; i++) {
    for (const rest of subsets(items, size - 1, i + 1)) {
      yield [items[i], ...rest];
    }
  }
}

/* Each way to split `total` into `bounds.length` parts, where part `i` is at most `bounds[i]`. */
function* splits(total: number, bounds: ReadonlyArray<number>, start = 0): Generator<Array<number>> {
  if (start === bounds.length) {
    if (total === 0) {
      yield [];
    }
    return;
  }
  for (let n = Math.min(total, bounds[start]); n >= 0; n--) {
    for (const tail of splits(total - n, bounds, start + 1)) {
      yield [n, ...tail];
    }
  }
}

/* Each way to split `total` among the kinds of units, at most `total` of each. */
function* compositions(total: number): Generator<Units> {
  for (const parts of splits(total, Units.keys.map(() => total))) {
    const units = {...Units.EMPTY};
    Units.keys.forEach((key, i) => units[key] = parts[i]);
    yield units;
  }
}

function formatUnits(units: Units): string {
  return Units.keys.filter((key) => units[key] > 0).map((key) => `${key}:${units[key]}`).join(' ');
}

/* Evenly spaced integers from `min` to `max`, at most `count` of them, always including both ends. */
function spread(min: number, max: number, count: number): Array<number> {
  const span = max - min;
  if (span + 1 <= count) {
    return Array.from({length: span + 1}, (_, i) => min + i);
  }
  const values = new Set<number>();
  for (let i = 0; i < count; i++) {
    values.add(min + Math.round(i * span / (count - 1)));
  }
  return [...values];
}

function resolveChoice(choice: Choice, ask: Ask): Promise<InputResponse> {
  if (choice.response !== undefined) {
    return Promise.resolve(choice.response);
  }
  if (choice.resolve === undefined) {
    throw new Error(`Choice ${choice.label} has neither a response nor a resolver`);
  }
  return choice.resolve(ask);
}

/**
 * Produces a complete answer to `input` for `player`, asking `ask` whenever there is more than one legal choice.
 *
 * Forced choices are taken without asking. Complete answers whose JSON is in `exclude` are not offered.
 */
export function decide(
  input: PlayerInput,
  player: IPlayer,
  ask: Ask,
  limits: ChoiceLimits = DEFAULT_LIMITS,
  exclude: ReadonlySet<string> = new Set()): Promise<InputResponse> {
  const prompt = titleText(input.title);
  const choices = expand(input, player, limits)
    .filter((choice) => choice.response === undefined || !exclude.has(JSON.stringify(choice.response)));
  if (choices.length === 0) {
    return Promise.reject(new Error(`No legal choices for ${input.type} "${prompt}"`));
  }
  return pick(prompt, choices, ask, input);
}

/* Asks `ask` to pick one of `choices`, unless only one is legal, and completes the picked choice. */
async function pick(prompt: string, choices: ReadonlyArray<Choice>, ask: Ask, input: PlayerInput): Promise<InputResponse> {
  const index = choices.length === 1 ? 0 : await ask(prompt, choices, input);
  const choice = choices[index];
  if (choice === undefined) {
    throw new Error(`Policy chose ${index} of ${choices.length} choices`);
  }
  return resolveChoice(choice, ask);
}

/* A single choice that defers the whole of `input` to follow-up decisions. */
function deferred(label: string, input: PlayerInput, player: IPlayer, limits: ChoiceLimits): Choice {
  return {label, input, resolve: (ask) => decide(input, player, ask, limits)};
}

/** Lists the legal choices for `input`. Inputs too large to list are offered as one choice with follow-up decisions. */
export function expand(input: PlayerInput, player: IPlayer, limits: ChoiceLimits = DEFAULT_LIMITS): Array<Choice> {
  return expandInput(input, player, limits).map((choice) =>
    choice.response === undefined && choice.input === undefined ? {...choice, input} : choice);
}

function expandInput(input: PlayerInput, player: IPlayer, limits: ChoiceLimits): Array<Choice> {
  if (input instanceof SelectInitialCards) {
    return [{label: 'initial cards', resolve: (ask) => decideInitialCards(input, player, ask, limits)}];
  }
  if (input instanceof OrOptions) {
    return expandOr(input, player, limits);
  }
  if (input instanceof AndOptions) {
    return expandAnd(input, player, limits);
  }
  if (input instanceof SelectCard) {
    return expandCards(input, input.config.min, input.config.max, limits);
  }
  if (input instanceof SelectCardToPlay) {
    return expandCardToPlay(input, player);
  }
  if (input instanceof SelectPayment) {
    const options: Partial<PaymentOptions> = {
      heat: player.canUseHeatAsMegaCredits,
      lunaTradeFederationTitanium: player.canUseTitaniumAsMegacredits,
      ...input.paymentOptions,
    };
    return buildPayments(player, input.amount, options, input.reserveUnits).map((payment) => ({
      label: `pay ${formatPayment(payment)}`,
      response: {type: 'payment', payment},
    }));
  }
  if (input instanceof SelectOption) {
    const meta = extractMessageMeta(input.title);
    return [{label: titleText(input.title), response: {type: 'option'}, ...(meta === undefined ? {} : {meta})}];
  }
  if (input instanceof SelectAmount) {
    return spread(input.min, input.max, limits.maxAmounts).map((amount) => ({
      label: `amount ${amount}`,
      response: {type: 'amount', amount},
    }));
  }
  if (input instanceof SelectSpace) {
    return input.spaces.map((space) => ({label: `space ${space.id}`, response: {type: 'space', spaceId: space.id}}));
  }
  if (input instanceof SelectPlayer) {
    return input.players.map((p) => ({label: `player ${p.color}`, response: {type: 'player', player: p.color}}));
  }
  if (input instanceof SelectDelegate) {
    return input.players.map((p) => {
      const color = p === 'NEUTRAL' ? 'NEUTRAL' : p.color;
      return {label: `delegate ${color}`, response: {type: 'delegate', player: color}};
    });
  }
  if (input instanceof SelectParty) {
    return input.parties.map((partyName) => ({label: `party ${partyName}`, response: {type: 'party', partyName}}));
  }
  if (input instanceof SelectColony) {
    return input.colonies.map((colony) => ({label: `colony ${colony.name}`, response: {type: 'colony', colonyName: colony.name}}));
  }
  if (input instanceof SelectGlobalEvent) {
    return input.globalEvents.map((event) => ({
      label: `global event ${event.name}`,
      response: {type: 'globalEvent', globalEventName: event.name},
    }));
  }
  if (input instanceof SelectResource) {
    return input.include.map((resource) => ({label: `resource ${resource}`, response: {type: 'resource', resource}}));
  }
  if (input instanceof SelectResources) {
    return expandResources(input, limits);
  }
  if (input instanceof SelectProductionToLose) {
    return expandProductionToLose(input, player, limits);
  }
  if (input instanceof SelectClaimedUndergroundToken) {
    const indexes = input.tokens.map((_, i) => i);
    const result: Array<Choice> = [];
    for (let size = input.min; size <= Math.min(input.max, indexes.length); size++) {
      for (const selected of subsets(indexes, size)) {
        result.push({label: `tokens ${selected.join(',')}`, response: {type: 'claimedUndergroundToken', selected}});
      }
    }
    return result.slice(0, limits.maxChoices);
  }
  if (input instanceof ShiftAresGlobalParameters) {
    const deltas = [-1, 0, 1] as const;
    const result: Array<Choice> = [];
    for (const lowOceanDelta of deltas) {
      for (const highOceanDelta of deltas) {
        for (const temperatureDelta of deltas) {
          for (const oxygenDelta of deltas) {
            const response = {lowOceanDelta, highOceanDelta, temperatureDelta, oxygenDelta};
            result.push({label: `ares ${JSON.stringify(response)}`, response: {type: 'aresGlobalParameters', response}});
          }
        }
      }
    }
    return result;
  }
  if (input instanceof DeltaProjectInput) {
    return input.validSteps.map((amount) => ({label: `advance ${amount}`, response: {type: 'deltaProject', amount}}));
  }
  throw new Error(`Unsupported input type ${input.type} (${input.constructor.name})`);
}

function expandOr(input: OrOptions, player: IPlayer, limits: ChoiceLimits): Array<Choice> {
  const children = input.options
    .map((option, index) => ({option, index}))
    .filter(({option}) => !(option instanceof UndoActionOption));
  // A multi-card pick inside a menu (Sell patents) would list every subset; pick its cards one at a time instead.
  const expanded = children.map(({option, index}) => ({
    option,
    index,
    choices: option instanceof SelectCard && option.config.max > 1 ? cardsOneAtATime(option) : expand(option, player, limits),
  }));
  const total = expanded.reduce((acc, {choices}) => acc + choices.length, 0);

  const result: Array<Choice> = [];
  for (const {option, index, choices} of expanded) {
    const prefix = titleText(option.title);
    const parentMeta = extractMessageMeta(option.title);
    const offered = (total > limits.maxChoices && choices.length > 1) ?
      [deferred('(choose)', option, player, limits)] :
      choices;
    for (const choice of offered) {
      const label = choice.label === prefix ? prefix : `${prefix} > ${choice.label}`;
      const meta = mergeMeta(parentMeta, choice.meta);
      const metaField = meta === undefined ? {} : {meta};
      if (choice.response !== undefined) {
        result.push({label, response: {type: 'or', index, response: choice.response}, ...metaField});
      } else {
        result.push({label, input: choice.input, ...metaField, resolve: async (ask) => ({type: 'or', index, response: await resolveChoice(choice, ask)})});
      }
    }
  }
  return result;
}

function expandAnd(input: AndOptions, player: IPlayer, limits: ChoiceLimits): Array<Choice> {
  const amounts = input.options.filter((option) => option instanceof SelectAmount);
  if (amounts.length >= 2 && amounts.length === input.options.length) {
    const stormcraft = expandStormcraftHeat(input, amounts);
    if (stormcraft !== undefined) {
      return stormcraft;
    }
    const total = amounts[0].max;
    if (total >= 1 && amounts.every((amount) => amount.min === 0 && amount.max === total)) {
      return expandDistribution(input, amounts, total, limits);
    }
  }
  const expanded = input.options.map((option) => expand(option, player, limits));
  const product = expanded.reduce((acc, choices) => acc * choices.length, 1);
  const flat = expanded.every((choices) => choices.every((choice) => choice.response !== undefined));
  if (!flat || product > limits.maxChoices) {
    return [{
      label: titleText(input.title) || 'all of',
      resolve: async (ask) => {
        const responses: Array<InputResponse> = [];
        for (const option of input.options) {
          responses.push(await decide(option, player, ask, limits));
        }
        return {type: 'and', responses};
      },
    }];
  }
  let combos: Array<Array<Choice>> = [[]];
  for (const choices of expanded) {
    combos = combos.flatMap((combo) => choices.map((choice) => [...combo, choice]));
  }
  return combos.map((combo) => {
    const meta = combo.reduce<ChoiceMeta | undefined>((acc, choice) => mergeMeta(acc, choice.meta), undefined);
    return {
      label: combo.map((choice) => choice.label).join(' + '),
      response: {type: 'and', responses: combo.map((choice) => choice.response as InputResponse)},
      ...(meta === undefined ? {} : {meta}),
    };
  });
}

function amountsResponse(values: ReadonlyArray<number>): InputResponse {
  return {type: 'and', responses: values.map((amount) => ({type: 'amount', amount}))};
}

function amountsLabel(amounts: ReadonlyArray<SelectAmount>, values: ReadonlyArray<number>): string {
  const parts = amounts.flatMap((amount, i) => values[i] > 0 ? [`${titleText(amount.title)}:${values[i]}`] : []);
  return parts.length === 0 ? 'none' : parts.join(' ');
}

/*
 * Splits exactly `total` among `amounts`, which all range from 0 to `total`.
 *
 * Every engine input of this shape (gaining any mix of resources, spreading resources over cards)
 * rejects a split that does not add up to `total`.
 */
function expandDistribution(input: AndOptions, amounts: ReadonlyArray<SelectAmount>, total: number, limits: ChoiceLimits): Array<Choice> {
  const all = [...splits(total, amounts.map(() => total))];
  if (all.length <= limits.maxChoices) {
    return all.map((values) => ({label: amountsLabel(amounts, values), response: amountsResponse(values)}));
  }
  return [{
    label: 'distribute (one at a time)',
    resolve: async (ask) => {
      const values = amounts.map(() => 0);
      for (let i = 0; i < total; i++) {
        const index = await ask(`${amountsLabel(amounts, values)}: add one more`,
          amounts.map((amount, j) => ({label: `add ${titleText(amount.title)}`, response: {type: 'amount', amount: j}})), input);
        if (values[index] === undefined) {
          throw new Error(`Policy chose ${index} of ${amounts.length} choices`);
        }
        values[index]++;
      }
      return amountsResponse(values);
    },
  }];
}

const STORMCRAFT_TITLE = 'Select how to spend ${0} heat';

/* Lists the exact heat and floater mixes Stormcraft Incorporated accepts, or undefined for any other input. */
function expandStormcraftHeat(input: AndOptions, amounts: ReadonlyArray<SelectAmount>): Array<Choice> | undefined {
  const title = input.title;
  if (typeof title === 'string' || title.message !== STORMCRAFT_TITLE || amounts.length !== 2) {
    return undefined;
  }
  const target = Number(title.data[0]?.value);
  const [heat, floaters] = amounts;
  const result: Array<Choice> = [];
  for (let h = heat.min; h <= heat.max; h++) {
    for (let f = floaters.min; f <= floaters.max; f++) {
      const covers = h + 2 * f >= target;
      const overspendsHeat = h > 0 && h - 1 + 2 * f >= target;
      const overspendsFloaters = f > 0 && h + 2 * (f - 1) >= target;
      if (covers && !overspendsHeat && !overspendsFloaters) {
        result.push({label: `heat:${h} floaters:${f}`, response: amountsResponse([h, f])});
      }
    }
  }
  return result;
}

function selectableCards<T extends ICard>(input: SelectCard<T>): Array<T> {
  return input.cards.filter((_, i) => input.config.enabled?.[i] !== false);
}

function cardsResponse(cards: ReadonlyArray<ICard>): InputResponse {
  return {type: 'card', cards: cards.map((card) => card.name)};
}

function cardsLabel(cards: ReadonlyArray<ICard>): string {
  return cards.length === 0 ? 'cards (none)' : `cards ${cards.map((card) => card.name).join(', ')}`;
}

function expandCards<T extends ICard>(input: SelectCard<T>, min: number, max: number, limits: ChoiceLimits): Array<Choice> {
  const cards = selectableCards(input);
  const upper = Math.min(max, cards.length);
  let count = 0;
  for (let size = min; size <= upper; size++) {
    count += choose(cards.length, size);
  }
  if (count > limits.maxChoices) {
    return [{label: 'cards (one at a time)', resolve: (ask) => pickCardsOneByOne(input, cards, min, upper, ask)}];
  }
  const result: Array<Choice> = [];
  for (let size = min; size <= upper; size++) {
    for (const subset of subsets(cards, size)) {
      result.push({label: cardsLabel(subset), response: cardsResponse(subset)});
    }
  }
  return result;
}

/* Offers `input` as one choice whose cards are picked one decision at a time. */
function cardsOneAtATime<T extends ICard>(input: SelectCard<T>): Array<Choice> {
  const cards = selectableCards(input);
  const upper = Math.min(input.config.max, cards.length);
  if (upper < input.config.min) {
    return [];
  }
  return [{label: 'cards (one at a time)', input, resolve: (ask) => pickCardsOneByOne(input, cards, input.config.min, upper, ask)}];
}

/* Picks cards one decision at a time, offering to stop once `min` are picked. */
async function pickCardsOneByOne(
  input: PlayerInput, cards: ReadonlyArray<ICard>, min: number, max: number, ask: Ask): Promise<InputResponse> {
  const picked: Array<ICard> = [];
  let remaining = [...cards];
  while (picked.length < max) {
    const choices: Array<Choice> = remaining.map((card) => ({label: `add ${card.name}`, response: cardsResponse([card])}));
    if (picked.length >= min) {
      choices.push({label: 'done', response: cardsResponse([])});
    }
    const pending = picked.length > 0 ? picked.map((c) => c.name) : undefined;
    const index = choices.length === 1 ? 0 : await ask(`${cardsLabel(picked)}: pick another`, choices, input, pending);
    if (index === remaining.length) {
      break;
    }
    const card = remaining[index];
    if (card === undefined) {
      throw new Error(`Policy chose ${index} of ${choices.length} choices`);
    }
    picked.push(card);
    remaining = remaining.filter((c) => c !== card);
  }
  return cardsResponse(picked);
}

/*
 * Answers the initial card selection one part at a time.
 *
 * The number of project cards offered is limited by what the chosen corporation can pay for.
 */
async function decideInitialCards(input: SelectInitialCards, player: IPlayer, ask: Ask, limits: ChoiceLimits): Promise<InputResponse> {
  const responses: Array<InputResponse> = [];
  const pendingCards: Array<string> = [];
  let maxProjects = 10;
  for (const option of input.options) {
    const subAsk = pendingCards.length > 0 ? withPending(ask, pendingCards) : ask;
    if (option === input.inputs.project && option instanceof SelectCard) {
      const choices = expandCards(option, option.config.min, Math.min(option.config.max, maxProjects), limits);
      responses.push(await pick(titleText(option.title), choices, subAsk, option));
      continue;
    }
    const response = await decide(option, player, subAsk, limits);
    responses.push(response);
    if (response.type === 'card') {
      pendingCards.push(...response.cards);
    }
    if (option === input.inputs.corp && response.type === 'card') {
      const corporation = player.dealtCorporationCards.find((card) => card.name === response.cards[0]);
      if (corporation !== undefined && corporation.name !== CardName.BEGINNER_CORPORATION) {
        let budget = corporation.startingMegaCredits;
        if (corporation.name === CardName.LUNA_TRADE_FEDERATION) {
          budget += 20;
        }
        const cardCost = corporation.cardCost ?? player.cardCost;
        maxProjects = Math.floor(budget / cardCost);
      }
    }
  }
  return {type: 'initialCards', responses};
}

function standardProjectOptions(card: IStandardProjectCard, player: IPlayer): Partial<PaymentOptions> {
  const canPayWith = card.canPayWith(player);
  return {
    heat: player.canUseHeatAsMegaCredits,
    steel: canPayWith.steel,
    titanium: canPayWith.titanium,
    lunaTradeFederationTitanium: player.canUseTitaniumAsMegacredits,
    seeds: canPayWith.seeds,
    auroraiData: player.tableau.has(CardName.AURORAI),
    spireScience: player.tableau.has(CardName.SPIRE),
    kuiperAsteroids: canPayWith.kuiperAsteroids ? player.tableau.has(CardName.KUIPER_COOPERATIVE) : false,
  };
}

function expandCardToPlay(input: SelectCardToPlay<IProjectCard | IStandardProjectCard>, player: IPlayer): Array<Choice> {
  const result: Array<Choice> = [];
  input.cards.forEach((card, i) => {
    if (input.config?.enabled?.[i] === false) {
      return;
    }
    const details = input.extras.get(card.name);
    let reserveUnits = details?.reserveUnits ?? Units.EMPTY;
    let cost: number;
    let options: Partial<PaymentOptions>;
    if (isIStandardProjectCard(card)) {
      if (details?.overriddenCost === undefined && !card.canAct(player)) {
        return;
      }
      cost = details?.overriddenCost ?? card.getAdjustedCost(player);
      options = standardProjectOptions(card, player);
    } else {
      const afford = player.affordOptionsForCard(card);
      cost = afford.cost;
      options = afford;
      // With Reds ruling, raising TR costs extra M€ that must be left over after paying for the card.
      const redsCost = TurmoilHandler.computeTerraformRatingBump(player, afford.tr) * REDS_RULING_POLICY_COST;
      if (redsCost > 0) {
        reserveUnits = {...reserveUnits, megacredits: reserveUnits.megacredits + redsCost};
      }
    }
    for (const payment of buildPayments(player, cost, options, reserveUnits, card.name)) {
      result.push({
        label: `${card.name} [${formatPayment(payment)}]`,
        response: {type: 'projectCard', card: card.name, payment},
      });
    }
  });
  return result;
}

function expandResources(input: SelectResources, limits: ChoiceLimits): Array<Choice> {
  const all = [...compositions(input.count)];
  if (all.length <= limits.maxChoices) {
    return all.map((units) => ({label: `resources ${formatUnits(units)}`, response: {type: 'resources', units}}));
  }
  return [{
    label: 'resources (one at a time)',
    resolve: async (ask) => {
      const units = {...Units.EMPTY};
      for (let i = 0; i < input.count; i++) {
        const index = await ask(`resources ${formatUnits(units)}: pick another`,
          Units.keys.map((key) => ({label: `add ${key}`, response: {type: 'resource', resource: key}})), input);
        const key = Units.keys[index];
        if (key === undefined) {
          throw new Error(`Policy chose ${index} of ${Units.keys.length} choices`);
        }
        units[key]++;
      }
      return {type: 'resources', units};
    },
  }];
}

function expandProductionToLose(input: SelectProductionToLose, player: IPlayer, limits: ChoiceLimits): Array<Choice> {
  const result: Array<Choice> = [];
  for (const units of compositions(input.unitsToLose)) {
    if (!player.production.canAdjust(Units.negative(units))) {
      continue;
    }
    const pairs = Units.values(units).reduce((acc, count) => acc + Math.floor(count / 2), 0);
    if (pairs < input.pairs) {
      continue;
    }
    result.push({label: `lose ${formatUnits(units)}`, response: {type: 'productionToLose', units}});
    if (result.length >= limits.maxChoices) {
      break;
    }
  }
  return result;
}
