/** The id of padding: no card. */
export const PAD = 0;
/** The id of any card the table does not know. */
export const UNKNOWN = 1;

/**
 * The card ids of the table a model was trained with, read from its `cards.json`.
 *
 * Matches `CardTable` in ml/tmbot/cards.py. Each card's static features are part of the model,
 * so only the ids are needed here.
 */
export class CardTable {
  private readonly ids: ReadonlyMap<string, number>;

  constructor(records: ReadonlyArray<{name: string}>) {
    this.ids = new Map(records.map((record, i) => [record.name, i + 2]));
  }

  /** Count of ids, padding and unknown included. */
  public get size(): number {
    return this.ids.size + 2;
  }

  /** The id of the card named `name`, `UNKNOWN` for a card not in the table, `PAD` for none. */
  public id(name: string | undefined): number {
    if (name === undefined) {
      return PAD;
    }
    return this.ids.get(name) ?? UNKNOWN;
  }
}
