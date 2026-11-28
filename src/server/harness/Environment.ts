import {Database} from '@/server/database/Database';
import {IDatabase} from '@/server/database/IDatabase';
import {GameLoader} from '@/server/database/GameLoader';
import {IGameLoader} from '@/server/database/IGameLoader';
import {SerializedGame} from '@/server/SerializedGame';
import {globalInitialize} from '@/server/globalInitialize';

const NO_DATABASE: IDatabase = {
  markFinished: () => Promise.resolve(),
  deleteGameNbrSaves: () => Promise.resolve(),
  getPlayerCount: () => Promise.resolve(0),
  getGame: () => Promise.reject(new Error('The harness keeps no saved games')),
  getGameId: () => Promise.reject(new Error('The harness keeps no saved games')),
  getGameVersion: () => Promise.resolve({} as SerializedGame),
  getGameIds: () => Promise.resolve([]),
  getSaveIds: () => Promise.resolve([]),
  initialize: () => Promise.resolve(),
  saveGameResults: () => {},
  saveGame: () => Promise.resolve(),
  purgeUnfinishedGames: () => Promise.resolve([]),
  compressCompletedGames: () => Promise.resolve(),
  stats: () => Promise.resolve({}),
  storeParticipants: () => Promise.resolve(),
  getParticipants: () => Promise.resolve([]),
  createSession: () => Promise.resolve(),
  deleteSession: () => Promise.resolve(),
  getSessions: () => Promise.resolve([]),
  deleteExpiredSessions: () => Promise.resolve(0),
};

const NO_GAME_LOADER: IGameLoader = {
  add: () => Promise.resolve(),
  getIds: () => Promise.resolve([]),
  getGame: () => Promise.resolve(undefined),
  restoreGameAt: () => Promise.reject(new Error('The harness does not support undo')),
  mark: () => {},
  saveGame: () => Promise.resolve(),
  completeGame: () => Promise.resolve(),
  maintenance: () => Promise.resolve(),
};

let installed = false;

/**
 * Prepares the engine to run games in memory, with no database and no game cache.
 *
 * Safe to call more than once. Call it before creating any game.
 */
export function installHarnessEnvironment(): void {
  if (installed) {
    return;
  }
  installed = true;
  Database.getInstance = () => NO_DATABASE;
  GameLoader.getInstance = () => NO_GAME_LOADER;
  globalInitialize();
}
