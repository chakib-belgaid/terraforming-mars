import {GameId, PlayerId, SpectatorId, isGameId, isPlayerId, isSpectatorId} from '@/common/Types';

/** Parsed target extracted from a pasted Terraforming Mars game or player link. */
export type BotLinkTarget =
  | {kind: 'player', id: PlayerId, host?: string}
  | {kind: 'game', id: GameId, host?: string}
  | {kind: 'spectator', id: SpectatorId, host?: string};

const BARE_ID_PATTERN = /^[pgs][A-Za-z0-9_-]+$/;

function classifyId(rawId: string, host: string | undefined): BotLinkTarget | undefined {
  const id = rawId.trim();
  if (!BARE_ID_PATTERN.test(id)) {
    return undefined;
  }
  if (isPlayerId(id)) {
    return {kind: 'player', id, ...(host !== undefined ? {host} : {})};
  }
  if (isGameId(id)) {
    return {kind: 'game', id, ...(host !== undefined ? {host} : {})};
  }
  if (isSpectatorId(id)) {
    return {kind: 'spectator', id, ...(host !== undefined ? {host} : {})};
  }
  return undefined;
}

/**
 * Extracts a player (`p...`), game (`g...`), or spectator (`s...`) id from a full URL, relative
 * path/query, or bare id string.
 *
 * Returns undefined when `input` does not contain a valid Terraforming Mars participant or game id.
 */
export function parseBotLink(input: string): BotLinkTarget | undefined {
  const trimmed = input.trim();
  if (trimmed.length === 0) {
    return undefined;
  }
  if (!trimmed.includes('?') && !trimmed.includes('/') && !trimmed.includes(':')) {
    return classifyId(trimmed, undefined);
  }
  try {
    const hasScheme = /^[a-zA-Z][a-zA-Z\d+.-]*:\/\//.test(trimmed);
    const url = hasScheme ?
      new URL(trimmed) :
      new URL(trimmed.startsWith('/') ? trimmed : `/${trimmed}`, 'http://placeholder.local');
    const host = hasScheme ? url.host : undefined;
    const idParam = url.searchParams.get('id') ?? url.searchParams.get('gameId');
    if (idParam !== null) {
      return classifyId(idParam, host);
    }
  } catch {
    return undefined;
  }
  return undefined;
}
