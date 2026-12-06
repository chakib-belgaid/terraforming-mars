<template>
  <dialog
    ref="dialogRef"
    class="bot-seat-dialog"
    aria-labelledby="bot-seat-dialog-title"
    v-bind="dialogExtraAttrs"
    @pointerdown="onDialogPointerDown"
    @pointerup="onDialogPointerUp"
    @close="onDialogClose"
  >
    <div class="bot-seat-dialog-header">
      <h1 id="bot-seat-dialog-title" class="bot-seat-dialog-title" v-i18n>Add bot to running game</h1>
      <form method="dialog">
        <button type="submit" class="bot-seat-close" v-i18n>Close</button>
      </form>
    </div>

    <div v-if="difficulties.length > 1" class="bot-seat-section">
      <div id="bot-seat-difficulty-label" class="bot-seat-label" v-i18n>Bot difficulty</div>
      <div class="bot-seat-difficulty-group" role="radiogroup" aria-labelledby="bot-seat-difficulty-label">
        <template v-for="tier in difficulties" :key="tier">
          <input
            :id="'bot-seat-tier-' + tier"
            v-model="selectedDifficulty"
            type="radio"
            name="botSeatDifficulty"
            :value="tier"
            class="bot-seat-tier-input"
          >
          <label :for="'bot-seat-tier-' + tier" class="bot-seat-tier-pill">
            {{ difficultyLabel(tier) }}
          </label>
        </template>
      </div>
    </div>

    <form class="bot-seat-form" @submit.prevent="submitLink">
      <label for="bot-seat-link-input" class="bot-seat-label" v-i18n>Game or player link</label>
      <p id="bot-seat-link-hint" class="bot-seat-hint" v-i18n>
        Paste a player link (.../player?id=p...) to assign that seat directly, or a game link (.../game?id=g...) to pick a seat.
      </p>
      <div class="bot-seat-input-row">
        <input
          id="bot-seat-link-input"
          ref="inputRef"
          v-model="linkInput"
          type="text"
          class="bot-seat-input"
          placeholder="http://localhost:8080/player?id=p... or .../game?id=g..."
          autocomplete="off"
          spellcheck="false"
          :aria-describedby="errorMessage !== undefined ? 'bot-seat-link-hint bot-seat-error' : 'bot-seat-link-hint'"
          :aria-invalid="errorMessage !== undefined ? 'true' : undefined"
          autofocus
        >
        <button type="submit" class="bot-seat-submit" :disabled="busy">
          {{ primaryActionLabel }}
        </button>
      </div>
    </form>

    <div v-if="errorMessage !== undefined" id="bot-seat-error" class="bot-seat-error" role="alert">
      {{ errorMessage }}
    </div>

    <div v-if="statusMessage !== undefined" class="bot-seat-status" role="status" aria-live="polite">
      {{ statusMessage }}
    </div>

    <div v-if="seatsToRender.length > 0" class="bot-seat-results">
      <div class="bot-seat-results-header">
        <span v-if="loadedGame !== undefined">
          <span v-i18n>Game</span> <code>{{ loadedGame.game }}</code>
          <span v-if="loadedGame.phase === 'end'" class="bot-seat-ended">(<span v-i18n>ended</span>)</span>
        </span>
        <span v-else-if="loadedSeat !== undefined">
          <span v-i18n>Game</span> <code>{{ loadedSeat.game }}</code>
          <span v-if="loadedSeat.phase === 'end'" class="bot-seat-ended">(<span v-i18n>ended</span>)</span>
        </span>
      </div>
      <ul class="bot-seat-list" role="list">
        <li v-for="seat in seatsToRender" :key="seat.id" class="bot-seat-row">
          <span :class="'bot-seat-cube ' + playerColorClass(seat.color, 'bg')">{{ playerSymbol(seat.color) }}</span>
          <a class="bot-seat-player-link" :href="'player?id=' + seat.id">{{ seat.player }}</a>
          <span class="bot-seat-badge" :class="{'bot-seat-badge--bot': seat.bot}">
            {{ seatBadgeText(seat) }}
          </span>
          <div class="bot-seat-row-actions">
            <button
              v-if="!seat.bot"
              type="button"
              class="bot-seat-btn bot-seat-btn--assign"
              :disabled="busy"
              :aria-label="`${$t('Assign bot')} (${difficultyLabel(selectedDifficulty)}) — ${seat.player}`"
              @click="assignSeat(seat.id)"
            >
              {{ $t('Assign bot') }} ({{ difficultyLabel(selectedDifficulty) }})
            </button>
            <button
              v-else-if="seat.difficulty !== selectedDifficulty"
              type="button"
              class="bot-seat-btn bot-seat-btn--assign"
              :disabled="busy"
              :aria-label="`${$t('Set')} ${difficultyLabel(selectedDifficulty)} — ${seat.player}`"
              @click="assignSeat(seat.id)"
            >
              {{ $t('Set') }} {{ difficultyLabel(selectedDifficulty) }}
            </button>
            <button
              v-if="seat.bot && seat.releasable"
              type="button"
              class="bot-seat-btn bot-seat-btn--release"
              :disabled="busy"
              :aria-label="`${$t('Release')} ${seat.player}`"
              @click="releaseSeat(seat.id)"
            >
              <span v-i18n>Release</span>
            </button>
          </div>
        </li>
      </ul>
    </div>
  </dialog>
</template>

<script setup lang="ts">
import {computed, nextTick, ref, watch} from 'vue';
import {paths} from '@/common/app/paths';
import {PlayerId} from '@/common/Types';
import {BOT_NAME_PREFIX, BotDifficulty, DEFAULT_BOT_DIFFICULTY} from '@/common/bots/botNames';
import {parseBotLink} from '@/common/bots/botLink';
import {BotGameSeatsModel, BotSeatStatusModel} from '@/common/models/BotStatusModel';
import {playerColorClass} from '@/common/utils/utils';
import {playerSymbol} from '@/client/utils/playerSymbol';
import {$t} from '@/client/directives/i18n';

const props = withDefaults(defineProps<{
  difficulties?: ReadonlyArray<BotDifficulty>;
  initialLink?: string;
}>(), {
  difficulties: () => ['easy', DEFAULT_BOT_DIFFICULTY],
  initialLink: '',
});

const emit = defineEmits<{
  updated: [];
}>();

const dialogExtraAttrs: Record<string, string> = {closedby: 'any'};

const dialogRef = ref<HTMLDialogElement | undefined>(undefined);
const inputRef = ref<HTMLInputElement | undefined>(undefined);
const linkInput = ref(props.initialLink);
const selectedDifficulty = ref<BotDifficulty>(DEFAULT_BOT_DIFFICULTY);
const busy = ref(false);
const errorMessage = ref<string | undefined>(undefined);
const statusMessage = ref<string | undefined>(undefined);
const loadedGame = ref<BotGameSeatsModel | undefined>(undefined);
const loadedSeat = ref<BotSeatStatusModel | undefined>(undefined);
const pressedOutside = ref(false);

watch(() => props.difficulties, (tiers) => {
  if (tiers.length > 0 && !tiers.includes(selectedDifficulty.value)) {
    selectedDifficulty.value = tiers[tiers.length - 1];
  }
}, {immediate: true});

const parsedTarget = computed(() => parseBotLink(linkInput.value));

const primaryActionLabel = computed((): string => {
  if (parsedTarget.value?.kind === 'game') {
    return $t('Load seats');
  }
  return $t('Assign bot');
});

const seatsToRender = computed((): ReadonlyArray<BotSeatStatusModel> => {
  if (loadedGame.value !== undefined) {
    return loadedGame.value.seats;
  }
  if (loadedSeat.value !== undefined) {
    return [loadedSeat.value];
  }
  return [];
});

function difficultyLabel(tier: BotDifficulty): string {
  switch (tier) {
  case 'easy': return $t('Easy');
  case 'medium': return $t('Medium');
  case 'hard': return $t('Hard');
  }
}

function seatBadgeText(seat: BotSeatStatusModel): string {
  if (!seat.bot) {
    return $t('Human');
  }
  const tier = seat.difficulty ?? DEFAULT_BOT_DIFFICULTY;
  return `${BOT_NAME_PREFIX} (${tier})`;
}

async function readErrorMessage(response: Response, foreignHost: string | undefined, fallback: string): Promise<string> {
  if (response.status === 404 && foreignHost !== undefined && foreignHost !== window.location.host) {
    return `Not found on ${window.location.host}. Links from ${foreignHost} belong to another server.`;
  }
  try {
    const text = (await response.text()).trim();
    if (text.length > 0) {
      return text;
    }
  } catch {
    // Fall back to default message.
  }
  return fallback;
}

async function loadGameSeats(gameId: string, host?: string): Promise<void> {
  busy.value = true;
  errorMessage.value = undefined;
  try {
    const response = await fetch(`${paths.API_TMBOT}?gameId=${encodeURIComponent(gameId)}`);
    if (!response.ok) {
      errorMessage.value = await readErrorMessage(response, host, $t('Could not find a game for that link.'));
      return;
    }
    loadedGame.value = await response.json();
    loadedSeat.value = undefined;
  } catch {
    errorMessage.value = $t('Could not reach the server. Please try again.');
  } finally {
    busy.value = false;
  }
}

function syncUpdatedSeat(updated: BotSeatStatusModel): void {
  if (loadedGame.value !== undefined && loadedGame.value.game === updated.game) {
    loadedGame.value = {
      ...loadedGame.value,
      phase: updated.phase,
      seats: loadedGame.value.seats.map((seat) => seat.id === updated.id ? updated : seat),
    };
  } else {
    loadedGame.value = undefined;
    loadedSeat.value = updated;
  }
}

async function mutateSeat(playerId: PlayerId, release: boolean, difficulty?: BotDifficulty, host?: string): Promise<void> {
  busy.value = true;
  errorMessage.value = undefined;
  statusMessage.value = undefined;
  try {
    const response = await fetch(paths.API_TMBOT, {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({
        id: playerId,
        release,
        ...(!release && difficulty !== undefined ? {difficulty} : {}),
      }),
    });
    if (!response.ok) {
      errorMessage.value = await readErrorMessage(response, host, $t('Could not update that player seat.'));
      return;
    }
    const updated: BotSeatStatusModel = await response.json();
    syncUpdatedSeat(updated);
    if (updated.bot) {
      const tier = updated.difficulty ?? DEFAULT_BOT_DIFFICULTY;
      statusMessage.value = `${updated.player} (${updated.color}) is now played by ${BOT_NAME_PREFIX} (${tier}).`;
    } else {
      statusMessage.value = `${updated.player} (${updated.color}) returned to human control.`;
    }
    emit('updated');
  } catch {
    errorMessage.value = $t('Could not reach the server. Please try again.');
  } finally {
    busy.value = false;
  }
}

async function assignSeat(playerId: PlayerId): Promise<void> {
  await mutateSeat(playerId, false, selectedDifficulty.value);
}

async function releaseSeat(playerId: PlayerId): Promise<void> {
  await mutateSeat(playerId, true);
}

async function submitLink(): Promise<void> {
  statusMessage.value = undefined;
  const target = parseBotLink(linkInput.value);
  if (target === undefined) {
    errorMessage.value = $t('Enter a valid game link (.../game?id=g...) or player link (.../player?id=p...).');
    return;
  }
  if (target.kind === 'spectator') {
    errorMessage.value = $t('Spectator links cannot control a seat. Paste a game link (.../game?id=g...) or player link (.../player?id=p...).');
    return;
  }
  if (target.kind === 'game') {
    await loadGameSeats(target.id, target.host);
    return;
  }
  await mutateSeat(target.id, false, selectedDifficulty.value, target.host);
}

function isOutsideDialog(event: PointerEvent, dialog: HTMLDialogElement): boolean {
  const rect = dialog.getBoundingClientRect();
  if (rect.width === 0 && rect.height === 0) {
    return false;
  }
  return event.clientX < rect.left || event.clientX > rect.right || event.clientY < rect.top || event.clientY > rect.bottom;
}

function onDialogPointerDown(event: PointerEvent): void {
  const dialog = dialogRef.value;
  if (dialog === undefined || (typeof HTMLDialogElement !== 'undefined' && 'closedBy' in HTMLDialogElement.prototype)) {
    return;
  }
  pressedOutside.value = isOutsideDialog(event, dialog);
}

function onDialogPointerUp(event: PointerEvent): void {
  const dialog = dialogRef.value;
  if (dialog === undefined || (typeof HTMLDialogElement !== 'undefined' && 'closedBy' in HTMLDialogElement.prototype)) {
    return;
  }
  if (pressedOutside.value && isOutsideDialog(event, dialog)) {
    dialog.close?.();
  }
  pressedOutside.value = false;
}

function onDialogClose(): void {
  if (dialogRef.value !== undefined) {
    dialogRef.value.returnValue = '';
  }
  pressedOutside.value = false;
}

/** Opens the modal dialog, optionally pre-loading `prefillLink`. */
async function open(prefillLink?: string): Promise<void> {
  errorMessage.value = undefined;
  statusMessage.value = undefined;
  const nextLink = prefillLink ?? props.initialLink;
  linkInput.value = nextLink;
  if (nextLink.trim().length === 0) {
    loadedGame.value = undefined;
    loadedSeat.value = undefined;
  }
  const dialog = dialogRef.value;
  if (dialog !== undefined && !dialog.open) {
    if (typeof dialog.showModal === 'function') {
      dialog.showModal();
    } else {
      dialog.setAttribute('open', '');
    }
  }
  await nextTick();
  inputRef.value?.focus();
  const target = parseBotLink(nextLink);
  if (target?.kind === 'game') {
    await loadGameSeats(target.id, target.host);
  }
}

defineExpose({
  open,
  submitLink,
});
</script>

<style scoped>
.bot-seat-dialog {
  box-sizing: border-box;
  inline-size: min(92dvw, 620px);
  max-block-size: 90dvh;
  margin: auto;
  padding: 20px 22px;
  border: 1px solid rgba(255, 255, 255, 0.22);
  border-radius: 12px;
  background: #141414;
  color: #eee;
  box-shadow: 0 18px 48px rgba(0, 0, 0, 0.75);
  overflow-y: auto;
}

.bot-seat-dialog:modal {
  overscroll-behavior: contain;
}

.bot-seat-dialog::backdrop {
  overflow: hidden;
  overscroll-behavior: contain;
  background: rgba(0, 0, 0, 0.72);
}

.bot-seat-dialog-header {
  display: flex;
  align-items: safe center;
  justify-content: space-between;
  gap: 12px;
  margin-block-end: 14px;
}

.bot-seat-dialog-title {
  margin: 0;
  padding: 0;
  font-size: 24px;
  line-height: 1.2;
  color: #f0d090;
}

.bot-seat-close {
  min-block-size: 40px;
  padding: 6px 14px;
  border: 1px solid rgba(255, 255, 255, 0.24);
  border-radius: 8px;
  background: #262626;
  color: #ddd;
  font-family: inherit;
  font-size: 15px;
  cursor: pointer;
}

.bot-seat-close:hover {
  background: #3a3a3a;
  color: #fff;
}

.bot-seat-section,
.bot-seat-form {
  margin-block-end: 14px;
}

.bot-seat-label {
  display: block;
  font-size: 16px;
  font-weight: bold;
  color: #ccc;
  margin-block-end: 6px;
}

.bot-seat-hint {
  margin: 0 0 8px;
  font-size: 14px;
  line-height: 1.4;
  color: #aaa;
}

.bot-seat-difficulty-group {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
}

.bot-seat-tier-input {
  opacity: 0;
  position: fixed;
  inline-size: 0;
}

.bot-seat-tier-pill {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  flex: 1 1 96px;
  min-block-size: 44px;
  padding: 8px 14px;
  border: 1px solid rgba(255, 255, 255, 0.2);
  border-radius: 8px;
  background: #242424;
  color: #ccc;
  font-size: 17px;
  cursor: pointer;
  text-align: center;
}

.bot-seat-tier-pill:hover {
  background: #484848;
  color: #fff;
}

.bot-seat-tier-input:checked + .bot-seat-tier-pill {
  background: #c7c7c7;
  color: #000;
  border-color: #c7c7c7;
  font-weight: bold;
}

.bot-seat-tier-input:focus-visible + .bot-seat-tier-pill,
.bot-seat-close:focus-visible,
.bot-seat-input:focus-visible,
.bot-seat-submit:focus-visible,
.bot-seat-btn:focus-visible,
.bot-seat-player-link:focus-visible {
  outline: 3px solid #ffcc64;
  outline-offset: 2px;
}

.bot-seat-input-row {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
}

.bot-seat-input {
  flex: 1 1 260px;
  min-inline-size: 0;
  min-block-size: 44px;
  padding: 8px 12px;
  border: 1px solid rgba(255, 255, 255, 0.28);
  border-radius: 8px;
  background: #0b0b0b;
  color: #f0f0f0;
  font-family: inherit;
  font-size: 15px;
}

.bot-seat-submit {
  min-block-size: 44px;
  padding: 8px 16px;
  border: 1px solid #d4a44c;
  border-radius: 8px;
  background: #3a2b10;
  color: #ffe3a3;
  font-family: inherit;
  font-size: 16px;
  font-weight: bold;
  cursor: pointer;
}

.bot-seat-submit:hover:not(:disabled) {
  background: #523d17;
  color: #fff;
}

.bot-seat-submit:disabled,
.bot-seat-btn:disabled {
  opacity: 0.45;
  cursor: default;
}

.bot-seat-error {
  margin-block-end: 12px;
  padding: 8px 12px;
  border: 1px solid #c94a4a;
  border-radius: 8px;
  background: rgba(160, 32, 32, 0.25);
  color: #ffb3b3;
  font-size: 14px;
}

.bot-seat-status {
  margin-block-end: 12px;
  padding: 8px 12px;
  border: 1px solid #4d945b;
  border-radius: 8px;
  background: rgba(36, 110, 52, 0.25);
  color: #bfeec7;
  font-size: 14px;
}

.bot-seat-results {
  border-block-start: 1px solid rgba(255, 255, 255, 0.14);
  padding-block-start: 12px;
}

.bot-seat-results-header {
  font-size: 14px;
  color: #bbb;
  margin-block-end: 8px;
}

.bot-seat-ended {
  margin-inline-start: 6px;
  color: #e0a858;
}

.bot-seat-list {
  list-style: none;
  margin: 0;
  padding: 0;
  display: flex;
  flex-direction: column;
  gap: 8px;
}

.bot-seat-row {
  display: flex;
  flex-wrap: wrap;
  align-items: safe center;
  gap: 10px;
  padding: 8px 10px;
  border-radius: 8px;
  background: #1e1e1e;
}

.bot-seat-cube {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  inline-size: 24px;
  block-size: 24px;
  border-radius: 4px;
  flex: none;
}

.bot-seat-player-link {
  font-weight: bold;
  color: #eee;
  text-decoration: underline;
  min-inline-size: 0;
}

.bot-seat-badge {
  padding: 2px 8px;
  border-radius: 999px;
  font-size: 13px;
  background: #333;
  color: #ccc;
}

.bot-seat-badge--bot {
  background: #254632;
  color: #b7f0ca;
}

.bot-seat-row-actions {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
  margin-inline-start: auto;
}

.bot-seat-btn {
  min-block-size: 38px;
  padding: 6px 12px;
  border-radius: 6px;
  border: 1px solid rgba(255, 255, 255, 0.22);
  background: #2b2b2b;
  color: #eee;
  font-family: inherit;
  font-size: 14px;
  cursor: pointer;
}

.bot-seat-btn--assign:hover:not(:disabled) {
  background: #3d5a45;
  border-color: #6ab07c;
}

.bot-seat-btn--release:hover:not(:disabled) {
  background: #5a2f2f;
  border-color: #c26b6b;
}
</style>
