<template>
  <div v-if="model !== undefined && model.enabled" class="share-notice" :class="{'share-notice--open': choice === undefined}">
    <template v-if="choice === undefined">
      <div class="share-notice-title" v-i18n>Help train areobot</div>
      <p v-i18n>This server can record your moves to train its AI: the game as you see it and the move you chose. No names, and nothing that leads back to your seat.</p>
      <p v-i18n>The host may publish them in a public dataset. You can stop sharing at any time: your rows are then left out of every later release, but models already trained on them, and copies others downloaded, cannot be changed.</p>
      <p v-if="model.defaultShare" v-i18n>Until you choose, this game shares your moves, as its host set it.</p>
      <p v-else v-i18n>Until you choose, nothing is recorded.</p>
      <AppButton title="Share my moves" @click="share" />
      <AppButton title="Don't share" @click="decline" />
    </template>
    <template v-else>
      <span v-if="model.share" v-i18n>Sharing your moves to train areobot.</span>
      <span v-else v-i18n>Your moves are not shared.</span>
      <template v-if="model.share && contributor !== undefined">
        <span class="share-notice-id">{{ $t('Your contributor id on') }} {{ host }}: <code>{{ contributor }}</code></span>
        <AppButton size="small" title="Copy id" @click="copy" />
        <AppButton size="small" title="Stop sharing" @click="decline" />
      </template>
      <AppButton v-else size="small" title="Share my moves" @click="share" />
    </template>
    <div v-if="model.share && choice === undefined" class="share-notice-id">
      {{ $t('Your contributor id on') }} {{ host }}: <code>{{ contributor }}</code>.
      <span v-i18n>Save it: you need it to have your data removed if this browser forgets it.</span>
    </div>
    <div v-if="saveError" class="share-notice-error" role="alert" v-i18n>Could not save your sharing choice. Please try again.</div>
  </div>
</template>

<script lang="ts">
const CONTRIBUTOR_KEY = 'areobot-contributor';
const CHOICE_KEY = 'areobot-share';

/** Makes a new contributor id: "c" and 24 random hex digits. */
export function newContributorId(): string {
  const bytes = crypto.getRandomValues(new Uint8Array(12));
  return 'c' + Array.from(bytes, (b) => b.toString(16).padStart(2, '0')).join('');
}
</script>

<script setup lang="ts">
import {onMounted, ref} from 'vue';
import AppButton from '@/client/components/common/AppButton.vue';
import {paths} from '@/common/app/paths';
import {ConsentModel, ConsentRequest, isContributorId} from '@/common/models/ConsentModel';
import {safeLocalStorage} from '@/client/utils/SafeLocalStorage';

const props = defineProps<{
  playerId: string;
}>();

const model = ref<ConsentModel | undefined>(undefined);
/** This browser's contributor id on this server, made only once the player shares or the default is to share. */
const contributor = ref<string | undefined>(undefined);
/** The player's own decision, remembered by this browser for every game on this server. */
const choice = ref<'on' | 'off' | undefined>(undefined);
/** True when the latest consent update failed to reach the server and can be retried. */
const saveError = ref(false);
const host = window.location.host;

async function send(request: ConsentRequest): Promise<boolean> {
  try {
    const response = await fetch(`${paths.API_TMBOT_CONSENT}?id=${props.playerId}`, {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify(request),
    });
    if (response.ok) {
      model.value = await response.json();
      saveError.value = false;
      return true;
    }
    saveError.value = true;
    return false;
  } catch (e) {
    console.warn('Unable to save the sharing choice', e);
    saveError.value = true;
    return false;
  }
}

async function share(): Promise<void> {
  const id = contributor.value ?? newContributorId();
  if (await send({contributor: id, share: true})) {
    contributor.value = id;
    choice.value = 'on';
    safeLocalStorage.setItem(CONTRIBUTOR_KEY, id);
    safeLocalStorage.setItem(CHOICE_KEY, 'on');
  }
}

async function decline(): Promise<void> {
  const withdrawn = contributor.value;
  // Retain the contributor id until the server confirms withdrawal so a failed request can be retried.
  if (await send({contributor: withdrawn, share: false})) {
    choice.value = 'off';
    contributor.value = undefined;
    safeLocalStorage.setItem(CHOICE_KEY, 'off');
    // A withdrawn id is never used again: sharing later starts a new one.
    safeLocalStorage.removeItem(CONTRIBUTOR_KEY);
  }
}

function copy(): void {
  if (contributor.value !== undefined) {
    navigator.clipboard?.writeText(contributor.value).catch(() => {});
  }
}

onMounted(async () => {
  const stored = safeLocalStorage.getItem(CHOICE_KEY);
  choice.value = stored === 'on' || stored === 'off' ? stored : undefined;
  const id = safeLocalStorage.getItem(CONTRIBUTOR_KEY);
  contributor.value = isContributorId(id) ? id : undefined;
  try {
    const response = await fetch(`${paths.API_TMBOT_CONSENT}?id=${props.playerId}`);
    if (!response.ok) {
      return;
    }
    model.value = await response.json();
  } catch {
    return;
  }
  if (model.value === undefined || !model.value.enabled) {
    return;
  }
  // This browser's choice carries over to every game on this server.
  if (choice.value === 'off') {
    const pendingWithdrawal = contributor.value;
    if (await send({contributor: pendingWithdrawal, share: false}) && pendingWithdrawal !== undefined) {
      contributor.value = undefined;
      safeLocalStorage.removeItem(CONTRIBUTOR_KEY);
    }
  } else if (choice.value === 'on') {
    const id = contributor.value ?? newContributorId();
    if (await send({contributor: id, share: true})) {
      contributor.value = id;
      safeLocalStorage.setItem(CONTRIBUTOR_KEY, id);
    }
  } else if (model.value.defaultShare) {
    const id = contributor.value ?? newContributorId();
    if (await send({contributor: id})) {
      contributor.value = id;
      safeLocalStorage.setItem(CONTRIBUTOR_KEY, id);
    }
  }
});
</script>

<style scoped>
.share-notice {
  margin: 6px 0 10px;
  padding: 6px 10px;
  border-radius: 6px;
  background: rgba(40, 40, 40, 0.6);
  max-width: 760px;
}

.share-notice--open {
  border: 1px solid #c8a040;
  padding: 10px 14px;
}

.share-notice-title {
  font-weight: bold;
  margin-bottom: 4px;
}

.share-notice-id {
  margin: 0 8px;
}

.share-notice-error {
  color: #f08080;
  margin-top: 6px;
}
</style>
