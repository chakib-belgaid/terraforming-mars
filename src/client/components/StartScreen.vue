<template>
  <div class="start-screen">
    <div v-i18n class="start-screen-links">
      <div class="start-screen-header start-screen-link--title">
        <div class="start-screen-title-top">TERRAFORMING</div>
        <div class="start-screen-title-bottom">MARS</div>
      </div>
      <a class="start-screen-link start-screen-link--new-game" href="new-game" v-i18n>New game</a>
      <button v-if="botsAvailable" type="button" class="start-screen-link start-screen-link--add-bot" @click="openBotSeatDialog" v-i18n>Add bot to game</button>
      <a v-if="recordingAvailable" class="start-screen-link start-screen-link--train-ai" href="new-game?mode=train" v-i18n>Train AI</a>
      <a class="start-screen-link start-screen-link--how-to-play" href="https://github.com/terraforming-mars/terraforming-mars/wiki/Rulebooks" target="_blank" v-i18n>How to Play</a>
      <a class="start-screen-link start-screen-link--cards-list" href="cards" target="_blank" v-i18n>Cards list</a>
      <a class="start-screen-link start-screen-link--board-game" href="https://boardgamegeek.com/boardgame/167791/terraforming-mars" target="_blank" v-i18n>Board game</a>
      <a class="start-screen-link start-screen-link--about" href="https://github.com/terraforming-mars/terraforming-mars#README" target="_blank" v-i18n>About us</a>
      <a class="start-screen-link start-screen-link--changelog" href="https://github.com/terraforming-mars/terraforming-mars/wiki/Changelog" target="_blank" v-i18n>Whats new?</a>
      <a class="start-screen-link start-screen-link--chat" :href="DISCORD_INVITE" target="_blank" v-i18n>Join us on Discord</a>
      <div class="start-screen-header start-screen-link--languages">
        <LanguageSwitcher />
        <div class="start-screen-version-cont">
          <div class="nowrap start-screen-date"><span v-i18n>deployed</span>: {{ raw_settings.builtAt }}</div>
          <div class="nowrap start-screen-version"><span v-i18n>version</span>: {{ raw_settings.head }}</div>
        </div>
        <div class="source-code">
          <a href="https://github.com/terraforming-mars/terraforming-mars" target="_blank" class="source-code-text">
            <img src="assets/misc/github.png" class="source-code-img">
            source code
          </a>
        </div>
      </div>
    </div>
    <div class="free-floating-preferences-icon">
      <LanguageIcon class="corner-language-icon" />
      <PreferencesIcon />
    </div>
    <BotSeatDialog v-if="botsAvailable" ref="botSeatDialog" :difficulties="botDifficulties" />
  </div>
</template>

<script setup lang="ts">
import { onBeforeUnmount, onMounted, ref } from 'vue';
import BotSeatDialog from '@/client/components/BotSeatDialog.vue';
import LanguageSwitcher from '@/client/components/LanguageSwitcher.vue';
import LanguageIcon from '@/client/components/LanguageIcon.vue';
import PreferencesIcon from '@/client/components/PreferencesIcon.vue';

import raw_settings from '@/genfiles/settings.json';
import * as constants from '@/common/constants';
import {paths} from '@/common/app/paths';
import {BotDifficulty, DEFAULT_BOT_DIFFICULTY} from '@/common/bots/botNames';
import {BotStatusModel} from '@/common/models/BotStatusModel';

const previousViewport = ref('');
/** True when the server plays bot seats. */
const botsAvailable = ref(false);
/** True when the server plays bots and has opt-in move recording enabled. */
const recordingAvailable = ref(false);
/** Difficulty tiers advertised by the server. */
const botDifficulties = ref<ReadonlyArray<BotDifficulty>>(['easy', DEFAULT_BOT_DIFFICULTY]);
const botSeatDialog = ref<InstanceType<typeof BotSeatDialog> | undefined>(undefined);

function openBotSeatDialog(): void {
  void botSeatDialog.value?.open();
}

onMounted(async () => {
  try {
    const response = await fetch(paths.API_TMBOT);
    if (response.ok) {
      const status: BotStatusModel = await response.json();
      botsAvailable.value = status.enabled === true;
      recordingAvailable.value = status.enabled === true && status.recording === true;
      if (Array.isArray(status.difficulties) && status.difficulties.length > 0) {
        botDifficulties.value = status.difficulties;
      }
    }
  } catch {
    // A server that cannot say plays no bots.
  }
});

// Set the viewport width to width=device-width on the start screen so mobile browsers use their actual CSS viewport width.
// The current global viewport is width=1260, which prevents the home page from using the device width on phones.
// This is a temporary solution in order to make this edit scoped to the start screen.
// TODO: Once responsiveness covers the whole project, this code should be removed and the tag in index.html should be updated directly.
onMounted(() => {
  const viewport = document.querySelector('meta[name="viewport"]');
  if (viewport !== null) {
    previousViewport.value = viewport.getAttribute('content') ?? '';
    viewport.setAttribute(
      'content',
      'width=device-width, initial-scale=1, viewport-fit=cover',
    );
  }
});

onBeforeUnmount(() => {
  document
    .querySelector('meta[name="viewport"]')
    ?.setAttribute('content', previousViewport.value);
});

const DISCORD_INVITE = constants.DISCORD_INVITE;
</script>
