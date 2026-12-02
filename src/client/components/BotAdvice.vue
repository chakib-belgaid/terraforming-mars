<template>
  <div v-if="state !== 'off'" class="bot-advice">
    <div class="bot-advice-title">
      <span v-i18n>tmbot suggests</span>
      <span v-if="state === 'thinking'" class="bot-advice-status" v-i18n>(thinking)</span>
      <span v-if="state === 'none'" class="bot-advice-status" v-i18n>(no suggestion)</span>
    </div>
    <ol v-if="advice !== undefined" class="bot-advice-choices">
      <li v-for="(label, i) in advice.labels" :key="i">{{ label }}</li>
      <li v-if="advice.labels.length === 0" v-i18n>The only choice</li>
    </ol>
    <div v-if="suggestsSpace" class="bot-advice-status" v-i18n>The space is highlighted on the board.</div>
    <AppButton v-if="advice !== undefined" title="Play it" @click="play" />
    <textarea class="bot-advice-reason"
      rows="2"
      :value="reason"
      :placeholder="$t('Why? Sent with your answer, whichever it is.')"
      @input="emit('update:reason', ($event.target as HTMLTextAreaElement).value)"
      @keydown.stop></textarea>
  </div>
</template>

<script lang="ts">
/* Whether the server gives advice: unknown until it first answers. The panel stays hidden until it does. */
let adviceOn: boolean | undefined;

/** for testing */
export function forgetWhetherAdviceIsOn(): void {
  adviceOn = undefined;
}
</script>

<script setup lang="ts">
import {computed, onMounted, onUnmounted, ref} from 'vue';
import AppButton from '@/client/components/common/AppButton.vue';
import {paths} from '@/common/app/paths';
import {statusCode} from '@/common/http/statusCode';
import {InputResponse} from '@/common/inputs/InputResponse';
import {AdviceModel, AdviceResponseModel} from '@/common/models/AdviceModel';

const props = defineProps<{
  playerId: string;
  /** The request the player is answering; a suggestion for any other is ignored. */
  requestId: string | undefined;
  /** The player's explanation, sent with their next answer. */
  reason: string;
}>();

const emit = defineEmits<{
  'play': [response: InputResponse];
  'update:reason': [reason: string];
}>();

const SUGGESTED_SPACE = 'board-space--suggested';

/* Ids of the spaces named anywhere in `value`, a response or part of one. */
function spaceIds(value: unknown): Array<string> {
  if (typeof value !== 'object' || value === null) {
    return [];
  }
  const own = 'spaceId' in value && typeof value.spaceId === 'string' ? [value.spaceId] : [];
  return own.concat(Object.values(value).flatMap(spaceIds));
}

const state = ref<'off' | 'thinking' | 'ready' | 'none'>(adviceOn === true ? 'thinking' : 'off');
const advice = ref<AdviceModel | undefined>(undefined);
const suggestsSpace = computed(() => advice.value !== undefined && spaceIds(advice.value.response).length > 0);

function play() {
  if (advice.value !== undefined) {
    emit('play', advice.value.response);
  }
}

onMounted(async () => {
  if (props.requestId === undefined || adviceOn === false) {
    return;
  }
  try {
    const response = await fetch(`${paths.API_TMBOT_ADVICE}?id=${props.playerId}`);
    if (response.status === statusCode.notFound) {
      adviceOn = false;
      state.value = 'off';
      return;
    }
    adviceOn = true;
    const body: AdviceResponseModel | undefined = response.ok ? await response.json() : undefined;
    if (body?.advice !== undefined && body.advice.requestId === props.requestId) {
      advice.value = body.advice;
      state.value = 'ready';
      for (const id of spaceIds(body.advice.response)) {
        document.querySelectorAll(`.board-space-${id}`).forEach((space) => space.classList.add(SUGGESTED_SPACE));
      }
    } else {
      state.value = 'none';
    }
  } catch (e) {
    console.warn('Unable to get the bot\'s suggestion', e);
    state.value = adviceOn === true ? 'none' : 'off';
  }
});

onUnmounted(() => {
  document.querySelectorAll(`.${SUGGESTED_SPACE}`).forEach((space) => space.classList.remove(SUGGESTED_SPACE));
});
</script>

<style scoped>
.bot-advice {
  margin: 8px 0 12px;
  padding: 8px 12px;
  border: 1px solid #5b8fd6;
  border-radius: 6px;
  background: rgba(20, 40, 70, 0.6);
  max-width: 720px;
}

.bot-advice-title {
  font-weight: bold;
  margin-bottom: 4px;
}

.bot-advice-status {
  font-weight: normal;
  margin-left: 6px;
  opacity: 0.7;
}

.bot-advice-choices {
  margin: 4px 0 8px;
  padding-left: 20px;
}

.bot-advice-reason {
  display: block;
  width: 100%;
  margin-top: 8px;
  box-sizing: border-box;
}
</style>
