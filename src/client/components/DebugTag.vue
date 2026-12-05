<template>
  <div class="debug-tag" :title="'built ' + builtAt">
    <span>version {{ head }}</span>
    <span class="debug-tag-separator">·</span>
    <span>model {{ model }}</span>
  </div>
</template>

<script setup lang="ts">
import {onMounted, ref} from 'vue';
import raw_settings from '@/genfiles/settings.json';
import {paths} from '@/common/app/paths';
import {BotStatusModel} from '@/common/models/BotStatusModel';

// Which build and which bot model this server runs, in a corner of every screen.
const head = raw_settings.head;
const builtAt = raw_settings.builtAt;
const model = ref('…');

onMounted(async () => {
  try {
    const response = await fetch(paths.API_TMBOT);
    if (!response.ok) {
      model.value = 'unknown';
      return;
    }
    const status: BotStatusModel = await response.json();
    model.value = status.enabled ? (status.model ?? 'unnamed') : 'off';
  } catch {
    model.value = 'unknown';
  }
});
</script>

<style scoped>
.debug-tag {
  position: fixed;
  right: 6px;
  top: 4px;
  z-index: 10000;
  padding: 1px 6px;
  border-radius: 4px;
  background: rgba(0, 0, 0, 0.5);
  color: #bbb;
  font-family: monospace;
  font-size: 10px;
  pointer-events: none;
  user-select: text;
}

.debug-tag-separator {
  margin: 0 6px;
}
</style>
