<template>
  <section v-if="steps.length" class="progress-panel" :class="{ finished: completed, failed }">
    <details :open="active || failed">
      <summary>
        <span v-if="active && !completed" class="spinner" aria-hidden="true"></span>
        <span v-else>{{ failed ? '⚠️' : '✅' }}</span>
        <strong>{{ title }}</strong>
        <small>{{ formatElapsed(displayElapsed) }}</small>
      </summary>
      <ol>
        <li v-for="step in steps" :key="step.stage" :class="step.state">
          <span class="state-icon">{{ stateIcon(step.state) }}</span>
          <div><strong>{{ step.label }}</strong><p>{{ step.message }}</p></div>
          <small>{{ formatElapsed(step.elapsed_ms) }}</small>
        </li>
      </ol>
    </details>
  </section>
</template>

<script setup lang="ts">
import { computed, onBeforeUnmount, ref, watch } from 'vue'
import type { ProgressStep } from '@/utils/progress'

const props = defineProps<{ steps: ProgressStep[]; active: boolean; completed: boolean; failed: boolean; startedAt: number; totalElapsedMs: number }>()
const now = ref(Date.now())
let timer: number | undefined
watch(() => props.active, active => {
  if (timer) window.clearInterval(timer)
  timer = active ? window.setInterval(() => { now.value = Date.now() }, 250) : undefined
}, { immediate: true })
onBeforeUnmount(() => { if (timer) window.clearInterval(timer) })
const displayElapsed = computed(() => props.active ? Math.max(0, now.value - props.startedAt) : props.totalElapsedMs)
const title = computed(() => props.failed ? '规划未完成' : props.completed ? '规划完成' : props.steps[props.steps.length - 1]?.message || '正在规划')
const formatElapsed = (milliseconds: number) => `${(milliseconds / 1000).toFixed(milliseconds < 10000 ? 1 : 0)} 秒`
const stateIcon = (state: ProgressStep['state']) => ({ running: '●', completed: '✓', degraded: '!', failed: '×' }[state])
</script>

<style scoped>
.progress-panel{margin:14px 44px;padding:12px 14px;border:1px solid #c7d2fe;border-radius:13px;background:#f8faff;color:#334155}.progress-panel.failed{border-color:#fed7aa;background:#fff7ed}.progress-panel details>summary{display:flex;align-items:center;gap:9px;cursor:pointer;list-style:none}.progress-panel summary::-webkit-details-marker{display:none}.progress-panel summary strong{flex:1}.progress-panel summary small{color:#64748b}.spinner{width:15px;height:15px;border:2px solid #c7d2fe;border-top-color:#4f46e5;border-radius:50%;animation:spin .8s linear infinite}.progress-panel ol{display:grid;gap:8px;margin:12px 0 0;padding:0;list-style:none}.progress-panel li{display:grid;grid-template-columns:22px 1fr auto;gap:7px;align-items:start}.progress-panel li p{margin:1px 0;color:#64748b;font-size:12px}.progress-panel li small{color:#94a3b8}.state-icon{display:grid;place-items:center;width:19px;height:19px;border-radius:50%;background:#e0e7ff;color:#4f46e5;font-weight:700}li.degraded .state-icon{background:#fef3c7;color:#b45309}li.failed .state-icon{background:#fee2e2;color:#b91c1c}li.completed .state-icon{background:#dcfce7;color:#15803d}@keyframes spin{to{transform:rotate(360deg)}}@media(max-width:760px){.progress-panel{margin:10px 2px}}
</style>
