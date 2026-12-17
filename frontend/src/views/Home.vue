<template>
  <div class="home-container">
    <section class="page-header">
      <div class="hero-copy"><span class="hero-kicker">PERSONAL TRAVEL DESK</span><h1>把下一趟旅行，<em>安排得恰到好处。</em></h1><p>从灵感、真实交通到逐日行程，Agent 会把每个关键选择整理得清楚、可追溯。</p><div class="hero-tags"><span>✦ 真实 POI 与路线</span><span>◌ 连续对话与记忆</span><span>↗ 可恢复的规划过程</span></div></div>
      <div class="hero-postcard" aria-hidden="true"><span class="postcard-sun">☀</span><span class="postcard-hill hill-one"></span><span class="postcard-hill hill-two"></span><b>GO<br>WANDER</b><small>FROM IDEA<br>TO ITINERARY</small></div>
    </section>
    <div class="workspace">
      <aside class="sessions-panel">
        <a-button class="new-chat" type="primary" block @click="newConversation">＋ 新建旅行对话</a-button>
        <div class="session-title"><span>最近对话</span><small>{{ sessions.length }}</small></div>
        <div v-for="item in sessions" :key="item.id" class="session-row" :class="{ active: item.id === conversationId }">
          <button class="session-select" @click="selectConversation(item.id)"><span>{{ item.title }}</span><small>{{ item.message_count }} 条消息</small></button>
          <a-button type="text" size="small" aria-label="删除会话" @click="removeConversation(item.id)">×</a-button>
        </div>
        <div class="session-title memory-title"><span>旅行偏好</span><small v-if="memories.length">已记住</small></div>
        <div v-for="memory in memories" :key="memory.id" class="memory-row"><span>{{ memory.value }}</span><a @click="forget(memory.id)">删除</a></div>
        <a-button v-if="memories.length" size="small" block @click="forget()">清空记忆</a-button>
      </aside>
      <a-card class="chat-card" :bordered="false">
        <div class="chat-topline"><div><span>旅行管家</span><small>{{ loading ? '正在编排行程' : '随时为你的下一站准备' }}</small></div><span class="live-dot"><i></i>{{ loading ? '处理中' : '已就绪' }}</span></div>
        <div ref="messagesRef" class="messages" aria-live="polite">
          <div v-if="!messages.length" class="welcome"><strong>你好，我是你的旅行管家。</strong><br>告诉我目的地、日期或一个想法，我会逐步协助规划；生成计划后也可以继续修改和追问。</div>
          <template v-for="item in messages" :key="item.id">
            <div class="message" :class="item.role">
              <span class="avatar">{{ item.role === 'assistant' ? '🤖' : '🙂' }}</span><div class="bubble">{{ item.content }}</div>
            </div>
            <TravelRecommendationCards v-if="messageRecommendations(item)" :data="messageRecommendations(item)!" />
          </template>
          <div v-if="sources.length" class="sources"><strong>参考资料</strong><details v-for="source in sources" :key="`${source.document_id}-${source.excerpt}`"><summary>{{ source.title }} · {{ source.verified_at?.slice(0, 10) || source.updated_at.slice(0, 10) }}</summary><div class="source-meta"><span v-if="source.source_dataset">{{ source.source_dataset }}</span><span v-if="source.license">{{ source.license }}</span><span v-if="source.rights_status === 'unverified'" class="rights-warning">许可未确认，仅作参考</span></div><p v-if="source.reference_notice" class="rights-warning">{{ source.reference_notice }}</p><p>{{ source.excerpt }}</p><template v-for="(url, index) in sourceLinks(source)" :key="url"><a :href="url" target="_blank" rel="noopener noreferrer">{{ index ? `来源 ${index + 1}` : '查看来源' }}</a><span v-if="index < sourceLinks(source).length - 1"> · </span></template></details></div>
          <div v-if="currentPlan && ragStatus === 'degraded'" class="rag-alert"><span>知识库未连接：{{ ragMessage }}</span><a @click="checkRagHealth">重新检测</a></div>
          <TripPlanCards v-if="currentPlan" :plan="currentPlan" :version="planVersion" :change-summary="planChange" :rag-ready="ragStatus === 'ready'" :enriching-guides="enrichingGuides" :refreshing-weather="refreshingWeather" @enrich-guides="enrichGuides" @refresh-weather="refreshWeather" />
          <PlanningProgress :steps="progressSteps" :active="loading" :completed="progressCompleted" :failed="progressFailed" :started-at="progressStartedAt" :total-elapsed-ms="progressElapsedMs" />
          <div v-if="toolActivities.length" class="tool-activity"><strong>Harness 工具轨迹</strong><div v-for="item in toolActivities" :key="item.seq" class="tool-row" :class="item.status"><span>{{ item.status === 'running' ? '⏳' : item.status === 'completed' ? '✓' : '!' }} {{ item.tool }}</span><small>{{ item.summary }}<template v-if="item.duration_ms"> · {{ item.duration_ms }}ms</template></small></div></div>
        </div>
        <div class="suggestions"><span>不妨这样问</span><a-button v-for="suggestion in suggestions" :key="suggestion" size="small" @click="sendSuggestion(suggestion)">{{ suggestion }}</a-button></div>
        <div v-if="pendingLocation" class="location-confirmed">📍 已确认出发位置：{{ pendingLocation.text }} <a @click="pendingLocation = undefined">移除</a></div>
        <div v-if="interruptedRunId" class="run-recovery">上次 Agent 运行被中断。<a-button size="small" @click="resumeInterrupted">从检查点恢复</a-button></div>
        <div class="composer"><a-button class="location-button" :loading="locating" :disabled="loading" @click="useCurrentLocation">⌖ <span>当前位置</span></a-button><a-textarea :key="composerVersion" v-model:value="draft" :auto-size="{ minRows: 1, maxRows: 4 }" placeholder="例如：从北京朝阳出发，11月去杭州，比较高铁和飞机" :disabled="loading || !conversationId" @keydown.enter.exact.prevent="submitDraft"/><a-button v-if="loading && currentRunId" danger @click="cancelCurrentRun">取消</a-button><a-button v-else class="send-button" type="primary" :loading="loading" :disabled="!draft.trim() || !conversationId" @click="submitDraft">开始规划 <span>↗</span></a-button></div>
        <p v-if="errorMessage" class="error-message">{{ errorMessage }} <a @click="retryLast">重试</a></p>
      </a-card>
    </div>
  </div>
</template>

<script setup lang="ts">
import { nextTick, onMounted, ref } from 'vue'
import { cancelHarnessRun, createConversation, deleteConversation, deleteMemory, getConversation, getDeviceId, healthCheck, listConversations, listMemories, refreshPlanWeather, resumeHarnessRun, reverseGeocode, streamConversationMessage, streamHarnessEvents, streamPlanGuideEnrichment } from '@/services/api'
import type { ConversationMessage, ConversationSummary, HarnessToolActivity, KnowledgeSource, MemoryItem, TripPlan, TravelRecommendationResponse, UserLocation } from '@/types'
import TravelRecommendationCards from '@/components/TravelRecommendationCards.vue'
import TripPlanCards from '@/components/TripPlanCards.vue'
import PlanningProgress from '@/components/PlanningProgress.vue'
import { failActiveStep, initialProgressStep, updateProgressSteps } from '@/utils/progress'
import { safeExternalUrl } from '@/utils/navigation'
import type { ProgressStep } from '@/utils/progress'

const STORAGE_KEY = 'trip-planner-conversation-id'
const messagesRef = ref<HTMLElement | null>(null)
const conversationId = ref(''); const sessions = ref<ConversationSummary[]>([]); const messages = ref<ConversationMessage[]>([])
const currentPlan = ref<TripPlan | undefined>(); const planVersion = ref(0); const planChange = ref('')
const draft = ref(''); const composerVersion = ref(0); const loading = ref(false); const errorMessage = ref(''); const lastFailed = ref('')
const progressSteps = ref<ProgressStep[]>([]); const progressStartedAt = ref(0); const progressElapsedMs = ref(0); const progressCompleted = ref(false); const progressFailed = ref(false)
const locating = ref(false); const pendingLocation = ref<UserLocation>(); let streamedRecommendations: TravelRecommendationResponse | undefined
const sources = ref<KnowledgeSource[]>([]); const memories = ref<MemoryItem[]>([])
const ragStatus = ref<'unknown' | 'ready' | 'degraded'>('unknown'); const ragMessage = ref('正在检查知识库'); const enrichingGuides = ref(false)
const refreshingWeather = ref(false)
const currentRunId = ref(''); const interruptedRunId = ref(''); const waitingRunId = ref(''); const waitingRunAfter = ref(0); const failedRunId = ref(''); const failedRunAfter = ref(0); const toolActivities = ref<HarnessToolActivity[]>([])
const deviceId = getDeviceId()
const suggestions = ['帮我规划一次旅行', '这份行程适合亲子吗？', '把住宿改为民宿', '有哪些需要提前预约？']
function messageRecommendations (message: ConversationMessage): TravelRecommendationResponse | undefined { return message.metadata?.travel_recommendations as TravelRecommendationResponse | undefined }
function sourceLinks (source: KnowledgeSource): string[] { return [...new Set([...(source.source_urls || []), ...(source.source_url ? [source.source_url] : [])].map(safeExternalUrl).filter((url): url is string => Boolean(url)))] }

async function scrollToBottom () { await nextTick(); if (messagesRef.value) messagesRef.value.scrollTop = messagesRef.value.scrollHeight }
function setConversation (detail: Awaited<ReturnType<typeof getConversation>>) {
  conversationId.value = detail.id; localStorage.setItem(STORAGE_KEY, detail.id); messages.value = detail.messages.filter(item => item.role !== 'system'); currentPlan.value = detail.current_plan; planVersion.value = detail.current_plan_version; planChange.value = ''; pendingLocation.value = undefined
  progressSteps.value = []; progressCompleted.value = false; progressFailed.value = false; progressElapsedMs.value = 0
  currentRunId.value = ''; interruptedRunId.value = detail.latest_run?.status === 'interrupted' ? detail.latest_run.id : ''
  waitingRunId.value = detail.latest_run?.status === 'waiting_input' ? detail.latest_run.id : ''
  waitingRunAfter.value = detail.latest_run?.status === 'waiting_input' ? detail.latest_run.last_event_seq : 0
  failedRunId.value = detail.latest_run?.status === 'failed' ? detail.latest_run.id : ''
  failedRunAfter.value = detail.latest_run?.status === 'failed' ? detail.latest_run.last_event_seq : 0
  if (detail.latest_run && ['queued', 'running', 'cancel_requested'].includes(detail.latest_run.status)) void attachRun(detail.latest_run.id)
  void scrollToBottom()
}
function handleHarnessEvent (event: Parameters<Parameters<typeof streamHarnessEvents>[1]>[0]) {
  if (event.event === 'status') { progressSteps.value = updateProgressSteps(progressSteps.value, event.data); progressElapsedMs.value = event.data.elapsed_ms || progressElapsedMs.value; void scrollToBottom() }
  if (event.event === 'harness_tool') { const index = toolActivities.value.findIndex(item => item.tool === event.data.tool && item.status === 'running'); if (index >= 0 && event.data.status !== 'running') toolActivities.value[index] = event.data; else toolActivities.value.push(event.data); void scrollToBottom() }
  if (event.event === 'message') messages.value.push({ id: Date.now() + 1, role: 'assistant', content: event.data.content, created_at: new Date().toISOString(), metadata: streamedRecommendations ? { travel_recommendations: streamedRecommendations } : {} })
  if (event.event === 'plan') { currentPlan.value = event.data.data; planChange.value = event.data.change_summary; planVersion.value += 1 }
  if (event.event === 'sources') sources.value = event.data.items
  if (event.event === 'travel_recommendations') {
    streamedRecommendations = event.data
    for (let index = messages.value.length - 1; index >= 0; index -= 1) {
      if (messages.value[index].role === 'assistant') {
        messages.value[index].metadata = { ...messages.value[index].metadata, travel_recommendations: event.data }
        break
      }
    }
  }
  if (event.event === 'done') { progressCompleted.value = Boolean(event.data.success); progressElapsedMs.value = event.data.total_elapsed_ms ?? Date.now() - progressStartedAt.value; if (event.data.outcome === 'awaiting_input') waitingRunId.value = currentRunId.value; else waitingRunId.value = ''; failedRunId.value = ''; currentRunId.value = '' }
  if (event.event === 'error') { progressFailed.value = true; progressSteps.value = failActiveStep(progressSteps.value, Date.now() - progressStartedAt.value); errorMessage.value = event.data.message; failedRunId.value = currentRunId.value; currentRunId.value = '' }
}
async function attachRun (runId: string, after = 0) { if (loading.value) return; loading.value = true; currentRunId.value = runId; progressStartedAt.value = Date.now(); try { const lastSeq = await streamHarnessEvents(runId, handleHarnessEvent, after); if (waitingRunId.value === runId) waitingRunAfter.value = lastSeq; if (failedRunId.value === runId) failedRunAfter.value = lastSeq } catch (error: any) { errorMessage.value = error.message || '无法恢复 Agent 事件流。' } finally { loading.value = false; currentRunId.value = '' } }
async function cancelCurrentRun () { if (currentRunId.value) await cancelHarnessRun(currentRunId.value) }
async function resumeInterrupted () { const runId = interruptedRunId.value; if (!runId) return; interruptedRunId.value = ''; await resumeHarnessRun(runId); await attachRun(runId) }
async function refreshSessions () { sessions.value = await listConversations() }
async function newConversation () { const detail = await createConversation(); setConversation(detail); await refreshSessions() }
async function selectConversation (id: string) { if (id === conversationId.value) return; try { setConversation(await getConversation(id)) } catch { await newConversation() } }
async function removeConversation (id: string) { await deleteConversation(id); if (id === conversationId.value) { localStorage.removeItem(STORAGE_KEY); await newConversation() } else await refreshSessions() }
async function refreshMemories () { memories.value = await listMemories(deviceId) }
async function forget (id?: string) { await deleteMemory(deviceId, id); await refreshMemories() }
async function useCurrentLocation () {
  if (!navigator.geolocation) { errorMessage.value = '当前浏览器不支持定位，请手动输入出发地。'; return }
  locating.value = true; errorMessage.value = ''
  navigator.geolocation.getCurrentPosition(async position => {
    try {
      const { longitude, latitude } = position.coords; const resolved = await reverseGeocode(longitude, latitude)
      if (window.confirm(`高德识别当前位置为“${resolved.address}”，是否用于计算第一程接驳？`)) pendingLocation.value = { text: resolved.address, city: resolved.city, longitude, latitude }
    } catch (error: any) { errorMessage.value = error.message || '暂时无法识别当前位置，请手动输入。' }
    finally { locating.value = false }
  }, () => { locating.value = false; errorMessage.value = '未获得定位权限，你仍可在对话中手动输入出发地。' }, { enableHighAccuracy: false, timeout: 10000, maximumAge: 300000 })
}
async function checkRagHealth () { try { const health = await healthCheck(); const rag = health.components?.rag; ragStatus.value = rag?.status || 'degraded'; ragMessage.value = rag?.message || '知识库健康状态未知' } catch { ragStatus.value = 'degraded'; ragMessage.value = '无法连接后端健康检查' } }
async function bootstrap () { try { await Promise.all([refreshSessions(), refreshMemories(), checkRagHealth()]); const saved = localStorage.getItem(STORAGE_KEY); if (saved) setConversation(await getConversation(saved)); else await newConversation() } catch { await newConversation() } }

async function enrichGuides () {
  if (!currentPlan.value || loading.value || enrichingGuides.value) return
  await checkRagHealth()
  if (ragStatus.value !== 'ready') { errorMessage.value = ragMessage.value; return }
  loading.value = true; enrichingGuides.value = true; errorMessage.value = ''
  progressStartedAt.value = Date.now(); progressElapsedMs.value = 0; progressCompleted.value = false; progressFailed.value = false; progressSteps.value = []
  try {
    await streamPlanGuideEnrichment(conversationId.value, event => {
      if (event.event === 'status') { progressSteps.value = updateProgressSteps(progressSteps.value, event.data); progressElapsedMs.value = event.data.elapsed_ms || progressElapsedMs.value; void scrollToBottom() }
      if (event.event === 'plan') { currentPlan.value = event.data.data; planChange.value = event.data.change_summary; planVersion.value = event.data.version ?? planVersion.value + 1 }
      if (event.event === 'sources') sources.value = event.data.items
      if (event.event === 'message') messages.value.push({ id: Date.now() + 1, role: 'assistant', content: event.data.content, created_at: new Date().toISOString(), metadata: {} })
      if (event.event === 'done') { progressCompleted.value = true; progressElapsedMs.value = event.data.total_elapsed_ms ?? Date.now() - progressStartedAt.value }
      if (event.event === 'error') throw new Error(event.data.message)
    })
    await refreshSessions(); await scrollToBottom()
  } catch (error: any) { progressFailed.value = true; progressElapsedMs.value = Date.now() - progressStartedAt.value; progressSteps.value = failActiveStep(progressSteps.value, progressElapsedMs.value); errorMessage.value = error.message || '攻略补全失败，请重试。'; await checkRagHealth() }
  finally { loading.value = false; enrichingGuides.value = false }
}
async function refreshWeather () {
  if (!currentPlan.value || refreshingWeather.value) return
  refreshingWeather.value = true; errorMessage.value = ''
  try {
    const result = await refreshPlanWeather(conversationId.value)
    currentPlan.value = result.plan; planVersion.value = result.version; planChange.value = '刷新高德天气预报'
    messages.value.push({ id: Date.now(), role: 'assistant', content: result.message, created_at: new Date().toISOString(), metadata: {} })
    await refreshSessions(); await scrollToBottom()
  } catch (error: any) { errorMessage.value = error.message || '天气刷新失败，请稍后重试。' }
  finally { refreshingWeather.value = false }
}
async function sendMessage (raw: string) {
  const content = raw.trim(); if (!content || loading.value || !conversationId.value) return
  errorMessage.value = ''; lastFailed.value = ''; failedRunId.value = ''; loading.value = true
  progressStartedAt.value = Date.now(); progressElapsedMs.value = 0; progressCompleted.value = false; progressFailed.value = false; progressSteps.value = [initialProgressStep()]
  const optimistic: ConversationMessage = { id: Date.now(), role: 'user', content, created_at: new Date().toISOString(), metadata: {} }; messages.value.push(optimistic); await scrollToBottom()
  try {
    sources.value = []; streamedRecommendations = undefined; toolActivities.value = []
    if (waitingRunId.value) {
      const runId = waitingRunId.value; const after = waitingRunAfter.value
      waitingRunId.value = ''; currentRunId.value = runId
      await resumeHarnessRun(runId, content)
      const lastSeq = await streamHarnessEvents(runId, handleHarnessEvent, after)
      if (waitingRunId.value === runId) waitingRunAfter.value = lastSeq
      if (failedRunId.value === runId) failedRunAfter.value = lastSeq
    } else {
      const lastSeq = await streamConversationMessage(conversationId.value, content, deviceId, handleHarnessEvent, pendingLocation.value, runId => { currentRunId.value = runId })
      if (waitingRunId.value) waitingRunAfter.value = lastSeq
      if (failedRunId.value) failedRunAfter.value = lastSeq
    }
    await refreshSessions(); await refreshMemories(); await scrollToBottom()
  } catch (error: any) { progressFailed.value = true; progressElapsedMs.value = Date.now() - progressStartedAt.value; progressSteps.value = failActiveStep(progressSteps.value, progressElapsedMs.value); errorMessage.value = error.message || '网络或服务错误，请重试。'; lastFailed.value = content }
  finally { loading.value = false }
}
function submitDraft () {
  const content = draft.value.trim()
  if (!content || loading.value || !conversationId.value) return
  clearComposer()
  void sendMessage(content)
}
function sendSuggestion (suggestion: string) {
  if (loading.value || !conversationId.value) return
  clearComposer()
  void sendMessage(suggestion)
}
function clearComposer () {
  // Ant Design Textarea can emit a late value update around Enter/IME events. Remounting
  // the controlled component prevents that stale internal value from being written back.
  draft.value = ''
  composerVersion.value += 1
}
async function retryLast () {
  if (failedRunId.value && !loading.value) {
    const runId = failedRunId.value; const after = failedRunAfter.value
    failedRunId.value = ''; errorMessage.value = ''
    try {
      await resumeHarnessRun(runId)
      await attachRun(runId, after)
    } catch (error: any) {
      failedRunId.value = runId
      errorMessage.value = error.message || '恢复 Agent 运行失败，请稍后重试。'
    }
    return
  }
  if (lastFailed.value) void sendMessage(lastFailed.value)
}
onMounted(bootstrap)
</script>

<style scoped>
.home-container{min-height:100vh;padding:36px 20px;background:linear-gradient(135deg,#667eea,#764ba2)}.page-header{color:#fff;text-align:center;margin-bottom:22px}.page-header h1{margin:6px 0;font-size:38px;font-weight:800}.page-header p{margin:0;opacity:.9}.hero-icon{font-size:44px}.workspace{max-width:1120px;margin:auto;display:grid;grid-template-columns:250px minmax(0,1fr);gap:16px}.sessions-panel{padding:14px;border-radius:16px;background:rgba(255,255,255,.96);height:fit-content;max-height:70vh;overflow:auto}.session-title{margin:18px 4px 8px;color:#64748b;font-size:12px}.session-row{display:flex;align-items:center;margin:3px 0;border-radius:9px}.session-row.active{background:#e9edff}.session-select{border:0;background:none;text-align:left;min-width:0;flex:1;padding:8px;cursor:pointer}.session-select span,.session-select small{display:block;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}.session-select small{color:#94a3b8;margin-top:2px}.memory-row{display:flex;gap:5px;padding:4px 0;font-size:12px}.memory-row span{flex:1}.chat-card{border-radius:18px;box-shadow:0 18px 45px rgba(34,20,89,.28)}.messages{height:min(61vh,620px);min-height:400px;overflow-y:auto;padding:4px 4px 20px}.welcome{margin:22px 10px;padding:16px;border-radius:12px;background:#f2f4f8;line-height:1.7;color:#475569}.message{display:flex;gap:10px;margin:16px 0;align-items:flex-start}.message.user{flex-direction:row-reverse}.avatar{flex:0 0 34px;width:34px;height:34px;border-radius:50%;display:grid;place-items:center;background:#edf0ff}.bubble{max-width:78%;padding:12px 16px;border-radius:4px 16px 16px;background:#f2f4f8;color:#273142;line-height:1.6;white-space:pre-wrap}.user .bubble{border-radius:16px 4px 16px 16px;background:#667eea;color:#fff}.typing{color:#667eea}.sources{margin:10px 44px;padding:10px;border:1px solid #dbe4ff;border-radius:10px;background:#f8faff}.sources details{margin-top:6px}.sources p{margin:5px 0;font-size:13px}.plan-bubble{max-width:calc(100% - 44px);width:100%;white-space:normal}.plan-bubble h2{margin:0 0 4px;color:#4051ae}.plan-bubble h3{margin:0 0 6px;font-size:16px;color:#4051ae}.plan-bubble p{margin:6px 0}.plan-bubble small{font-weight:normal;color:#64748b}.plan-meta{color:#6b7280}.change-summary{padding:8px;background:#fff4db;border-radius:8px;color:#8a5600}.day-plan,.weather-summary{margin-top:14px;padding:12px;border-radius:10px;background:#fff;border:1px solid #e2e6f7}.budget-summary{padding:10px!important;border-radius:8px;background:#e9edff;color:#3344a0}.suggestions{display:flex;gap:7px;flex-wrap:wrap;padding:9px 0;border-top:1px solid #f0f0f0}.composer{display:flex;gap:10px;align-items:end}.composer :deep(.ant-input){resize:none}.error-message{color:#c2410c;margin:8px 0 0}.error-message a{margin-left:8px}@media(max-width:760px){.home-container{padding:24px 10px}.workspace{display:block}.sessions-panel{display:flex;gap:8px;align-items:center;max-height:none;margin-bottom:12px}.sessions-panel .session-title,.session-row:not(.active){display:none}.session-row.active{flex:1}.page-header h1{font-size:30px}.messages{min-height:380px}.bubble{max-width:84%}.composer{flex-direction:column}.composer button{width:100%}}
.location-confirmed{margin:5px 0;padding:7px 10px;border-radius:8px;background:#ecfdf5;color:#047857;font-size:12px}.location-confirmed a{float:right}
.source-meta{display:flex;gap:6px;flex-wrap:wrap;margin-top:5px;font-size:11px;color:#64748b}.source-meta span{padding:1px 5px;border-radius:4px;background:#eef2ff}.source-meta .rights-warning{background:#fff7ed;color:#c2410c}
.rag-alert{display:flex;justify-content:space-between;gap:12px;margin:10px 44px;padding:9px 11px;border-radius:9px;background:#fff7ed;color:#9a3412;font-size:12px}.rag-alert a{white-space:nowrap;font-weight:700}@media(max-width:760px){.rag-alert{margin:10px 2px}}
.tool-activity{margin:12px 44px;padding:10px;border:1px solid #dbeafe;border-radius:10px;background:#f8fbff}.tool-row{display:flex;justify-content:space-between;gap:12px;padding:5px 0;font-size:12px}.tool-row small{color:#64748b;text-align:right}.tool-row.failed,.tool-row.blocked{color:#b91c1c}.run-recovery{display:flex;justify-content:space-between;align-items:center;margin:8px 0;padding:8px 10px;border-radius:8px;background:#fff7ed;color:#9a3412}

/* Travel desk visual layer */
.home-container{min-height:calc(100vh - 64px);padding:clamp(26px,4vw,58px) clamp(14px,5vw,72px) 42px;background:radial-gradient(circle at 12% 4%,#d9f0e8 0,transparent 27%),radial-gradient(circle at 95% 20%,#dbeaf2 0,transparent 30%),#f5f9f7}.page-header{display:flex;align-items:center;justify-content:space-between;gap:32px;max-width:1190px;margin:0 auto 28px;color:#193c39;text-align:left}.hero-copy{max-width:710px}.hero-kicker{display:inline-block;margin-bottom:10px;color:#25816f;font-size:11px;font-weight:800;letter-spacing:.16em}.page-header h1{max-width:670px;margin:0;font-size:clamp(32px,4.1vw,54px);font-weight:800;letter-spacing:-.055em;line-height:1.06}.page-header h1 em{color:#138071;font-family:Georgia,"Songti SC",serif;font-weight:500}.page-header p{max-width:620px;margin:15px 0 0;color:#607a75;font-size:15px;line-height:1.8}.hero-tags{display:flex;flex-wrap:wrap;gap:8px;margin-top:18px}.hero-tags span{padding:6px 9px;border:1px solid #d6e6df;border-radius:999px;background:rgba(255,255,255,.65);color:#52716b;font-size:11px}.hero-postcard{position:relative;display:grid;align-content:space-between;width:190px;height:176px;flex:0 0 190px;overflow:hidden;padding:19px;border:1px solid #d3e5dc;border-radius:25px;background:linear-gradient(145deg,#fbf8e7,#b8dfd7);box-shadow:0 18px 35px rgba(45,91,82,.13);transform:rotate(4deg)}.hero-postcard b{position:relative;z-index:2;color:#195d56;font-size:25px;letter-spacing:-.07em;line-height:.8}.hero-postcard small{position:relative;z-index:2;color:#47776f;font-size:8px;font-weight:800;letter-spacing:.13em;line-height:1.35}.postcard-sun{position:absolute;right:18px;top:14px;color:#e6aa36;font-size:31px}.postcard-hill{position:absolute;display:block;border-radius:100% 100% 0 0}.hill-one{right:-20px;bottom:-47px;width:210px;height:125px;background:#68a58c}.hill-two{left:-52px;bottom:-68px;width:220px;height:132px;background:#367d70}.workspace{max-width:1190px;grid-template-columns:255px minmax(0,1fr);gap:20px}.sessions-panel{padding:13px;border:1px solid rgba(213,228,223,.86);border-radius:20px;background:rgba(255,255,255,.73);box-shadow:0 12px 35px rgba(41,85,76,.06);backdrop-filter:blur(12px)}.new-chat{height:42px!important;border:0!important;border-radius:12px!important;background:linear-gradient(100deg,#157b70,#3ba582)!important;box-shadow:0 7px 15px rgba(24,129,111,.2)!important;font-weight:700!important}.session-title{display:flex;align-items:center;justify-content:space-between;margin:23px 5px 8px;color:#7a928d;font-size:11px;font-weight:800;letter-spacing:.08em;text-transform:uppercase}.session-title small{padding:2px 6px;border-radius:999px;background:#e5f1ed;color:#478277;font-size:10px}.memory-title{margin-top:26px}.session-row{transition:.2s}.session-row.active{background:#e7f4ef;box-shadow:inset 3px 0 #2d9b83}.session-row:hover{background:#f0f7f4}.session-select{color:#36524d}.session-select span{font-weight:650}.session-select small{color:#8ba29d}.memory-row{padding:7px 5px;border-bottom:1px dashed #deebe7;color:#607a75}.memory-row a{color:#21816f}.chat-card{overflow:hidden;border:1px solid rgba(215,230,225,.92)!important;border-radius:23px!important;background:rgba(255,255,255,.91)!important;box-shadow:0 17px 45px rgba(28,72,63,.09)!important}.chat-card :deep(.ant-card-body){padding:0}.chat-topline{display:flex;align-items:center;justify-content:space-between;padding:15px 23px;border-bottom:1px solid #e7efec;background:linear-gradient(90deg,#fbfdfc,#f1f8f5)}.chat-topline span,.chat-topline small{display:block}.chat-topline>div>span{color:#264c46;font-size:14px;font-weight:800}.chat-topline small{margin-top:2px;color:#86a09a;font-size:11px}.live-dot{display:flex!important;align-items:center;gap:6px;padding:5px 8px;border-radius:999px;background:#e8f6ef;color:#32826e!important;font-size:11px}.live-dot i{width:6px;height:6px;border-radius:50%;background:#38b583}.messages{height:min(61vh,650px);padding:16px 22px 24px}.welcome{margin:14px 0;padding:22px;border:1px solid #dcebe4;border-radius:16px;background:linear-gradient(135deg,#eff8f4,#f9fbf9);color:#58736d}.welcome strong{color:#1d5d52;font-size:16px}.message{margin:15px 0}.avatar{background:#edf6f2;color:#247b69}.bubble{border-radius:5px 17px 17px;background:#f0f6f3;color:#36534d}.user .avatar{background:#ddf2eb}.user .bubble{background:linear-gradient(135deg,#187d70,#3a9d82);box-shadow:0 7px 15px rgba(22,121,105,.13)}.suggestions{gap:7px;padding:11px 22px;border-top:1px solid #edf2f0;background:#fbfcfc}.suggestions>span{align-self:center;margin-right:2px;color:#8ba19c;font-size:11px}.suggestions :deep(.ant-btn){border-color:#d6e8e2;border-radius:999px;color:#47736a}.suggestions :deep(.ant-btn:hover){border-color:#51a68d;color:#167563}.composer{padding:14px 20px 18px;align-items:center;background:#fff}.composer :deep(.ant-input){border:1px solid #d8e7e2!important;border-radius:14px!important;background:#fbfdfc!important;box-shadow:none!important}.composer :deep(.ant-input:focus){border-color:#58a992!important;box-shadow:0 0 0 3px #e4f5ed!important}.location-button{border:1px solid #d8e7e2!important;border-radius:12px!important;color:#357368!important}.send-button{height:38px!important;border:0!important;border-radius:12px!important;background:linear-gradient(100deg,#167b70,#35a17f)!important;font-weight:700!important}.send-button span{margin-left:5px;font-size:15px}.tool-activity,.progress-panel{margin-left:0!important;margin-right:0!important}.sources,.recommendations,.plan-panel,.rag-alert{margin-left:0!important;margin-right:0!important}.location-confirmed{margin:0 20px}.error-message{margin:0 20px 16px}.run-recovery{margin:8px 20px}.rag-alert{border:1px solid #f3ddb7}.tool-activity{border-color:#d8eae4!important;background:#f7fbf9!important}.tool-row{border-bottom:1px dashed #dceae5}.tool-row:last-child{border-bottom:0}@media(max-width:900px){.page-header{align-items:flex-end}.hero-postcard{width:145px;height:145px;flex-basis:145px}.workspace{grid-template-columns:205px minmax(0,1fr)}}@media(max-width:760px){.home-container{min-height:calc(100vh - 57px);padding:24px 10px}.page-header{align-items:flex-start;margin-bottom:20px}.page-header p{font-size:13px;line-height:1.65}.hero-postcard{display:none}.hero-tags span{font-size:10px}.sessions-panel{border-radius:15px}.chat-topline{padding:13px 15px}.messages{height:min(59vh,620px);padding:12px}.suggestions{padding:10px 12px}.suggestions>span{width:100%;margin-bottom:1px}.composer{padding:11px 12px 13px}.location-button span{display:none}.location-button{width:42px}.plan-panel,.recommendations,.progress-panel,.sources,.tool-activity{margin-left:0!important;margin-right:0!important}.bubble{max-width:87%}.source-row{margin-left:0!important}}
</style>
