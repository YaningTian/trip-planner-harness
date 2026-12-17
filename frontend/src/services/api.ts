import axios from 'axios'
import type { AgentEvent, AgentRun, ConversationDetail, ConversationSummary, HarnessToolActivity, KnowledgeSource, MemoryItem, TripFormData, TripPlan, TripPlanResponse, TravelRecommendationResponse, UserLocation } from '@/types'
import type { PlanningStatus } from '@/utils/progress'

// Empty in development: Vite forwards /api to the local backend and avoids CORS.
export const resolveApiBaseUrl = (configured?: string): string => (configured || '').replace(/\/$/, '')
const API_BASE_URL = resolveApiBaseUrl(import.meta.env.VITE_API_BASE_URL)
export const HEALTH_PATH = '/api/harness/health'
const DEVICE_KEY = 'trip-planner-device-id'

export function getDeviceId (): string {
  if (typeof localStorage === 'undefined') return 'device-test-client'
  let value = localStorage.getItem(DEVICE_KEY)
  if (!value) {
    value = globalThis.crypto?.randomUUID?.() || `device-${Date.now()}-${Math.random().toString(36).slice(2)}`
    localStorage.setItem(DEVICE_KEY, value)
  }
  return value
}

const deviceHeaders = (extra: Record<string, string> = {}): Record<string, string> => ({
  ...extra,
  'X-Device-ID': getDeviceId()
})

export function parseSseBlock<T> (chunk: string, allowedEvents: string[]): T | null {
  const event = chunk.match(/^event:\s*(.+)$/m)?.[1]?.trim()
  const dataLines = [...chunk.matchAll(/^data:\s?(.*)$/gm)].map(match => match[1])
  if (!event || !dataLines.length || !allowedEvents.includes(event)) return null
  return { event, data: JSON.parse(dataLines.join('\n')) } as T
}

const apiClient = axios.create({
  baseURL: API_BASE_URL,
  timeout: 120000, // 2分钟超时
  headers: {
    'Content-Type': 'application/json'
  }
})

// 请求拦截器
apiClient.interceptors.request.use(
  (config) => {
    config.headers.set('X-Device-ID', getDeviceId())
    console.log('发送请求:', config.method?.toUpperCase(), config.url)
    return config
  },
  (error) => {
    console.error('请求错误:', error)
    return Promise.reject(error)
  }
)

// 响应拦截器
apiClient.interceptors.response.use(
  (response) => {
    console.log('收到响应:', response.status, response.config.url)
    return response
  },
  (error) => {
    console.error('响应错误:', error.response?.status, error.message)
    return Promise.reject(error)
  }
)

/**
 * 生成旅行计划
 */
export async function generateTripPlan(formData: TripFormData): Promise<TripPlanResponse> {
  try {
    const response = await apiClient.post<TripPlanResponse>('/api/trip/plan', formData)
    return response.data
  } catch (error: any) {
    console.error('生成旅行计划失败:', error)
    throw new Error(error.response?.data?.detail || error.message || '生成旅行计划失败')
  }
}

/**
 * 健康检查
 */
export interface AppHealth {
  status: 'healthy' | 'degraded'
  components?: { rag?: { status: 'ready' | 'degraded'; collection?: string; alias_target?: string; points_count?: number; message: string } }
}

export async function healthCheck(): Promise<AppHealth> {
  try {
    const response = await apiClient.get(HEALTH_PATH)
    return response.data
  } catch (error: any) {
    console.error('健康检查失败:', error)
    throw new Error(error.message || '健康检查失败')
  }
}

export async function getAttractionPhoto(name: string): Promise<string | null> {
  const response = await apiClient.get('/api/poi/photo', { params: { name } })
  return response.data?.data?.photo_url || null
}

export type StreamEvent =
  | { event: 'status'; data: PlanningStatus }
  | { event: 'result'; data: TripPlanResponse }
  | { event: 'error'; data: { message: string; error_code?: string } }

export type ConversationStreamEvent =
  | { event: 'status'; data: PlanningStatus }
  | { event: 'message'; data: { content: string; intent: string } }
  | { event: 'plan'; data: { data: TripPlan; change_summary: string; version?: number } }
  | { event: 'sources'; data: { items: KnowledgeSource[] } }
  | { event: 'travel_recommendations'; data: TravelRecommendationResponse }
  | { event: 'done'; data: { success: boolean; outcome?: 'plan_ready' | 'recommendations_ready' | 'awaiting_input' | 'answer_ready'; total_elapsed_ms?: number } }
  | { event: 'harness_tool'; data: HarnessToolActivity }
  | { event: 'run_state'; data: { run_id: string; status: string; phase?: string } }
  | { event: 'error'; data: { message: string; error_code?: string } }

export async function streamTripPlan(formData: TripFormData, onEvent: (event: StreamEvent) => void): Promise<void> {
  const response = await fetch(`${API_BASE_URL}/api/trip/plan/stream`, {
    method: 'POST', headers: deviceHeaders({ 'Content-Type': 'application/json', Accept: 'text/event-stream' }), body: JSON.stringify(formData)
  })
  if (!response.ok || !response.body) throw new Error(`生成请求失败 (${response.status})`)
  const reader = response.body.getReader(); const decoder = new TextDecoder(); let buffer = ''
  while (true) {
    const { value, done } = await reader.read()
    if (done) break
    buffer += decoder.decode(value, { stream: true })
    const chunks = buffer.split('\n\n'); buffer = chunks.pop() || ''
    for (const chunk of chunks) {
      const event = parseSseBlock<StreamEvent>(chunk, ['status', 'result', 'error'])
      if (event) onEvent(event)
    }
  }
}

export async function createConversation(): Promise<ConversationDetail> {
  return (await apiClient.post<ConversationDetail>('/api/harness/conversations')).data
}

export async function listConversations(): Promise<ConversationSummary[]> {
  return (await apiClient.get<ConversationSummary[]>('/api/harness/conversations')).data
}

export async function getConversation(id: string): Promise<ConversationDetail> {
  return (await apiClient.get<ConversationDetail>(`/api/harness/conversations/${id}`)).data
}

export async function deleteConversation(id: string): Promise<void> {
  await apiClient.delete(`/api/harness/conversations/${id}`)
}

export async function createHarnessRun(id: string, content: string, deviceId: string, location?: UserLocation): Promise<string> {
  const response = await apiClient.post<{ run_id: string }>(
    `/api/harness/conversations/${id}/runs`, { content, location },
    { headers: { 'X-Device-ID': deviceId } }
  )
  return response.data.run_id
}

export async function getHarnessRun(runId: string): Promise<AgentRun> {
  return (await apiClient.get<AgentRun>(`/api/harness/runs/${runId}`)).data
}

export async function cancelHarnessRun(runId: string): Promise<AgentRun> {
  return (await apiClient.post<AgentRun>(`/api/harness/runs/${runId}/cancel`)).data
}

export async function resumeHarnessRun(runId: string, content?: string): Promise<void> {
  await apiClient.post(`/api/harness/runs/${runId}/resume`, { content })
}

export async function streamHarnessEvents(runId: string, onEvent: (event: ConversationStreamEvent) => void, initialAfter = 0): Promise<number> {
  let after = initialAfter; let attempts = 0
  while (attempts < 5) {
    try {
      const response = await fetch(`${API_BASE_URL}/api/harness/runs/${runId}/events?after=${after}`, { headers: deviceHeaders({ Accept: 'text/event-stream' }) })
      if (!response.ok || !response.body) throw new Error(`事件订阅失败 (${response.status})`)
      const reader = response.body.getReader(); const decoder = new TextDecoder(); let buffer = ''
      while (true) {
        const { value, done } = await reader.read(); if (done) break
        buffer += decoder.decode(value, { stream: true }); const chunks = buffer.split('\n\n'); buffer = chunks.pop() || ''
        for (const chunk of chunks) {
          const parsed = parseSseBlock<{ event: string; data: AgentEvent }>(chunk, ['run_started', 'phase_changed', 'tool_started', 'tool_completed', 'tool_failed', 'tool_blocked', 'artifact_ready', 'assistant_message', 'run_waiting_input', 'run_completed', 'run_failed', 'run_cancelled'])
          if (!parsed || parsed.data.seq <= after) continue
          after = parsed.data.seq; const payload = parsed.data.payload
          if (parsed.event === 'phase_changed') onEvent({ event: 'status', data: { stage: payload.phase || 'harness', message: payload.message || 'Agent 正在处理', state: payload.state || 'running', elapsed_ms: 0 } })
          if (parsed.event.startsWith('tool_')) {
            const rawStatus = parsed.event.replace('tool_', '')
            const toolStatus: HarnessToolActivity['status'] = rawStatus === 'started' ? 'running' : rawStatus as HarnessToolActivity['status']
            onEvent({ event: 'harness_tool', data: { seq: after, tool: payload.tool || '旅行工具', status: toolStatus, summary: payload.summary || payload.message, duration_ms: payload.duration_ms, degraded: payload.degraded } })
          }
          if (parsed.event === 'assistant_message') onEvent({ event: 'message', data: { content: payload.content, intent: payload.outcome || 'answer' } })
          if (parsed.event === 'run_failed') onEvent({ event: 'error', data: { message: payload.message, error_code: payload.error_code } })
          if (parsed.event === 'run_cancelled') onEvent({ event: 'done', data: { success: false, total_elapsed_ms: 0 } })
          if (parsed.event === 'run_waiting_input' || parsed.event === 'run_completed') {
            const run = await getHarnessRun(runId)
            if (run.artifacts.plan) onEvent({ event: 'plan', data: { data: run.artifacts.plan as TripPlan, change_summary: 'Agent Harness 已生成或更新行程' } })
            if (run.artifacts.recommendations) onEvent({ event: 'travel_recommendations', data: run.artifacts.recommendations as unknown as TravelRecommendationResponse })
            if (run.artifacts.sources) onEvent({ event: 'sources', data: { items: run.artifacts.sources as KnowledgeSource[] } })
            onEvent({ event: 'done', data: { success: parsed.event === 'run_completed', outcome: payload.outcome } })
          }
          onEvent({ event: 'run_state', data: { run_id: runId, status: parsed.event, phase: payload.phase } })
        }
      }
      return after
    } catch (error) {
      attempts += 1; if (attempts >= 5) throw error
      await new Promise(resolve => setTimeout(resolve, Math.min(10000, 1000 * 2 ** (attempts - 1))))
    }
  }
  throw new Error('事件订阅超过最大重试次数。')
}

export async function streamConversationMessage(id: string, content: string, deviceId: string, onEvent: (event: ConversationStreamEvent) => void, location?: UserLocation, onRunCreated?: (runId: string) => void): Promise<number> {
  const runId = await createHarnessRun(id, content, deviceId, location)
  onRunCreated?.(runId)
  return await streamHarnessEvents(runId, onEvent)
}

export async function streamPlanGuideEnrichment(id: string, onEvent: (event: ConversationStreamEvent) => void): Promise<void> {
  const response = await fetch(`${API_BASE_URL}/api/trip/conversations/${id}/plan/guides/stream`, {
    method: 'POST', headers: deviceHeaders({ Accept: 'text/event-stream' })
  })
  if (!response.ok || !response.body) {
    let message = `攻略补全请求失败 (${response.status})`
    try { const payload = await response.json(); message = payload.detail?.message || payload.detail || message } catch {}
    throw new Error(message)
  }
  const reader = response.body.getReader(); const decoder = new TextDecoder(); let buffer = ''
  while (true) {
    const { value, done } = await reader.read()
    if (done) break
    buffer += decoder.decode(value, { stream: true })
    const chunks = buffer.split('\n\n'); buffer = chunks.pop() || ''
    for (const chunk of chunks) {
      const event = parseSseBlock<ConversationStreamEvent>(chunk, ['status', 'message', 'plan', 'sources', 'done', 'error'])
      if (event) onEvent(event)
    }
  }
}

export async function refreshPlanWeather(id: string): Promise<{ plan: TripPlan; version: number; message: string }> {
  try {
    return (await apiClient.post(`/api/trip/conversations/${id}/plan/weather`)).data
  } catch (error: any) {
    throw new Error(error.response?.data?.detail?.message || error.response?.data?.detail || error.message || '天气刷新失败')
  }
}

export async function listMemories(deviceId: string): Promise<MemoryItem[]> { return (await apiClient.get('/api/trip/memories', { headers: { 'X-Device-Id': deviceId } })).data }
export async function deleteMemory(deviceId: string, id?: string): Promise<void> { await apiClient.delete(id ? `/api/trip/memories/${id}` : '/api/trip/memories', { headers: { 'X-Device-Id': deviceId } }) }

export async function reverseGeocode(longitude: number, latitude: number): Promise<{ address: string; city: string }> {
  const response = await apiClient.get('/api/map/reverse-geocode', { params: { longitude, latitude } })
  return response.data.data
}

export default apiClient

