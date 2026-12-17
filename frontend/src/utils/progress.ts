export type ProgressState = 'running' | 'completed' | 'degraded' | 'failed'

export interface PlanningStatus {
  stage: string
  message: string
  state?: ProgressState
  elapsed_ms?: number
}

export interface ProgressStep {
  stage: string
  message: string
  state: ProgressState
  elapsed_ms: number
  label: string
}

const LABELS: Record<string, string> = {
  understanding: '理解需求',
  knowledge: '检索知识',
  poi: '景点与餐饮',
  weather_hotel: '天气与住宿',
  composing: '编排行程',
  guides: '整理景点攻略',
  day_routes: '计算每日路线',
  validating: '校验计划',
  saving: '保存计划',
  fliggy_search: '搜索交通商品',
  amap_routes: '计算接驳路线',
  ranking: '比较出行方案'
}

export function initialProgressStep (): ProgressStep {
  return { stage: 'understanding', label: LABELS.understanding, message: '正在理解你的旅行需求', state: 'running', elapsed_ms: 0 }
}

export function updateProgressSteps (steps: ProgressStep[], status: PlanningStatus): ProgressStep[] {
  const next = steps.map(item => ({ ...item }))
  const index = next.findIndex(item => item.stage === status.stage)
  const value: ProgressStep = {
    ...status,
    state: status.state || 'running',
    elapsed_ms: status.elapsed_ms || 0,
    label: LABELS[status.stage] || status.stage
  }
  if (index >= 0) next[index] = { ...next[index], ...value }
  else next.push(value)
  return next
}

export function failActiveStep (steps: ProgressStep[], elapsedMs: number): ProgressStep[] {
  const next = steps.map(item => ({ ...item }))
  const active = [...next].reverse().find(item => item.state === 'running')
  if (active) {
    active.state = 'failed'
    active.message = '当前阶段未完成'
    active.elapsed_ms = elapsedMs
  }
  return next
}
