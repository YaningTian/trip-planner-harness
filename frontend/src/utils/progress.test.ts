import { describe, expect, it } from 'vitest'
import { failActiveStep, initialProgressStep, updateProgressSteps } from './progress'

describe('planning progress state', () => {
  it('updates an existing stage without creating duplicate rows', () => {
    let steps = [initialProgressStep()]
    steps = updateProgressSteps(steps, { stage: 'understanding', message: '需求已确认', state: 'completed', elapsed_ms: 120 })
    steps = updateProgressSteps(steps, { stage: 'knowledge', message: '正在检索', state: 'running', elapsed_ms: 130 })
    expect(steps).toHaveLength(2)
    expect(steps[0].state).toBe('completed')
    expect(steps[1].label).toBe('检索知识')
  })

  it('accepts status events from an older backend without state fields', () => {
    const steps = updateProgressSteps([], { stage: 'weather', message: '正在查询天气' })
    expect(steps[0].state).toBe('running')
    expect(steps[0].elapsed_ms).toBe(0)
  })

  it('preserves completed work and marks only the active stage failed', () => {
    const steps = failActiveStep([
      { ...initialProgressStep(), state: 'completed' },
      { stage: 'poi', label: '景点与餐饮', message: '查询中', state: 'running', elapsed_ms: 100 }
    ], 500)
    expect(steps.map(item => item.state)).toEqual(['completed', 'failed'])
  })
})
