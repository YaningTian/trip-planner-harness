import { createSSRApp } from 'vue'
import { renderToString } from '@vue/server-renderer'
import { describe, expect, it } from 'vitest'
import TripPlanCards from './TripPlanCards.vue'
import TravelRecommendationCards from './TravelRecommendationCards.vue'
import type { TripPlan, TravelRecommendationResponse } from '@/types'

const basePlan = (): TripPlan => ({
  city: '北京', start_date: '2026-11-01', end_date: '2026-11-01',
  overall_suggestions: '提前出发', weather_info: [], sources: [], validation_issues: [],
  days: [{
    date: '2026-11-01', day_index: 0, description: '历史文化', transportation: '公共交通',
    accommodation: '返程日退房，不再住宿', meals: [],
    attractions: [{
      poi_id: 'a1', name: '故宫博物院', address: '北京市东城区',
      location: { longitude: 116.397, latitude: 39.916 }, visit_duration: 180,
      description: '古建筑群', guide: {
        summary: '沿中轴线游览宫殿建筑', highlights: ['太和殿', '珍宝馆'],
        visit_order: ['午门', '太和殿'], recommended_time: '上午',
        opening_hours_note: '开放时间请通过官方渠道确认', reservation_note: '预约要求请通过官方渠道确认',
        transport_tip: '建议乘地铁', practical_tips: ['穿舒适鞋'], content_level: 'ai_advice',
        sources: [], generation_notice: 'AI 通用建议，请结合现场和官方信息核实。'
      }
    }],
    route_legs: [{
      origin: '前门', destination: '故宫博物院', mode: 'transit', status: 'unavailable',
      transfers: 0, walking_distance_meters: 0, description: '路线暂不可用', steps: [],
      destination_location: { longitude: 116.397, latitude: 39.916 }
    }], route_warnings: ['实时路线暂不可用']
  }]
})

describe('result card layouts', () => {
  it('renders every attraction guide, AI notice and degraded route', async () => {
    const html = await renderToString(createSSRApp(TripPlanCards, { plan: basePlan() }))
    expect(html).toContain('景点路线与攻略')
    expect(html).toContain('沿中轴线游览宫殿建筑')
    expect(html).toContain('查看完整攻略')
    expect(html).toContain('AI 通用建议')
    expect(html).toContain('实时路线暂不可用')
  })

  it('keeps old plans without guide and route fields readable', async () => {
    const plan = basePlan()
    delete plan.days[0].attractions[0].guide
    delete plan.days[0].route_legs
    delete plan.days[0].route_warnings
    const html = await renderToString(createSSRApp(TripPlanCards, { plan, ragReady: true }))
    expect(html).toContain('古建筑群')
    expect(html).toContain('基础信息')
    expect(html).toContain('补全逐景点攻略')
    expect(html).toContain('等待高德预报')
    expect(html).toContain('高德当前只提供近期预报')
  })

  it('does not offer repeated enrichment for a sourced mixed guide', async () => {
    const plan = basePlan()
    const guide = plan.days[0].attractions[0].guide!
    guide.content_level = 'mixed'
    guide.sources = [{ source_type: 'rag_document', label: '故宫攻略', reference_id: 'doc-1', data_level: 'stable' }]
    const html = await renderToString(createSSRApp(TripPlanCards, { plan, ragReady: true }))
    expect(html).toContain('资料 + AI 整理')
    expect(html).not.toContain('补全逐景点攻略')
  })

  it('renders door-to-door recommendations as an ordered journey', async () => {
    const option = {
      id: 'g1', mode: 'train' as const, number: 'G1', carrier: '铁路', origin_hub: '北京南站',
      destination_hub: '杭州东站', departure_time: '08:00', arrival_time: '12:30',
      duration_minutes: 270, transfers: 0, price: 500, currency: 'CNY', source: '飞猪'
    }
    const data: TravelRecommendationResponse = {
      success: true, fetched_at: '2026-10-27T00:00:00+00:00', partial_failures: [], message: '',
      criteria: { origin: { text: '望京', city: '北京' }, destination: '杭州', departure_date: '2026-11-01', adults: 1, children: 0, preferences: { intercity_modes: ['train'], direct_only: false, hotel_stars: [], interests: [] } },
      cards: [{ strategy: 'balanced', title: '均衡方案', reason: '综合比较', intercity: option,
        destination_routes: [], hotel_alternatives: [], attractions: [], products: [],
        buffer_minutes: 45, warnings: [], known_total_price: 500, outbound_total_duration_minutes: 330 }]
    }
    const html = await renderToString(createSSRApp(TravelRecommendationCards, { data }))
    expect(html).toContain('均衡方案')
    expect(html).toContain('去程')
    expect(html).toContain('北京南站')
    expect(html).toContain('门到门')
  })
})
