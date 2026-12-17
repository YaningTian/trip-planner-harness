<template>
  <section class="plan-panel">
    <header class="plan-header">
      <div><span class="eyebrow">YOUR TRIP BOOK</span><h2>{{ plan.city }}旅行计划 <small v-if="version">v{{ version }}</small></h2><p><span class="calendar-mark">◷</span> {{ plan.start_date }} 至 {{ plan.end_date }} · {{ plan.days.length }} 天</p></div>
      <div class="plan-actions">
        <div v-if="plan.budget" class="total-budget"><span>{{ plan.budget.is_complete ? '预估总费用' : '已知费用小计' }}</span><strong>¥{{ plan.budget.total }}</strong><small>{{ plan.budget.is_complete ? '费用项已覆盖' : `仍有 ${plan.budget.unknown_items?.length || 0} 项待确认` }}</small></div>
        <button v-if="needsGuideUpgrade" class="guide-upgrade" :disabled="ragReady !== true || enrichingGuides" @click="emit('enrich-guides')">{{ enrichingGuides ? '正在补全…' : '补全逐景点攻略' }}</button>
        <small v-if="needsGuideUpgrade && ragReady === false" class="rag-disabled">知识库未连接</small>
      </div>
    </header>
    <p v-if="changeSummary" class="change-summary"><strong>本次调整：</strong>{{ changeSummary }}</p>
    <div class="suggestion-card"><span>💡</span><p>{{ plan.overall_suggestions }}</p></div>

    <div class="day-grid">
      <article v-for="day in plan.days" :key="day.day_index" class="day-card">
        <header class="day-header"><span class="day-number">DAY<br>{{ String(day.day_index + 1).padStart(2, '0') }}</span><div><small class="day-date">{{ day.date }}</small><h3>{{ day.description }}</h3></div></header>
        <div class="day-overview">
          <div><span>🌤️ 天气</span><strong>{{ weatherText(day.date) }}</strong></div>
          <div><span>🚇 当日交通</span><strong>{{ day.transportation }}</strong></div>
          <div><span>🏨 住宿</span><strong>{{ day.hotel?.name || day.accommodation }}</strong></div>
          <div><span>🍜 餐饮</span><strong>{{ day.meals.map(item => item.name).join(' · ') || '待安排' }}</strong></div>
        </div>

        <section class="itinerary-section">
          <div class="section-title"><strong>📍 景点路线与攻略</strong><span>{{ day.attractions.length }} 个景点</span></div>
          <div class="attraction-timeline">
            <template v-for="(attraction, index) in day.attractions" :key="attraction.poi_id || attraction.name">
              <div v-if="routeBefore(day, index)" class="route-connector" :class="routeBefore(day, index)?.status">
                <span class="route-icon">{{ modeIcon(routeBefore(day, index)?.mode) }}</span>
                <div><strong>{{ routeBefore(day, index)?.origin }} → {{ attraction.name }}</strong><p>{{ routeText(routeBefore(day, index)) }}</p><details v-if="routeBefore(day, index)?.steps.length"><summary>查看路线步骤</summary><ol><li v-for="step in routeBefore(day, index)?.steps" :key="step">{{ step }}</li></ol></details></div>
                <a :href="routeUrl(routeBefore(day, index)!)" target="_blank" rel="noopener noreferrer">高德导航 ↗</a>
              </div>

              <article class="attraction-card">
                <div class="attraction-index">{{ index + 1 }}</div>
                <div class="attraction-content">
                  <header><div><h4>{{ attraction.name }}</h4><span>{{ attraction.category || '景点' }}</span></div><div class="visit-meta"><strong>{{ attraction.visit_duration }} 分钟</strong><span>{{ attraction.ticket_price ? `门票约 ¥${attraction.ticket_price}` : '门票/预约请确认' }}</span></div></header>
                  <p class="guide-summary">{{ attraction.guide?.summary || attraction.description }}</p>
                  <div v-if="attraction.guide?.highlights.length" class="highlight-list"><span v-for="item in attraction.guide.highlights" :key="item">{{ item }}</span></div>
                  <div class="source-row"><span class="level-badge" :class="attraction.guide?.content_level || 'legacy'">{{ guideLevel(attraction.guide?.content_level) }}</span><a :href="amapMarkerUrl(attraction.location, attraction.name)" target="_blank" rel="noopener noreferrer">查看位置</a><a v-if="sourceUrl(attraction.source?.source_url)" :href="sourceUrl(attraction.source?.source_url)" target="_blank" rel="noopener noreferrer">POI 来源</a></div>
                  <details class="guide-details">
                    <summary>查看完整攻略</summary>
                    <template v-if="attraction.guide">
                      <dl>
                        <template v-if="attraction.guide.recommended_time"><dt>推荐时段</dt><dd>{{ attraction.guide.recommended_time }}</dd></template>
                        <template v-if="attraction.guide.opening_hours_note"><dt>开放时间</dt><dd>{{ attraction.guide.opening_hours_note }}</dd></template>
                        <template v-if="attraction.guide.reservation_note"><dt>预约与门票</dt><dd>{{ attraction.guide.reservation_note }}</dd></template>
                        <template v-if="attraction.guide.transport_tip"><dt>到达建议</dt><dd>{{ attraction.guide.transport_tip }}</dd></template>
                      </dl>
                      <div v-if="attraction.guide.visit_order.length" class="guide-list"><strong>建议游览顺序</strong><ol><li v-for="item in attraction.guide.visit_order" :key="item">{{ item }}</li></ol></div>
                      <div v-if="attraction.guide.practical_tips.length" class="guide-list"><strong>实用提示</strong><ul><li v-for="item in attraction.guide.practical_tips" :key="item">{{ item }}</li></ul></div>
                      <p class="generation-notice">{{ attraction.guide.generation_notice }}</p>
                      <div v-if="attraction.guide.sources.length" class="guide-sources"><strong>参考资料</strong><div v-for="source in attraction.guide.sources" :key="source.reference_id || source.label"><a v-if="sourceUrl(source.source_url)" :href="sourceUrl(source.source_url)" target="_blank" rel="noopener noreferrer">{{ source.label }} ↗</a><span v-else>{{ source.label }}</span><small v-if="source.reference_notice">{{ source.reference_notice }}</small></div></div>
                    </template>
                    <p v-else>{{ attraction.description }}</p>
                  </details>
                </div>
              </article>
            </template>
            <div v-if="routeAfterLast(day)" class="route-connector" :class="routeAfterLast(day)?.status"><span class="route-icon">{{ modeIcon(routeAfterLast(day)?.mode) }}</span><div><strong>{{ routeAfterLast(day)?.origin }} → {{ routeAfterLast(day)?.destination }}</strong><p>{{ routeText(routeAfterLast(day)) }}</p></div><a :href="routeUrl(routeAfterLast(day)!)" target="_blank" rel="noopener noreferrer">高德导航 ↗</a></div>
          </div>
          <ul v-if="day.route_warnings?.length" class="route-warnings"><li v-for="warning in day.route_warnings" :key="warning">{{ warning }}</li></ul>
        </section>

        <div class="support-grid">
          <section v-if="day.hotel" class="support-card"><span>🏨 当晚住宿</span><strong>{{ day.hotel.name }}</strong><p>{{ day.hotel.price_range || '价格待确认' }}</p><a v-if="day.hotel.location" :href="amapMarkerUrl(day.hotel.location, day.hotel.name)" target="_blank" rel="noopener noreferrer">查看地图 ↗</a></section>
          <section class="support-card"><span>🍜 餐饮安排</span><div v-for="meal in day.meals" :key="`${meal.type}-${meal.name}`" class="meal-row"><small>{{ mealLabel(meal.type) }}</small><strong>{{ meal.name }}</strong><a v-if="meal.location" :href="amapMarkerUrl(meal.location, meal.name)" target="_blank" rel="noopener noreferrer">地图</a></div></section>
        </div>
      </article>
    </div>
    <section class="summary-card weather-summary">
      <h3>🌤️ 旅行天气</h3>
      <div class="weather-grid">
        <div v-for="day in plan.days" :key="day.date" :class="{ unavailable: !weatherFor(day.date) }">
          <strong>{{ day.date.slice(5) }}</strong>
          <span v-if="weatherFor(day.date)">{{ weatherFor(day.date)?.day_weather }} {{ weatherFor(day.date)?.day_temp }}° / {{ weatherFor(day.date)?.night_temp }}°</span>
          <span v-else>等待高德预报</span>
        </div>
      </div>
      <p v-if="missingWeatherDates.length" class="weather-note">高德当前只提供近期预报，尚未覆盖 {{ missingWeatherDates.join('、') }}；不会用历史气候或 AI 猜测替代。<button class="weather-refresh" :disabled="refreshingWeather" @click="emit('refresh-weather')">{{ refreshingWeather ? '刷新中…' : '刷新高德天气' }}</button></p>
    </section>
    <section v-if="plan.validation_issues.length" class="issues"><strong>还需确认</strong><ul><li v-for="issue in plan.validation_issues" :key="issue">{{ issue }}</li></ul></section>
  </section>
</template>

<script setup lang="ts">
import { computed } from 'vue'
import type { DayPlan, ItineraryRouteLeg, TripPlan } from '@/types'
import { amapMarkerUrl, amapNavigationUrl, amapSearchUrl, safeExternalUrl } from '@/utils/navigation'

const props = defineProps<{ plan: TripPlan; version?: number; changeSummary?: string; ragReady?: boolean; enrichingGuides?: boolean; refreshingWeather?: boolean }>()
const emit = defineEmits<{ (event: 'enrich-guides'): void; (event: 'refresh-weather'): void }>()
const needsGuideUpgrade = computed(() => props.plan.days.some(day => day.attractions.some(item => !item.guide || item.guide.content_level !== 'mixed' || !item.guide.sources.length)))
const mealLabel = (type: string) => ({ breakfast: '早餐', lunch: '午餐', dinner: '晚餐', snack: '小吃' }[type] || type)
const sourceUrl = safeExternalUrl
const guideLevel = (level?: string) => level === 'mixed' ? '资料 + AI 整理' : level === 'ai_advice' ? 'AI 通用建议' : '基础信息'
const modeIcon = (mode?: string) => ({ walking: '🚶', driving: '🚗', transit: '🚇' }[mode || ''] || '🧭')
const weatherFor = (date: string) => props.plan.weather_info.find(value => value.date === date)
const missingWeatherDates = computed(() => props.plan.days.filter(day => !weatherFor(day.date)).map(day => day.date.slice(5)))
const weatherText = (date: string) => { const item = weatherFor(date); return item ? `${item.day_weather} ${item.day_temp}° / ${item.night_temp}°` : '等待高德近期预报' }
const routeText = (leg?: ItineraryRouteLeg) => !leg || leg.status === 'unavailable' ? '实时路线暂不可用，请打开高德地图确认' : `${leg.description || '推荐路线'} · 约 ${leg.duration_minutes ?? 0} 分钟 · ${((leg.distance_meters || 0) / 1000).toFixed(1)} 公里${leg.transfers ? ` · 换乘 ${leg.transfers} 次` : ''}`
const routeUrl = (leg: ItineraryRouteLeg) => leg.destination_location ? amapNavigationUrl(leg.destination_location, leg.destination, leg.origin_location, leg.origin) : amapSearchUrl(leg.destination, props.plan.city)
const routeBefore = (day: DayPlan, index: number) => { const destination = day.attractions[index]; const previous = index > 0 ? day.attractions[index - 1].name : undefined; return (day.route_legs || []).find(leg => leg.destination === destination.name && (!previous || leg.origin === previous || !day.attractions.some(item => item.name === leg.origin))) }
const routeAfterLast = (day: DayPlan) => { const last = day.attractions[day.attractions.length - 1]; return last ? (day.route_legs || []).find(leg => leg.origin === last.name && leg.destination === day.hotel?.name) : undefined }
</script>

<style scoped>
.plan-panel{margin:16px 44px;padding:18px;border:1px solid #dbe4ff;border-radius:18px;background:#f8faff;color:#273142}.plan-header{display:flex;justify-content:space-between;gap:16px}.plan-header h2{margin:3px 0;color:#3344a0}.plan-header h2 small{font-size:13px}.plan-header p{margin:0;color:#64748b}.eyebrow{font-size:11px;font-weight:800;letter-spacing:.08em;color:#6366f1}.plan-actions{display:grid;justify-items:end;gap:6px}.total-budget{min-width:120px;padding:10px 13px;border-radius:12px;background:#e9edff;text-align:right}.total-budget span,.total-budget strong{display:block}.total-budget strong{font-size:20px;color:#3344a0}.guide-upgrade{padding:7px 11px;border:0;border-radius:9px;background:#4f46e5;color:#fff;cursor:pointer;font-weight:700}.guide-upgrade:disabled{background:#cbd5e1;cursor:not-allowed}.rag-disabled{color:#b45309}.change-summary,.suggestion-card{padding:10px 12px;border-radius:10px}.change-summary{background:#fff4db;color:#8a5600}.suggestion-card{display:flex;gap:9px;margin:12px 0;background:#fff}.suggestion-card p{margin:0}.day-grid{display:grid;gap:16px}.day-card{padding:16px;border:1px solid #e1e6f5;border-radius:15px;background:#fff;box-shadow:0 4px 14px rgba(51,65,85,.06)}.day-header{display:flex;align-items:center;gap:10px}.day-header h3{margin:0;color:#3344a0}.day-number{display:grid;place-items:center;width:42px;height:42px;border-radius:12px;background:#667eea;color:#fff;font-weight:800}.day-overview{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:8px;margin:13px 0}.day-overview>div{padding:9px;border-radius:10px;background:#f5f7ff}.day-overview span,.day-overview strong{display:block}.day-overview span{font-size:11px;color:#64748b}.day-overview strong{margin-top:3px;font-size:12px}.itinerary-section{padding:13px;border:1px solid #e7eaf6;border-radius:13px;background:#fbfcff}.section-title{display:flex;justify-content:space-between;margin-bottom:10px}.section-title span{color:#64748b;font-size:12px}.attraction-timeline{display:grid;gap:8px}.attraction-card{display:flex;gap:11px;padding:13px;border:1px solid #dfe4f4;border-radius:12px;background:#fff}.attraction-index{display:grid;place-items:center;flex:0 0 30px;width:30px;height:30px;border-radius:50%;background:#667eea;color:#fff;font-weight:800}.attraction-content{min-width:0;flex:1}.attraction-content>header{display:flex;justify-content:space-between;gap:12px}.attraction-content h4{display:inline;margin:0 7px 0 0;font-size:16px;color:#3344a0}.attraction-content header span{font-size:11px;color:#64748b}.visit-meta{text-align:right}.visit-meta strong,.visit-meta span{display:block}.guide-summary{margin:9px 0;color:#475569}.highlight-list,.source-row{display:flex;flex-wrap:wrap;gap:6px}.highlight-list span,.level-badge{padding:3px 7px;border-radius:999px;background:#eef2ff;color:#4338ca;font-size:11px}.level-badge.ai_advice{background:#fff4db;color:#8a5600}.level-badge.legacy{background:#f1f5f9;color:#64748b}.source-row{align-items:center;margin-top:9px;font-size:12px}.source-row a{color:#4f46e5}.guide-details{margin-top:10px;padding-top:8px;border-top:1px solid #eef0f7}.guide-details summary{cursor:pointer;color:#4f46e5;font-weight:700}.guide-details dl{display:grid;grid-template-columns:92px 1fr;gap:6px;margin:10px 0}.guide-details dt{font-weight:700;color:#475569}.guide-details dd{margin:0;color:#64748b}.guide-list{margin-top:9px}.guide-list ol,.guide-list ul{margin:5px 0;padding-left:20px}.generation-notice{padding:7px 9px;border-radius:8px;background:#fff7ed;color:#9a3412;font-size:12px}.guide-sources{display:grid;gap:4px}.guide-sources div{display:flex;gap:8px;flex-wrap:wrap}.guide-sources small{color:#9a3412}.route-connector{display:grid;grid-template-columns:auto 1fr auto;gap:9px;align-items:center;margin-left:15px;padding:8px 10px;border-left:3px solid #93c5fd;background:#f0f7ff;border-radius:0 9px 9px 0;font-size:12px}.route-connector.unavailable{border-color:#f59e0b;background:#fff7ed}.route-connector p{margin:3px 0;color:#64748b}.route-connector a{white-space:nowrap}.route-icon{font-size:18px}.route-connector details ol{padding-left:18px}.route-warnings{color:#9a3412}.support-grid{display:grid;grid-template-columns:1fr 1fr;gap:10px;margin-top:11px}.support-card{padding:11px;border-radius:10px;background:#f8faff}.support-card>span,.support-card>strong{display:block}.support-card p{margin:4px 0}.meal-row{display:grid;grid-template-columns:auto 1fr auto;gap:7px;margin-top:6px}.summary-card,.issues{margin-top:14px;padding:13px;border-radius:11px;background:#fff}.weather-grid{display:flex;gap:8px;overflow:auto}.weather-grid div{min-width:110px;padding:7px;border-radius:8px;background:#f3f5ff}.weather-grid strong,.weather-grid span{display:block}.issues{background:#fff7ed;color:#9a3412}@media(max-width:900px){.day-overview{grid-template-columns:1fr 1fr}}@media(max-width:760px){.plan-panel{margin:10px 2px;padding:11px}.plan-header{flex-direction:column}.plan-actions{justify-items:start}.total-budget{width:100%;text-align:left}.day-overview,.support-grid{grid-template-columns:1fr}.attraction-content>header{display:block}.visit-meta{text-align:left;margin-top:5px}.route-connector{grid-template-columns:auto 1fr}.route-connector>a{grid-column:2}.guide-details dl{grid-template-columns:1fr}.guide-details dd{margin-bottom:5px}}
.weather-grid div.unavailable{border:1px dashed #cbd5e1;background:#f8fafc;color:#64748b}.weather-note{margin:10px 0 0;color:#92400e;font-size:12px}.weather-refresh{margin-left:8px;padding:4px 8px;border:1px solid #d97706;border-radius:7px;background:#fff;color:#92400e;cursor:pointer}.weather-refresh:disabled{opacity:.55;cursor:not-allowed}

/* Itinerary book visual layer */
.plan-panel{padding:22px;border:1px solid #d7e8e2;border-radius:22px;background:linear-gradient(145deg,#fbfefd 0,#f1f8f5 100%);color:#29453f;box-shadow:0 15px 36px rgba(31,83,71,.07)}.plan-header{align-items:flex-start}.eyebrow{color:#23816e;font-size:10px;letter-spacing:.16em}.plan-header h2{margin:7px 0 5px;color:#194d45;font-size:26px;letter-spacing:-.04em}.plan-header h2 small{padding:3px 6px;border-radius:7px;background:#e3f2ec;color:#39806f;font-size:10px;vertical-align:middle}.plan-header p{color:#78918b;font-size:12px}.calendar-mark{margin-right:4px;color:#25917a}.total-budget{min-width:142px;border:1px solid #cfe7dc;border-radius:14px;background:linear-gradient(135deg,#e3f4ec,#fffdf6);box-shadow:0 5px 14px rgba(28,116,94,.07)}.total-budget span{color:#73928a;font-size:11px}.total-budget strong{margin:3px 0;color:#197c68;font-size:24px;letter-spacing:-.04em}.total-budget small{display:block;color:#94a9a2;font-size:9px}.guide-upgrade{border-radius:10px;background:linear-gradient(100deg,#147a6e,#37a07f);box-shadow:0 6px 13px rgba(20,122,110,.15)}.change-summary{border:1px solid #f3ddb8;background:#fff9ea;color:#9a6b19}.suggestion-card{border:1px solid #d8eae2;background:#fff}.suggestion-card>span{font-size:17px}.day-grid{gap:18px}.day-card{overflow:hidden;padding:0;border:1px solid #dceae5;border-radius:18px;background:#fff;box-shadow:0 8px 20px rgba(31,79,68,.06)}.day-header{padding:16px 17px 14px;border-bottom:1px solid #e8f0ed;background:linear-gradient(100deg,#f4faf7,#fcfdfb)}.day-header h3{margin-top:3px;color:#264d45;font-size:15px;line-height:1.5}.day-number{width:45px;height:45px;border-radius:14px;background:linear-gradient(145deg,#157a6e,#4dac8e);font-size:10px;line-height:1.1;letter-spacing:.06em;box-shadow:0 5px 11px rgba(17,115,99,.2)}.day-date{color:#689087;font-size:11px;font-weight:700;letter-spacing:.04em}.day-overview{padding:0 16px;grid-template-columns:repeat(4,minmax(0,1fr));gap:9px}.day-overview>div{min-height:70px;border:1px solid #e5efeb;border-radius:12px;background:#f8fbfa}.day-overview span{color:#77938b}.day-overview strong{overflow:hidden;color:#385c54;font-weight:650;line-height:1.45;text-overflow:ellipsis}.itinerary-section{margin:14px 16px 0;border-color:#e1eee9;border-radius:15px;background:#f9fcfb}.section-title strong{color:#246657}.section-title span{padding:3px 7px;border-radius:999px;background:#e9f5f0;color:#4b897c;font-size:10px}.attraction-card{border-color:#e1ece8;border-radius:13px;transition:transform .18s ease,box-shadow .18s ease}.attraction-card:hover{box-shadow:0 8px 18px rgba(37,97,82,.08);transform:translateY(-1px)}.attraction-index{background:#e2f3ec;color:#197965}.attraction-content h4{color:#245247}.highlight-list span{background:#eaf5f0;color:#287965}.level-badge{background:#e9f4ef;color:#327b6a}.source-row a,.guide-details summary{color:#23816e}.route-connector{border-left-color:#6cbca4;background:#eef8f4}.route-connector.unavailable{border-color:#d6a64a;background:#fff9e9}.support-grid{padding:0 16px 16px}.support-card{border:1px solid #e3eeea;border-radius:13px;background:#f8fbfa}.meal-row{padding:5px 0;border-bottom:1px dashed #dceae4}.meal-row:last-child{border-bottom:0}.meal-row small{color:#829e95}.meal-row strong{color:#41645c}.summary-card{border:1px solid #dceae4;border-radius:15px;background:#fff}.weather-grid div{border:1px solid #e1ece8;border-radius:10px;background:#f4faf7}.issues{border:1px solid #f3dfbb;border-radius:14px;background:#fff9ec}.weather-refresh{border-color:#58a58e;color:#237765}@media(max-width:760px){.plan-panel{padding:13px}.plan-header h2{font-size:22px}.day-overview{padding:0 11px;gap:6px}.itinerary-section{margin:11px}.support-grid{padding:0 11px 11px}.day-card{border-radius:15px}}
</style>
