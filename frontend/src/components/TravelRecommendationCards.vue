<template>
  <section class="recommendations">
    <header class="recommendation-header"><div><strong>{{ data.criteria.origin.city || data.criteria.origin.text }} → {{ data.criteria.destination }}</strong><small>{{ dateRange }} · 查询于 {{ fetchedAt }}</small></div><span>飞猪商品 + 高德路线</span></header>
    <div class="comparison-strip"><div v-for="card in data.cards" :key="`summary-${card.strategy}`" :class="card.strategy"><strong>{{ icon(card.strategy) }} {{ card.title }}</strong><span>{{ price(card.known_total_price) }}</span><small>{{ duration(card.outbound_total_duration_minutes ?? card.total_duration_minutes) }}</small></div></div>

    <div class="card-grid">
      <article v-for="card in data.cards" :key="card.strategy" class="travel-card" :class="card.strategy">
        <div class="card-heading"><div><h3>{{ icon(card.strategy) }} {{ card.title }}</h3><p>{{ card.reason }}</p></div><strong>{{ price(card.known_total_price) }}</strong></div>

        <section class="journey-section">
          <h4>去程 · {{ card.intercity.travel_date || data.criteria.departure_date }}</h4>
          <div class="journey-timeline">
            <div v-if="card.first_mile" class="journey-node route-node"><span>接驳</span><div><b>{{ card.first_mile.origin }} → {{ card.first_mile.destination }}</b><small>{{ route(card.first_mile) }}</small></div><a :href="routeLink(card.first_mile, data.criteria.origin.city)" target="_blank" rel="noopener noreferrer">导航 ↗</a></div>
            <div class="journey-node intercity-node"><span>{{ card.intercity.mode === 'flight' ? '航班' : '火车' }}</span><div><b>{{ card.intercity.number || '班次待确认' }} · {{ card.intercity.origin_hub }} → {{ card.intercity.destination_hub }}</b><small>{{ card.intercity.departure_time || '时间待确认' }} — {{ card.intercity.arrival_time || '时间待确认' }} · {{ price(card.intercity.price) }}</small></div><a v-if="externalLink(card.intercity.jump_url)" :href="externalLink(card.intercity.jump_url)" target="_blank" rel="noopener noreferrer">飞猪详情 ↗</a></div>
            <div v-if="card.last_mile" class="journey-node route-node"><span>到达</span><div><b>{{ card.last_mile.origin }} → {{ card.last_mile.destination }}</b><small>{{ route(card.last_mile) }}</small></div><a :href="routeLink(card.last_mile, data.criteria.destination)" target="_blank" rel="noopener noreferrer">导航 ↗</a></div>
            <div v-if="card.hotel && (card.hotel_nights ?? inferredNights) > 0" class="journey-node hotel-node"><span>住宿</span><div><b>{{ card.hotel.name }}</b><small>{{ data.criteria.departure_date }} 入住 · {{ data.criteria.return_date }} 退房 · {{ card.hotel_nights ?? inferredNights }} 晚 · {{ price(card.hotel.price, '晚') }}</small></div><a v-if="externalLink(card.hotel.jump_url)" :href="externalLink(card.hotel.jump_url)" target="_blank" rel="noopener noreferrer">查看酒店 ↗</a></div>
          </div>
          <p class="duration-note">门到门：{{ duration(card.outbound_total_duration_minutes ?? card.total_duration_minutes) }}，含 {{ card.buffer_minutes }} 分钟候乘缓冲</p>
        </section>

        <section v-if="card.return_intercity" class="journey-section return-section">
          <h4>返程 · {{ card.return_intercity.travel_date || data.criteria.return_date }}</h4>
          <div class="journey-timeline">
            <div v-if="card.return_first_mile" class="journey-node route-node"><span>接驳</span><div><b>{{ card.return_first_mile.origin }} → {{ card.return_first_mile.destination }}</b><small>{{ route(card.return_first_mile) }}</small></div><a :href="routeLink(card.return_first_mile, data.criteria.destination)" target="_blank" rel="noopener noreferrer">导航 ↗</a></div>
            <div class="journey-node intercity-node"><span>{{ card.return_intercity.mode === 'flight' ? '航班' : '火车' }}</span><div><b>{{ card.return_intercity.number || '班次待确认' }} · {{ card.return_intercity.origin_hub }} → {{ card.return_intercity.destination_hub }}</b><small>{{ card.return_intercity.departure_time || '时间待确认' }} — {{ card.return_intercity.arrival_time || '时间待确认' }} · {{ price(card.return_intercity.price) }}</small></div><a v-if="externalLink(card.return_intercity.jump_url)" :href="externalLink(card.return_intercity.jump_url)" target="_blank" rel="noopener noreferrer">飞猪详情 ↗</a></div>
            <div v-if="card.return_last_mile" class="journey-node route-node"><span>到家</span><div><b>{{ card.return_last_mile.origin }} → {{ card.return_last_mile.destination }}</b><small>{{ route(card.return_last_mile) }}</small></div><a :href="routeLink(card.return_last_mile, data.criteria.origin.city)" target="_blank" rel="noopener noreferrer">导航 ↗</a></div>
          </div>
          <p class="duration-note">门到门：{{ duration(card.return_total_duration_minutes) }}，含 {{ card.return_buffer_minutes || 0 }} 分钟候乘缓冲</p>
        </section>

        <p v-else-if="data.criteria.return_date && !card.hotel"><b>住宿：</b>同日往返，无需住宿</p>
        <details class="more-details"><summary>景点、旅行商品与备选方案</summary><div v-if="card.destination_routes.length" class="route-list"><b>市内路线</b><p v-for="leg in card.destination_routes" :key="`${leg.origin}-${leg.destination}`">{{ route(leg) }} <a :href="routeLink(leg, data.criteria.destination)" target="_blank" rel="noopener noreferrer">导航 ↗</a></p></div><div v-if="card.attractions.length" class="chips"><b>景点</b><a v-for="item in card.attractions" :key="item.id" :href="externalLink(item.jump_url) || attractionLink(item.name)" target="_blank" rel="noopener noreferrer">{{ item.name }}</a></div><div v-if="card.products.length" class="product-list"><b>旅行商品</b><a v-for="item in card.products" :key="item.id" :href="externalLink(item.jump_url) || attractionLink(item.name)" target="_blank" rel="noopener noreferrer">{{ item.name }} · {{ price(item.price) }}</a></div><p v-if="card.hotel_alternatives.length"><b>住宿备选：</b>{{ card.hotel_alternatives.map(item => item.name).join('、') }}</p><ul v-if="card.warnings.length"><li v-for="warning in card.warnings" :key="warning">{{ warning }}</li></ul></details>
        <p class="booking-note">{{ card.return_intercity ? '请分别通过去程、返程链接确认实时价格与余量' : '请通过去程链接确认实时价格与余量' }}</p>
      </article>
    </div>
    <p v-if="data.partial_failures.length" class="partial">部分数据暂不可用：{{ data.partial_failures.join('；') }}</p>
  </section>
</template>

<script setup lang="ts">
import { computed } from 'vue'
import type { RouteLeg, TravelRecommendationResponse } from '@/types'
import { amapNavigationUrl, amapSearchUrl, safeExternalUrl } from '@/utils/navigation'
import { hotelNights, travelDateRange } from '@/utils/travel'

const props = defineProps<{ data: TravelRecommendationResponse }>()
const fetchedAt = computed(() => new Date(props.data.fetched_at).toLocaleString('zh-CN'))
const dateRange = computed(() => travelDateRange(props.data.criteria.departure_date, props.data.criteria.return_date))
const inferredNights = computed(() => hotelNights(props.data.criteria.departure_date, props.data.criteria.return_date))
const icon = (strategy: string) => ({ budget: '💰', balanced: '⚖️', fast: '⚡' }[strategy] || '🧭')
const price = (value?: number, suffix = '') => value == null ? '价格以详情页为准' : `¥${Math.round(value)}${suffix ? `/${suffix}` : ''}`
const duration = (minutes?: number) => minutes == null ? '时间待确认' : `${Math.floor(minutes / 60)} 小时 ${minutes % 60} 分钟`
const route = (leg: RouteLeg) => `约 ${leg.duration_minutes} 分钟 · ${(leg.distance_meters / 1000).toFixed(1)} 公里${leg.transfers ? ` · 换乘 ${leg.transfers} 次` : ''}`
const externalLink = safeExternalUrl
const routeLink = (leg: RouteLeg, city = '') => leg.destination_location ? amapNavigationUrl(leg.destination_location, leg.destination, leg.origin_location, leg.origin) : amapSearchUrl(leg.destination, city)
const attractionLink = (name: string) => amapSearchUrl(name, props.data.criteria.destination)
</script>

<style scoped>
.recommendations{margin:12px 44px;padding:15px;border:1px solid #dce3ff;border-radius:16px;background:#f8faff}.recommendation-header{display:flex;justify-content:space-between;gap:12px;align-items:center}.recommendation-header div>*{display:block}.recommendation-header small{color:#64748b}.recommendation-header>span{font-size:12px;color:#4f46e5}.comparison-strip{display:grid;grid-template-columns:repeat(3,1fr);gap:8px;margin:13px 0}.comparison-strip>div{display:grid;gap:3px;padding:9px 11px;border-radius:10px;background:#fff;border-left:4px solid #667eea}.comparison-strip .budget{border-color:#10b981}.comparison-strip .fast{border-color:#f59e0b}.comparison-strip span{font-weight:800;color:#0f766e}.comparison-strip small{color:#64748b}.card-grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:11px}.travel-card{min-width:0;padding:13px;border-radius:13px;background:#fff;border-top:4px solid #667eea;box-shadow:0 3px 12px rgba(51,65,85,.09)}.travel-card.budget{border-color:#10b981}.travel-card.fast{border-color:#f59e0b}.card-heading{display:flex;justify-content:space-between;gap:8px}.card-heading h3{margin:0;color:#3344a0}.card-heading p{margin:5px 0;color:#64748b;font-size:12px}.card-heading>strong{white-space:nowrap;color:#0f766e}.journey-section{margin-top:10px;padding:10px;border-radius:10px;background:#f8faff}.journey-section h4{margin:0 0 8px;color:#3344a0}.return-section{background:#faf7ff}.journey-timeline{display:grid;gap:0}.journey-node{position:relative;display:grid;grid-template-columns:46px 1fr auto;gap:7px;padding:7px 0 7px 12px;border-left:2px solid #c7d2fe}.journey-node::before{position:absolute;left:-5px;top:13px;width:8px;height:8px;border-radius:50%;background:#667eea;content:''}.journey-node>span{font-size:11px;color:#64748b}.journey-node b,.journey-node small{display:block}.journey-node small{margin-top:2px;color:#64748b}.journey-node a{white-space:nowrap;font-size:11px}.intercity-node{background:#eef2ff;border-radius:0 8px 8px 0}.hotel-node{background:#f0fdf4}.duration-note{margin:8px 0 0;color:#64748b;font-size:11px}.more-details{margin-top:10px;font-size:12px}.more-details summary{cursor:pointer;color:#4f46e5;font-weight:700}.chips a{display:inline-block;margin:3px;padding:2px 6px;border-radius:9px;background:#eef2ff}.route-list p,.product-list a{display:block;margin:5px 0}.travel-card ul{padding-left:18px;color:#92400e}.booking-note{margin-top:10px;padding:7px;text-align:center;border-radius:8px;background:#eef2ff;color:#4338ca;font-size:12px}.partial{color:#92400e;font-size:12px}@media(max-width:1050px){.card-grid{grid-template-columns:1fr}.comparison-strip{grid-template-columns:repeat(3,1fr)}}@media(max-width:760px){.recommendations{margin:10px 2px}.recommendation-header{align-items:flex-start;flex-direction:column}.comparison-strip{grid-template-columns:1fr}.journey-node{grid-template-columns:42px 1fr}.journey-node>a{grid-column:2}}

.recommendations{padding:19px;border-color:#d6e8e2;border-radius:20px;background:linear-gradient(145deg,#fbfefd,#f1f8f5);box-shadow:0 12px 30px rgba(30,83,69,.06)}.recommendation-header strong{color:#205248;font-size:16px}.recommendation-header>span{padding:5px 8px;border-radius:999px;background:#e2f4ec;color:#27806d;font-size:10px;font-weight:700}.comparison-strip>div{border:1px solid #e0ece8;border-left:4px solid #4ba78c;border-radius:12px;box-shadow:none}.comparison-strip .budget{border-left-color:#3cac7f}.comparison-strip .fast{border-left-color:#e4a73f}.comparison-strip span,.card-heading>strong{color:#177864}.travel-card{padding:15px;border:1px solid #dfebe7;border-top:4px solid #4ba78c;border-radius:16px;box-shadow:0 7px 17px rgba(30,82,69,.06)}.travel-card.budget{border-top-color:#3cac7f}.travel-card.fast{border-top-color:#e4a73f}.card-heading h3,.journey-section h4{color:#28574c}.journey-section{border:1px solid #e6efec;border-radius:12px;background:#f8fbfa}.return-section{background:#f5faf8}.journey-node{border-left-color:#b8dcd0}.journey-node::before{background:#49a58b}.intercity-node{background:#eaf6f0}.hotel-node{background:#f4fbf7}.more-details summary{color:#237c69}.booking-note{background:#eaf6f0;color:#287967}.chips a{background:#e7f4ee;color:#357c6c}.partial{padding:8px;border-radius:8px;background:#fff7e8;color:#9c6d1b}
</style>
