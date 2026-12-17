// 类型定义

export interface Location {
  longitude: number
  latitude: number
}

export interface SourceInfo {
  source_type: string
  label: string
  reference_id?: string
  source_url?: string
  fetched_at?: string
  data_level: 'live' | 'stable' | 'estimate' | 'reference' | string
  license?: string
  rights_status?: string
  reference_notice?: string
}

export interface AttractionGuide {
  summary: string
  highlights: string[]
  visit_order: string[]
  recommended_time: string
  opening_hours_note: string
  reservation_note: string
  transport_tip: string
  practical_tips: string[]
  content_level: 'mixed' | 'ai_advice'
  sources: SourceInfo[]
  generation_notice: string
}

export interface Attraction {
  name: string
  address: string
  location: Location
  visit_duration: number
  description: string
  category?: string
  rating?: number
  image_url?: string
  ticket_price?: number
  start_time?: string
  end_time?: string
  poi_id?: string
  source?: SourceInfo
  guide?: AttractionGuide
}

export interface ItineraryRouteLeg {
  origin: string
  destination: string
  origin_location?: Location
  destination_location?: Location
  mode: 'walking' | 'driving' | 'transit'
  status: 'available' | 'unavailable'
  distance_meters?: number
  duration_minutes?: number
  transfers: number
  walking_distance_meters: number
  description: string
  steps: string[]
  source?: SourceInfo
}

export interface Meal {
  type: 'breakfast' | 'lunch' | 'dinner' | 'snack'
  name: string
  address?: string
  location?: Location
  description?: string
  estimated_cost?: number
  start_time?: string
  end_time?: string
  poi_id?: string
  source?: SourceInfo
}

export interface Hotel {
  name: string
  address: string
  location?: Location
  price_range: string
  rating: string
  distance: string
  type: string
  estimated_cost?: number
  poi_id?: string
  source?: SourceInfo
}

export interface Budget {
  total_attractions: number
  total_hotels: number
  total_meals: number
  total_transportation: number
  total: number
  is_complete: boolean
  unknown_items: string[]
  user_budget_limit?: number
  within_budget?: boolean
}

export interface DayPlan {
  date: string
  day_index: number
  description: string
  transportation: string
  accommodation: string
  hotel?: Hotel
  attractions: Attraction[]
  meals: Meal[]
  route_legs?: ItineraryRouteLeg[]
  route_warnings?: string[]
}

export interface WeatherInfo {
  date: string
  day_weather: string
  night_weather: string
  day_temp: number
  night_temp: number
  wind_direction: string
  wind_power: string
  source?: SourceInfo
}

export interface TripPlan {
  city: string
  start_date: string
  end_date: string
  days: DayPlan[]
  weather_info: WeatherInfo[]
  overall_suggestions: string
  budget?: Budget
  sources: SourceInfo[]
  validation_issues: string[]
  adults?: number
  children?: number
  requested_budget?: number
  applied_constraints?: string[]
}

export interface TripFormData {
  city: string
  start_date: string
  end_date: string
  travel_days: number
  transportation: string
  accommodation: string
  preferences: string[]
  free_text_input: string
  origin?: string
  adults?: number
  children?: number
  budget_limit?: number
  must_visit?: string[]
  avoid_pois?: string[]
  dietary_requirements?: string[]
  accessibility_needs?: string[]
  arrival_time?: string
  departure_time?: string
}

export interface TripPlanResponse {
  success: boolean
  message: string
  data?: TripPlan
}

export interface ConversationMessage {
  id: number
  role: 'user' | 'assistant' | 'system'
  content: string
  created_at: string
  plan_version?: number
  metadata: Record<string, unknown>
}

export interface ConversationSummary {
  id: string
  title: string
  updated_at: string
  message_count: number
}

export interface ConversationDetail {
  id: string
  title: string
  summary: string
  messages: ConversationMessage[]
  current_plan?: TripPlan
  current_plan_version: number
  latest_run?: AgentRun
}

export type AgentRunStatus = 'queued' | 'running' | 'waiting_input' | 'cancel_requested' | 'cancelled' | 'interrupted' | 'failed' | 'completed'
export interface AgentRun {
  id: string; conversation_id: string; base_plan_version: number; status: AgentRunStatus
  outcome?: string; current_phase: string; protocol: 'auto' | 'native' | 'json'
  model_turns: number; tool_call_count: number; cancel_requested: boolean
  last_event_seq: number
  final_message: string; artifacts: Record<string, unknown>; error_code?: string; error_message?: string
  created_at: string; updated_at: string; finished_at?: string
}
export interface AgentEvent {
  run_id: string; seq: number; type: string; timestamp: string; payload: Record<string, any>
}
export interface HarnessToolActivity {
  seq: number; tool: string; status: 'running' | 'completed' | 'failed' | 'blocked'
  summary?: string; duration_ms?: number; degraded?: boolean
}

export interface KnowledgeSource {
  document_id: string; title: string; source_url?: string; source_urls: string[]
  source_dataset?: string; record_type?: string; license?: string; rights_status?: string
  reliability?: 'verified' | 'unverified' | 'private'; reference_notice?: string
  verified_at?: string; dataset_revision?: string; updated_at: string; excerpt: string; score: number
}
export interface MemoryItem { id: string; key: string; value: string; category: string; source_message_id?: number; updated_at: string }

export interface UserLocation { text?: string; city?: string; longitude?: number; latitude?: number }
export interface TravelPreferences {
  intercity_modes: Array<'flight' | 'train'>; budget?: number; departure_time?: string; return_time?: string; direct_only: boolean
  cabin_or_seat?: string; hotel_stars: number[]; accommodation?: string; interests: string[]
}
export interface TravelRecommendationRequest {
  origin: UserLocation; destination: string; departure_date: string; return_date?: string
  adults: number; children: number; preferences: TravelPreferences
}
export interface IntercityOption {
  id: string; mode: 'flight' | 'train'; number: string; carrier: string; origin_hub: string; destination_hub: string
  departure_time: string; arrival_time: string; duration_minutes?: number; transfers: number; price?: number
  currency: string; jump_url?: string; source: string; direction?: 'outbound' | 'return'; travel_date?: string
}
export interface RouteLeg {
  origin: string; destination: string; mode: 'walking' | 'driving' | 'transit'; distance_meters: number
  origin_location?: Location; destination_location?: Location
  duration_minutes: number; transfers: number; walking_distance_meters: number; description: string; steps: string[]
}
export interface TravelProduct {
  id: string; category: 'hotel' | 'attraction' | 'product'; name: string; city: string; address: string
  price?: number; currency: string; rating?: number; image_url?: string; jump_url?: string; source: string; updated_at: string
}
export interface TravelRecommendationCard {
  strategy: 'budget' | 'balanced' | 'fast'; title: string; reason: string; intercity: IntercityOption
  return_intercity?: IntercityOption
  first_mile?: RouteLeg; last_mile?: RouteLeg; return_first_mile?: RouteLeg; return_last_mile?: RouteLeg
  destination_routes: RouteLeg[]; hotel?: TravelProduct
  hotel_alternatives: TravelProduct[]; attractions: TravelProduct[]; products: TravelProduct[]
  known_total_price?: number; total_duration_minutes?: number; outbound_total_duration_minutes?: number
  return_total_duration_minutes?: number; buffer_minutes: number; return_buffer_minutes?: number; hotel_nights?: number
  warnings: string[]
}
export interface TravelRecommendationResponse {
  success: boolean; criteria: TravelRecommendationRequest; cards: TravelRecommendationCard[]; fetched_at: string
  partial_failures: string[]; message: string
}

