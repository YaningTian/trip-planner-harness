export function hotelNights (departureDate: string, returnDate?: string): number {
  if (!returnDate) return 0
  const checkout = new Date(`${returnDate}T00:00:00+08:00`).getTime()
  const checkin = new Date(`${departureDate}T00:00:00+08:00`).getTime()
  if (!Number.isFinite(checkout) || !Number.isFinite(checkin)) return 0
  return Math.max(0, Math.round((checkout - checkin) / 86400000))
}

export function travelDateRange (departureDate: string, returnDate?: string): string {
  return returnDate ? `${departureDate} 至 ${returnDate}` : departureDate
}
