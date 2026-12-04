export const API_URL = import.meta.env.VITE_API_BASE_URL || "http://127.0.0.1:8000/api/v1";

export type ApiError = Error & { status?: number };

export async function request<T>(path: string, options: RequestInit = {}): Promise<T> {
  const response = await fetch(`${API_URL}${path}`, {
    ...options,
    headers: { "Content-Type": "application/json", ...options.headers },
  });
  const body = await response.json().catch(() => null);
  if (!response.ok) {
    const error: ApiError = new Error(body?.detail || body?.message || "The request could not be completed.");
    error.status = response.status;
    throw error;
  }
  return body as T;
}

export const api = {
  reports: () => request<Report[]>("/disaster-reports"),
  report: (id: number) => request<Report>(`/disaster-reports/${id}`),
  createReport: (payload: Record<string, unknown>) => request<Report>("/disaster-reports", { method: "POST", body: JSON.stringify(payload) }),
  predict: (id: number) => request<Prediction>(`/disaster-reports/${id}/predict`, { method: "POST" }),
  allocate: (id: number) => request<Allocation>(`/disaster-reports/${id}/allocate`, { method: "POST" }),
  timeline: (id: number) => request<TimelineItem[]>(`/disaster-reports/${id}/timeline`),
  route: (id: number) => request<RoutePlan>(`/disaster-reports/${id}/route`),
  shelters: (id: number) => request<ShelterData>(`/disaster-reports/${id}/shelters`),
  reservations: (id: number) => request<Reservation[]>(`/disaster-reports/${id}/reservations`),
  teams: () => request<Team[]>("/responder-teams"),
  createTeam: (payload: Record<string, unknown>) => request<Team>("/responder-teams", { method: "POST", body: JSON.stringify(payload) }),
  warehouses: () => request<Warehouse[]>("/warehouses"),
  stock: () => request<StockItem[]>("/operational-stock"),
  volunteers: () => request<Volunteer[]>("/volunteers"),
  createVolunteer: (payload: Record<string, unknown>) => request<Volunteer>("/volunteers", { method: "POST", body: JSON.stringify(payload) }),
  notifications: () => request<Notification[]>("/notifications"),
  markRead: (id: number) => request<Notification>(`/notifications/${id}/read`, { method: "PATCH" }),
  trends: () => request<Trends>("/analytics/trends"),
  priority: () => request<PriorityQueue>("/analytics/priority-queue"),
  knowledge: () => request<Knowledge[]>("/knowledge-base"),
  createKnowledge: (payload: { title: string; entry_type: string; content: string; disaster_type?: string; severity?: string; tags: string[] }) => request<Knowledge>("/knowledge-base", { method: "POST", body: JSON.stringify(payload) }),
};

export type Report = { id: number; disaster_type: string; latitude: number; longitude: number; magnitude: number; affected_population: number; predicted_impact_score?: number; current_status?: string; created_at: string; temperature?: number; humidity?: number; wind_speed?: number };
export type Prediction = { predicted_impact_score: number; estimated_requirements: Record<string, number> };
export type Allocation = { nearest_warehouse_name: string; nearest_warehouse_distance_km: number; allocation_status: string; allocations: Record<string, { required: number; allocated: number; shortage: number }> };
export type TimelineItem = { id: number; status: string; note?: string; created_at: string };
export type RoutePlan = { warehouse_name: string; warehouse_state: string; distance_km: number; duration_minutes: number; estimated_arrival_at: string; route_safety_status: string; geometry?: { coordinates: [number, number][] } | null };
export type ShelterData = { affected_population: number; allocated_people: number; waiting_people: number; shelters: { shelter_id: string; name: string; distance_km: number; available_capacity: number; allocated_people: number }[] };
export type Reservation = { id: number; status: string; note?: string; created_at: string; allocation_status?: string; allocations?: Allocation["allocations"]; items: { resource: string; quantity: number; warehouse_name: string }[] };
export type Team = { id: number; team_number: string; skills: string; vehicles?: string; tags?: string; status: string; member_count: number; created_at: string };
export type Warehouse = { warehouse_id: string; warehouse_name: string; state: string; latitude: number; longitude: number; inventory: { resource: string; available_quantity: number }[] };
export type StockItem = { resource?: string; available_quantity?: number; warehouse_name?: string; state?: string; [key: string]: unknown };
export type Volunteer = { id: number; name: string; email: string; phone: string; skill: string; availability: string };
export type Notification = { id: number; report_id?: number; notification_type: string; title: string; message: string; is_read: boolean; created_at: string };
export type Trends = { total_reports: number; predicted_reports: number; average_impact_score?: number; total_affected_population: number; disaster_type_breakdown: { disaster_type: string; report_count: number; average_impact_score?: number }[] };
export type PriorityQueue = { total_reports: number; items: { report_id: number; disaster_type: string; priority_score: number; severity: string; current_status: string; affected_population: number }[] };
export type Knowledge = { id: number; title: string; entry_type: string; content: string; disaster_type?: string; severity?: string; tags: string[]; created_at?: string };
