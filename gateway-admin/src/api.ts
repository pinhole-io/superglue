import type {
  CaptureRecordDetail,
  CaptureRecordsList,
  CaptureStatus,
  CaptureSyncResult,
  CreateKeyResponse,
  GatewayBudget,
  GatewayKey,
  GatewayProfile,
  GatewayProviderStatus,
  GatewayProxyProvider,
  GatewayUsage,
  GatewayUser,
  GatewayHealth,
  ProfileRouteStep,
  UsageSummary,
  BudgetResetLog,
} from './types'

const KEY_STORAGE = 'superglue.gateway.admin.key'

function query(params: Record<string, string | number | undefined>): string {
  const search = new URLSearchParams()
  for (const [key, value] of Object.entries(params)) {
    if (value !== undefined) search.set(key, String(value))
  }
  const encoded = search.toString()
  return encoded ? `?${encoded}` : ''
}

export function getMasterKey(): string {
  return sessionStorage.getItem(KEY_STORAGE) ?? ''
}

export function setMasterKey(key: string): void {
  sessionStorage.setItem(KEY_STORAGE, key)
}

export function clearMasterKey(): void {
  sessionStorage.removeItem(KEY_STORAGE)
}

async function request<T>(path: string, init: RequestInit = {}): Promise<T> {
  const headers = new Headers(init.headers)
  headers.set('Accept', 'application/json')
  headers.set('X-Superglue-Key', `Bearer ${getMasterKey()}`)
  if (init.body) headers.set('Content-Type', 'application/json')
  const response = await fetch(path, { ...init, headers })
  if (!response.ok) {
    let message = `${response.status} ${response.statusText}`
    try {
      const body = await response.json() as { error?: { message?: string } | string }
      if (typeof body.error === 'string') message = body.error
      else if (body.error?.message) message = body.error.message
    } catch {
      // Keep the HTTP status when the response is not JSON.
    }
    throw new Error(message)
  }
  return response.json() as Promise<T>
}

export const api = {
  health: async (): Promise<GatewayHealth> => {
    const [liveResponse, readyResponse] = await Promise.all([fetch('/health'), fetch('/health/ready')])
    return {
      configured: true,
      gateway_url: window.location.origin,
      live: liveResponse.ok,
      ready: readyResponse.ok,
      error: null,
    }
  },
  models: () => request<{ data: { id: string }[]; refreshed_at: number | null }>('/v1/models'),
  refreshModels: () =>
    request<{ data: { id: string }[]; refreshed_at: number | null }>('/v1/models/refresh', {
      method: 'POST',
    }),
  users: () => request<{ users: GatewayUser[] }>('/v1/users'),
  createUser: (body: {
    user_id: string
    alias?: string
    profile_id?: string
  }) => request<GatewayUser>('/v1/users', { method: 'POST', body: JSON.stringify(body) }),
  updateUser: (id: string, body: {
    alias?: string
    profile_id?: string | null
  }) =>
    request<GatewayUser>(`/v1/users/${encodeURIComponent(id)}`, { method: 'PATCH', body: JSON.stringify(body) }),
  deleteUser: (id: string) =>
    request<{ deleted: string; keys_deleted: number }>(`/v1/users/${encodeURIComponent(id)}`, { method: 'DELETE' }),
  profiles: () => request<{ profiles: GatewayProfile[] }>('/v1/profiles'),
  createProfile: (body: {
    name: string
    description?: string
    allowed_models: string[]
    routes?: ProfileRouteStep[]
    budget_id?: string
    max_reasoning_effort?: string
    enabled?: boolean
  }) => request<GatewayProfile>('/v1/profiles', { method: 'POST', body: JSON.stringify(body) }),
  updateProfile: (
    id: string,
    body: {
      name?: string
      description?: string | null
      allowed_models?: string[]
      routes?: ProfileRouteStep[]
      budget_id?: string | null
      max_reasoning_effort?: string | null
      enabled?: boolean
    },
  ) =>
    request<GatewayProfile>(`/v1/profiles/${encodeURIComponent(id)}`, {
      method: 'PATCH',
      body: JSON.stringify(body),
    }),
  deleteProfile: (id: string) =>
    request<{ deleted: string; users_cleared: number }>(`/v1/profiles/${encodeURIComponent(id)}`, {
      method: 'DELETE',
    }),
  keys: () => request<{ keys: GatewayKey[] }>('/v1/keys'),
  createKey: (body: {
    user_id: string
    allowed_models?: string[]
    name?: string
    expires_at?: string
    metadata?: Record<string, unknown>
  }) => request<CreateKeyResponse>('/v1/keys', { method: 'POST', body: JSON.stringify(body) }),
  updateKey: (
    id: string,
    body: {
      active?: boolean
      allowed_models?: string[]
      expires_at?: string | null
      metadata?: Record<string, unknown>
    },
  ) => request<GatewayKey>(`/v1/keys/${encodeURIComponent(id)}`, { method: 'PATCH', body: JSON.stringify(body) }),
  deleteKey: (id: string) => request<void>(`/v1/keys/${encodeURIComponent(id)}`, { method: 'DELETE' }),
  budgets: () => request<{ budgets: GatewayBudget[] }>('/v1/budgets'),
  createBudget: (body: { max_budget: number; duration_sec: number; enforce: boolean }) =>
    request<GatewayBudget>('/v1/budgets', { method: 'POST', body: JSON.stringify(body) }),
  updateBudget: (id: string, body: { max_budget?: number; duration_sec?: number; enforce?: boolean }) =>
    request<GatewayBudget>(`/v1/budgets/${encodeURIComponent(id)}`, { method: 'PATCH', body: JSON.stringify(body) }),
  deleteBudget: (id: string) =>
    request<{ deleted: string; users_cleared: number }>(`/v1/budgets/${encodeURIComponent(id)}`, { method: 'DELETE' }),
  usage: (params: { user_id?: string; key_id?: string; limit?: number }) =>
    request<{ usage: GatewayUsage[] }>(`/v1/usage${query(params)}`),
  usageSummary: (params: {
    user_id?: string
    key_id?: string
    from?: string
    to?: string
    group_by?: string
  }) => request<UsageSummary>(`/v1/usage/summary${query(params)}`),
  deleteZeroCostUsage: () =>
    request<{ deleted: number }>('/v1/usage/zero-cost', { method: 'DELETE' }),
  budgetResets: (params: { user_id?: string; limit?: number }) =>
    request<{ resets: BudgetResetLog[] }>(`/v1/budget-resets${query(params)}`),
  providers: () => request<{ providers: GatewayProviderStatus[] }>('/v1/providers'),
  proxyProviders: () => request<{ providers: GatewayProxyProvider[] }>('/v1/proxy-providers'),
  createProxyProvider: (body: {
    slug: string
    label?: string
    base_url: string
    api_key?: string
    enabled: boolean
  }) =>
    request<GatewayProxyProvider>('/v1/proxy-providers', {
      method: 'POST',
      body: JSON.stringify(body),
    }),
  updateProxyProvider: (
    slug: string,
    body: { label?: string; base_url?: string; api_key?: string; enabled?: boolean },
  ) =>
    request<GatewayProxyProvider>(`/v1/proxy-providers/${encodeURIComponent(slug)}`, {
      method: 'PATCH',
      body: JSON.stringify(body),
    }),
  deleteProxyProvider: (slug: string) =>
    request<{ deleted: string }>(`/v1/proxy-providers/${encodeURIComponent(slug)}`, {
      method: 'DELETE',
    }),
  captureStatus: () => request<CaptureStatus>('/v1/capture/status'),
  captureSync: () => request<CaptureSyncResult>('/v1/capture/sync', { method: 'POST' }),
  captureRecords: (
    params: {
      user_id?: string
      request_id?: string
      model?: string
      from?: string
      to?: string
      limit?: number
      cursor?: string
    },
    signal?: AbortSignal,
  ) => request<CaptureRecordsList>(`/v1/capture/records${query(params)}`, { signal }),
  captureRecord: (requestId: string, params?: { from?: string; to?: string }, signal?: AbortSignal) =>
    request<CaptureRecordDetail>(`/v1/capture/records/${encodeURIComponent(requestId)}${query(params ?? {})}`, {
      signal,
    }),
}
