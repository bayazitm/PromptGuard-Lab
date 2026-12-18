export const apiBase = (import.meta.env.VITE_API_URL?.trim() || 'http://127.0.0.1:8000').replace(/\/+$/, '')

export class ApiError extends Error {
  readonly status: number
  readonly code: string
  readonly retryAfter?: number

  constructor(message: string, status: number, code: string, retryAfter?: number) {
    super(message)
    this.name = 'ApiError'
    this.status = status
    this.code = code
    this.retryAfter = retryAfter
  }
}

interface Options {
  body?: { text: string; top_k?: number } | { texts: string[] }
  signal?: AbortSignal
  timeout?: number
}

export async function request<T>(path: string, options: Options = {}): Promise<T> {
  const { body, signal, timeout = 15000 } = options
  const timer = AbortSignal.timeout(timeout)
  const combined = signal ? AbortSignal.any([signal, timer]) : timer
  try {
    const response = await fetch(apiBase + path, {
      signal: combined,
      cache: 'no-store',
      ...(body ? {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body),
      } : {}),
    })
    const data: unknown = await response.json().catch((error: unknown) => {
      if (error instanceof SyntaxError) return null
      throw error
    })
    if (!response.ok) {
      const detail = data && typeof data === 'object' && 'error' in data ? data.error : null
      const info = detail && typeof detail === 'object' ? detail : {}
      const code = 'code' in info && typeof info.code === 'string' ? info.code : 'HTTP_ERROR'
      const message = 'message' in info && typeof info.message === 'string'
        ? info.message : 'Request failed (HTTP ' + response.status + ').'
      if (response.status === 429) {
        const seconds = Number(response.headers.get('Retry-After'))
        const wait = Number.isSafeInteger(seconds) && seconds > 0 ? seconds : 60
        throw new ApiError('Rate limit reached. Retry in ' + wait + ' seconds.', 429, code, wait)
      }
      throw new ApiError(message, response.status, code)
    }
    if (!data || typeof data !== 'object' || Array.isArray(data)) {
      throw new ApiError('Invalid API response.', response.status, 'INVALID_RESPONSE')
    }
    return data as T
  } catch (error) {
    if (error instanceof ApiError || signal?.aborted) throw error
    if (timer.aborted) throw new ApiError('Request timed out. Please retry.', 0, 'TIMEOUT')
    throw new ApiError('Cannot reach the API. Check the server and retry.', 0, 'NETWORK_ERROR')
  }
}
