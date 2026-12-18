import { request } from './api'
import type {
  ApiInfo, Health, Prediction, BatchPrediction, Explanation, ModelInfo, ModelMetrics,
} from '../types/api'

export const promptguard = {
  info: (signal?: AbortSignal) => request<ApiInfo>('/', { signal }),
  health: (signal?: AbortSignal) => request<Health>('/health', { signal, timeout: 4000 }),
  model: (signal?: AbortSignal) => request<ModelInfo>('/api/v1/model', { signal }),
  metrics: (signal?: AbortSignal) => request<ModelMetrics>('/api/v1/metrics', { signal }),
  predict: (text: string, signal?: AbortSignal) =>
    request<Prediction>('/api/v1/predict', { body: { text }, signal }),
  explain: (text: string, topK = 10, signal?: AbortSignal) =>
    request<Explanation>('/api/v1/explain', { body: { text, top_k: topK }, signal }),
  batch: (texts: string[], signal?: AbortSignal) =>
    request<BatchPrediction>('/api/v1/batch', { body: { texts }, signal }),
}
