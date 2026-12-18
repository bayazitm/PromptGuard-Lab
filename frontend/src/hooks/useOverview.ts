import { useEffect, useState } from 'react'
import { promptguard } from '../services/promptguard'
import { ApiError } from '../services/api'
import type { ModelInfo, ModelMetrics } from '../types/api'

type State =
  | { phase: 'loading' }
  | { phase: 'error'; message: string }
  | { phase: 'ready'; model: ModelInfo; report: ModelMetrics }

export function useOverview() {
  const [state, setState] = useState<State>({ phase: 'loading' })
  const [attempt, setAttempt] = useState(0)
  useEffect(() => {
    const controller = new AbortController()
    const { signal } = controller
    async function load() {
      try {
        const [model, report] = await Promise.all([
          promptguard.model(signal), promptguard.metrics(signal),
        ])
        if (signal.aborted) return
        if (report.evaluation_type !== 'held_out_test' ||
            model.name !== report.model_name || model.version !== report.model_version ||
            model.decision_threshold !== report.decision_threshold) {
          setState({ phase: 'error', message: 'The report does not match the active model.' })
          return
        }
        const rows = [report.overall, ...report.datasets]
        if (!model.features || rows.some(r => !r.samples || !r.metrics || !r.confusion_matrix ||
            Object.values(r.confusion_matrix).reduce((a, b) => a + b, 0) !== r.samples ||
            ![r.metrics.accuracy, r.metrics.precision, r.metrics.recall, r.metrics.f1_score]
              .every(n => Number.isFinite(n) && n >= 0 && n <= 1))) {
          throw new Error('Incomplete report')
        }
        setState({ phase: 'ready', model, report })
      } catch (err) {
        if (!signal.aborted) setState({ phase: 'error', message: err instanceof ApiError ? err.message : 'Unable to read the evaluation report.' })
      }
    }
    void load()
    return () => controller.abort()
  }, [attempt])

  function reload() {
    setState({ phase: 'loading' })
    setAttempt(n => n + 1)
  }
  return { state, reload }
}
