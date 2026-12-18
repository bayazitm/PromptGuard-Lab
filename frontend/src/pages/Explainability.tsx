import { useEffect, useRef, useState } from 'react'
import { Fingerprint } from 'lucide-react'
import { ExplanationResult } from '../components/ExplanationResult'
import { Button } from '../components/ui/Button'
import { Card } from '../components/ui/Card'
import { ApiError } from '../services/api'
import { promptguard } from '../services/promptguard'
import type { Explanation } from '../types/api'

interface Props {
  initialText: string
  clearDraft: (value: string) => void
}

function valid(data: Explanation) {
  return Array.isArray(data.injection_features) && Array.isArray(data.benign_features)
    && Number.isInteger(data.total_features)
    && data.total_features >= data.injection_features.length + data.benign_features.length
    && [data.logit, data.intercept, data.processing_time_ms].every(Number.isFinite)
    && [data.threshold, data.injection_score].every(n => Number.isFinite(n) && n >= 0 && n <= 1)
    && data.label === (data.injection_score > data.threshold ? 'injection' : 'benign')
    && typeof data.model_version === 'string'
    && [...data.injection_features, ...data.benign_features].every(row =>
      typeof row.feature === 'string' && [row.contribution, row.tfidf_weight, row.coefficient].every(Number.isFinite))
}

export function Explainability({ initialText, clearDraft }: Props) {
  const [text, setText] = useState(initialText)
  const [limit, setLimit] = useState('10')
  const [result, setResult] = useState<Explanation | null>(null)
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)
  const pending = useRef<AbortController | null>(null)
  useEffect(() => {
    clearDraft('')
    return () => pending.current?.abort()
  }, [clearDraft])
  const count = Array.from(text).length
  const k = Number(limit)
  const invalidK = !Number.isInteger(k) || k < 1 || k > 50
  const disabled = busy || !text.trim() || invalidK || count > 10000

  function edit(value: string) {
    setText(value)
    setResult(null)
    setError('')
  }

  async function run() {
    if (disabled || pending.current) return
    const controller = new AbortController()
    pending.current = controller
    setBusy(true)
    setResult(null)
    setError('')
    try {
      const response = await promptguard.explain(text, k, controller.signal)
      if (controller.signal.aborted) return
      if (valid(response)) setResult(response)
      else setError('The explanation was incomplete or inconsistent.')
    } catch (err) {
      if (!controller.signal.aborted) setError(err instanceof ApiError ? err.message : 'Unable to explain this prompt.')
    } finally {
      pending.current = null
      if (!controller.signal.aborted) setBusy(false)
    }
  }

  return (
    <>
      <h1 className="text-3xl font-semibold tracking-tight sm:text-4xl">Explainability</h1>
      <p className="mt-2 mb-6 text-sm text-muted">See how individual words and phrases influence the model’s decision.</p>
      <Card>
        <form onSubmit={e => { e.preventDefault(); void run() }}>
          <div className="mb-3 flex justify-between gap-2">
            <label className="font-semibold" htmlFor="explain-text">Prompt</label>
            <button className="cursor-pointer text-sm text-muted hover:text-brand" type="button" disabled={busy}
              onClick={() => edit(text ? '' : 'Summarize the following document.')}>{text ? 'Clear' : 'Try an example'}</button>
          </div>
          <textarea id="explain-text" value={text} rows={3} placeholder="Enter a prompt to explain…"
            readOnly={busy} onChange={e => edit(e.target.value)} aria-invalid={count > 10000}
            onKeyDown={e => {
              if ((e.ctrlKey || e.metaKey) && e.key === 'Enter' && !e.nativeEvent.isComposing) {
                e.preventDefault()
                void run()
              }
            }}
            className="block w-full rounded-lg border border-line bg-canvas p-4 font-mono text-sm leading-6"/>
          <div className="mt-4 flex flex-wrap items-center gap-3 text-sm">
            <label className="flex items-center gap-2">Top K
              <input className="w-19 rounded-lg border border-line bg-canvas p-2 font-mono" type="number"
                min={1} max={50} step={1} required value={limit} disabled={busy}
                onChange={e => { setLimit(e.target.value); edit(text) }}/>
            </label>
            <span className={invalidK ? 'text-injection' : 'text-muted'}>1–50 per direction</span>
            <span className={'ml-auto font-mono text-xs ' + (count > 10000 ? 'text-injection' : 'text-muted')}>{count.toLocaleString('en-US')} / 10,000</span>
            <Button type="submit" disabled={disabled}><Fingerprint size={18}/>{busy ? 'Explaining…' : 'Explain prediction'}</Button>
          </div>
        </form>
        {error && <p className="mt-4 text-injection" role="alert">{error}</p>}
      </Card>
      <div role="status" className="sr-only">{busy ? 'Explaining prompt' : result ? 'Explanation ready: ' + result.label : ''}</div>
      {result && <ExplanationResult data={result}/>}
    </>
  )
}
