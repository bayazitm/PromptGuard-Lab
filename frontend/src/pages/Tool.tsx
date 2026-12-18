import { useEffect, useRef, useState } from 'react'
import { Button } from '../components/ui/Button'
import { Card } from '../components/ui/Card'
import { ApiError } from '../services/api'
import { promptguard } from '../services/promptguard'

const tools = {
  explain: 'Explain prediction',
  batch: 'Analyze batch',
  metrics: 'Load test results',
}

interface ToolProps {
  endpoint: keyof typeof tools
  initialText?: string
  clearDraft?: (text: string) => void
}

export function Tool({ endpoint, initialText = '', clearDraft }: ToolProps) {
  useEffect(() => { clearDraft?.('') }, [clearDraft])
  const pending = useRef<AbortController | null>(null)
  useEffect(() => () => pending.current?.abort(), [])
  const [text, setText] = useState(initialText)
  const [result, setResult] = useState('')
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)
  const metrics = endpoint === 'metrics'
  const batch = endpoint === 'batch'
  const texts = text.split('\n').map(line => line.trim()).filter(Boolean)
  const invalid = !metrics && (!text.trim() || (!batch && Array.from(text).length > 10000) || (batch && (texts.length > 100 || texts.some(t => t.length > 10000))))
  async function run() {
    if (busy || invalid) return
    setBusy(true)
    setResult('')
    setError('')
    const controller = new AbortController()
    pending.current = controller
    const { signal } = controller
    try {
      const actions = {
        metrics: () => promptguard.metrics(signal),
        batch: () => promptguard.batch(texts, signal),
        explain: () => promptguard.explain(text, 10, signal),
      }
      const data = await actions[endpoint]()
      if (!signal.aborted) setResult(JSON.stringify(data, null, 2))
    } catch (err) {
      if (!signal.aborted) setError(err instanceof ApiError ? err.message : 'Request failed.')
    } finally {
      pending.current = null
      if (!signal.aborted) setBusy(false)
    }
  }
  return (
    <Card>
      <h1 className="mb-5 text-2xl font-semibold">{tools[endpoint]}</h1>
      {metrics ? <p className="mb-4 text-muted">Held-out evaluation results from the saved test report.</p> :
        <label className="block text-sm text-muted">
          {batch ? 'One prompt per line · up to 100 prompts · 10,000 characters each' : 'Prompt · up to 10,000 characters'}
          <textarea rows={6} value={text} disabled={busy} maxLength={batch ? undefined : 20000}
            onChange={e => { setText(e.target.value); setResult(''); setError('') }}
            className="my-4 block w-full rounded-lg border border-line bg-canvas p-4 text-base text-ink"/>
        </label>}
      {batch && invalid && text.trim() && <p className="mb-3 text-injection">Check the prompt count and length limits.</p>}
      <Button disabled={busy || invalid} onClick={run}>{busy ? 'Loading…' : tools[endpoint]}</Button>
      {error && <p role="alert" className="mt-5 text-injection">{error}</p>}
      {result && <section className="mt-6"><h2 className="mb-2 text-sm text-muted">API response</h2>
        <pre className="overflow-auto rounded-lg bg-canvas p-4 font-mono text-sm">{result}</pre></section>}
    </Card>
  )
}
