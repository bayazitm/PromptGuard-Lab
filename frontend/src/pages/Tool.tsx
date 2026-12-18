import { useState } from 'react'
import { Button } from '../components/ui/Button'
import { Card } from '../components/ui/Card'
import { base } from '../navigation'

const tools = {
  predict: 'Scan prompt',
  explain: 'Explain prediction',
  batch: 'Analyze batch',
  metrics: 'Load test results',
}

export function Tool({ endpoint }: { endpoint: keyof typeof tools }) {
  const [text, setText] = useState('')
  const [result, setResult] = useState('')
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)
  const metrics = endpoint === 'metrics'
  const batch = endpoint === 'batch'
  const texts = text.split('\n').map(line => line.trim()).filter(Boolean)
  const invalid = !metrics && (!text.trim() || (batch && (texts.length > 100 || texts.some(t => t.length > 10000))))
  async function run() {
    if (busy || invalid) return
    setBusy(true)
    setResult('')
    setError('')
    try {
      const response = await fetch(base + '/api/v1/' + endpoint, {
        signal: AbortSignal.timeout(15000),
        ...(metrics ? {} : {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(batch ? { texts } : { text }),
        }),
      })
      if (response.status === 429) {
        setError('Rate limit reached. Retry in ' + (response.headers.get('Retry-After') ?? 60) + ' seconds.')
        return
      }
      const data = await response.json()
      if (!response.ok) setError(data.error?.message ?? 'Request failed.')
      else setResult(JSON.stringify(data, null, 2))
    } catch {
      setError('API unavailable. Check the local server and retry.')
    } finally {
      setBusy(false)
    }
  }
  return (
    <Card>
      <h1 className="mb-5 text-2xl font-semibold">{tools[endpoint]}</h1>
      {metrics ? <p className="mb-4 text-muted">Held-out evaluation results from the saved test report.</p> :
        <label className="block text-sm text-muted">
          {batch ? 'One prompt per line · up to 100 prompts · 10,000 characters each' : 'Prompt · up to 10,000 characters'}
          <textarea rows={6} value={text} disabled={busy} maxLength={batch ? undefined : 10000}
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
