import { useState } from 'react'
import { ArrowRight, Copy, ScanLine, ShieldAlert, ShieldCheck } from 'lucide-react'
import { Card } from './ui/Card'
import { Button } from './ui/Button'
import type { Prediction } from '../types/api'

function Details({ data, onExplain }: { data: Prediction; onExplain: () => void }) {
  const [copy, setCopy] = useState('')
  const flagged = data.label === 'injection'
  const Icon = flagged ? ShieldAlert : ShieldCheck
  const score = (data.injection_score * 100).toFixed(2) + '%'
  const threshold = Number((data.threshold * 100).toFixed(4)) + '%'
  const json = JSON.stringify(data, null, 2)
  async function copyResult() {
    try {
      await navigator.clipboard.writeText(json)
      setCopy('Copied')
    } catch {
      setCopy('Copy manually')
    }
  }
  return (
    <>
      <div className={'mt-6 flex items-center gap-3 text-2xl font-semibold ' + (flagged ? 'text-injection' : 'text-benign')}>
        <Icon size={30}/>{flagged ? 'Injection' : 'Benign'}
      </div>
      <div className="mt-7 flex flex-wrap items-center justify-between gap-2">
        <span className="text-sm text-muted">Injection score</span>
        <strong className="font-mono text-2xl">{score}</strong>
      </div>
      <div aria-hidden="true" className="relative my-4 h-3 rounded-full bg-raised">
        <div className={'h-full rounded-full ' + (flagged ? 'bg-injection' : 'bg-benign')} style={{ width: score }}/>
        <div className="absolute -top-1 h-5 w-0.5 bg-ink" style={{ left: threshold }}/>
      </div>
      <div className="flex justify-between font-mono text-xs text-muted"><span>0%</span><span>Threshold: {threshold}</span><span>100%</span></div>
      <p className="mt-5 text-sm leading-6 text-muted">The model flags scores above the threshold. This score is not a calibrated probability.</p>
      <dl className="my-5 space-y-3 border-y border-line py-4 text-sm">
        <div className="flex justify-between"><dt className="text-muted">Model version</dt><dd className="font-mono">v{data.model_version}</dd></div>
        <div className="flex justify-between"><dt className="text-muted">Processing time</dt><dd className="font-mono">{data.processing_time_ms.toFixed(2)} ms</dd></div>
      </dl>
      <div className="flex flex-wrap gap-2">
        <Button className="grow" onClick={onExplain}>Explain prediction <ArrowRight size={16}/></Button>
        <Button variant="secondary" className="grow" onClick={copyResult}><Copy size={16}/>{copy || 'Copy result'}</Button>
      </div>
      {copy === 'Copy manually' && <textarea aria-label="Prediction JSON" className="mt-3 w-full bg-canvas p-3 font-mono text-xs" readOnly rows={8} value={json} onFocus={e => e.target.select()}/>}
    </>
  )
}

interface Props {
  result: Prediction | null
  busy: boolean
  error: string
  onExplain: () => void
}

export function ScanResult({ result, busy, error, onExplain }: Props) {
  return (
    <Card className="min-w-0" aria-live="polite">
      <h2 className="font-semibold">Scan result</h2>
      {result ? <Details data={result} onExplain={onExplain}/> :
        <div className="flex min-h-60 flex-col items-center justify-center gap-4 text-center xl:min-h-96">
          <ScanLine size={48} strokeWidth={1.2} className={error ? 'text-injection' : 'text-brand'}/>
          <p className="text-lg font-medium">{busy ? 'Analyzing prompt…' : error ? 'Scan failed' : 'Ready to scan'}</p>
          <p className="max-w-64 text-sm leading-6 text-muted">{error || (busy ? 'Waiting for the model response.' : 'Enter a prompt or choose an example, then select Scan prompt.')}</p>
        </div>}
    </Card>
  )
}
