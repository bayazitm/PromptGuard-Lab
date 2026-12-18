import { Download, Sigma } from 'lucide-react'
import { Badge } from './ui/Badge'
import { Card } from './ui/Card'
import { Button } from './ui/Button'
import type { Explanation } from '../types/api'

function signed(n: number) {
  return (n > 0 ? '+' : '') + n.toFixed(4)
}

function exportJson(data: Explanation) {
  const blob = new Blob([JSON.stringify(data, null, 2)], { type: 'application/json' })
  const link = document.createElement('a')
  link.href = URL.createObjectURL(blob)
  link.download = 'promptguard-explanation.json'
  link.click()
  window.setTimeout(() => URL.revokeObjectURL(link.href), 1000)
}

export function ExplanationResult({ data }: { data: Explanation }) {
  const rows = [...data.injection_features, ...data.benign_features]
    .sort((a, b) => Math.abs(b.contribution) - Math.abs(a.contribution))
  const peak = Math.abs(rows[0]?.contribution ?? 0) || 1
  const visible = rows.reduce((sum, item) => sum + item.contribution, 0)
  const remainder = data.logit - data.intercept - visible
  const hidden = data.total_features - rows.length

  return (
    <div className="mt-5 grid items-start gap-5 xl:grid-cols-[minmax(0,1.8fr)_minmax(300px,1fr)]">
      <Card className="min-w-0">
        <header className="flex flex-wrap items-center justify-between gap-2">
          <h2 className="font-semibold">Feature contributions</h2>
          <Badge>{rows.length} of {data.total_features} shown</Badge>
        </header>
        {rows.length > 0 ? <>
          <p className="mt-2 text-sm text-muted">Ranked by absolute effect on log-odds. Select a row for its calculation.</p>
          <div className="mt-6 flex flex-wrap justify-between gap-1 text-xs font-medium">
            <span className="text-benign">← Benign (−)</span>
            <span className="text-injection">Injection (+) →</span>
          </div>
          <div className="mt-3 divide-y divide-line border-y border-line">
            {rows.map(row => {
              const positive = row.contribution > 0
              return (
                <details key={row.feature} className="group">
                  <summary className="grid cursor-pointer list-none grid-cols-[30%_1fr_4.3rem] items-center gap-2 py-3 font-mono text-xs hover:bg-raised sm:text-sm">
                    <span className="break-words group-open:text-brand">{row.feature}</span>
                    <span aria-hidden="true" className="relative h-3 rounded bg-canvas">
                      <span className="absolute -top-1 left-1/2 h-5 w-px bg-muted/60"/>
                      <span className={'absolute h-3 ' + (positive ? 'left-1/2 rounded-r bg-injection' : 'right-1/2 rounded-l bg-benign')}
                        style={{ width: Math.abs(row.contribution) / peak * 50 + '%' }}/>
                    </span>
                    <span className={'text-right ' + (positive ? 'text-injection' : 'text-benign')}>{signed(row.contribution)}</span>
                  </summary>
                  <p className="pb-4 text-xs leading-6 text-muted">
                    TF-IDF <b className="font-mono text-ink">{row.tfidf_weight.toFixed(5)}</b> × coefficient <b className="font-mono text-ink">{signed(row.coefficient)}</b> ≈ {signed(row.contribution)}
                  </p>
                </details>
              )
            })}
          </div>
        </> : <p className="mt-5 leading-6 text-muted">{data.total_features === 0
          ? 'No features matched the model vocabulary. The score comes from the intercept alone. This provides no evidence about the intent of the prompt.'
          : 'No nonzero contributions were returned.'}</p>}
        <div className="mt-5 flex flex-wrap items-center justify-between gap-3">
          <span className="font-mono text-xs text-muted">v{data.model_version} · {data.processing_time_ms.toFixed(2)} ms</span>
          <Button variant="secondary" onClick={() => exportJson(data)}><Download size={16}/> Export JSON</Button>
        </div>
      </Card>
      <Card className="min-w-0">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h2 className="font-semibold">Prediction</h2>
          <Badge tone={data.label} className="capitalize">{data.label}</Badge>
        </div>
        <p className="mt-5 text-sm text-muted">Injection score</p>
        <p className="mt-1 font-mono text-3xl font-semibold">{(100 * data.injection_score).toFixed(2)}%</p>
        <p className="mt-2 text-xs text-muted">Decision threshold: {Number((data.threshold * 100).toFixed(4))}%</p>
        <h3 className="mt-6 flex items-center gap-2 border-t border-line pt-5 text-sm font-semibold"><Sigma size={16} className="text-brand"/> Logit breakdown</h3>
        <dl className="mt-4 space-y-3 text-sm">
          <div className="flex justify-between gap-2"><dt className="text-muted">Intercept</dt><dd className="font-mono">{signed(data.intercept)}</dd></div>
          <div className="flex justify-between gap-2"><dt className="text-muted">Shown features</dt><dd className="font-mono">{signed(visible)}</dd></div>
          {hidden > 0 && <div className="flex justify-between gap-2"><dt className="text-muted">Other features ({hidden})</dt><dd className="font-mono">{signed(remainder)}</dd></div>}
          <div className="flex justify-between gap-2 border-t border-line pt-3"><dt>Total logit</dt><dd className="font-mono text-brand">{signed(data.logit)}</dd></div>
        </dl>
        <p className="mt-4 text-xs leading-5 text-muted">The sigmoid of the full logit gives the score. It is not a calibrated probability.</p>
      </Card>
    </div>
  )
}
