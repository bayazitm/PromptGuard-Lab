import { useState } from 'react'
import { Crosshair, Focus, Radar, Scale } from 'lucide-react'
import { Card } from '../ui/Card'
import { cn } from '../../utils/cn'
import type { ModelMetrics } from '../../types/api'

const metrics = [
  { key: 'accuracy', label: 'Accuracy', icon: Crosshair, hint: 'All prompts classified correctly' },
  { key: 'precision', label: 'Precision', icon: Focus, hint: 'Flagged prompts that were injections' },
  { key: 'recall', label: 'Recall', icon: Radar, hint: 'Actual injections detected' },
  { key: 'f1_score', label: 'F1-score', icon: Scale, hint: 'Harmonic mean of precision and recall' },
] as const

function sourceName(source: string) {
  if (source === 'overall') return 'All datasets'
  if (source === 'deepset') return 'Deepset'
  if (source === 'prompt_injection_detection') return 'Prompt Injection Detection'
  return source
}

const percent = (n: number) => (100 * n).toFixed(2) + '%'
const count = (n: number) => n.toLocaleString('en-US')

export function Evaluation({ report }: { report: ModelMetrics }) {
  const [source, setSource] = useState(report.overall.source)
  const [metric, setMetric] = useState<(typeof metrics)[number]>(metrics[0])
  const rows = [report.overall, ...report.datasets]
  const selected = rows.find(r => r.source === source) ?? report.overall
  const matrix = selected.confusion_matrix
  const cell = 'w-[36%] rounded-lg py-4 font-mono text-xl font-medium sm:text-2xl'
  return (
    <>
      <div className="mb-5 flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap items-baseline gap-x-3 gap-y-1">
          <h2 className="font-semibold">Held-out test results</h2>
          <span className="text-sm text-muted" aria-live="polite">{count(selected.samples)} prompts</span>
        </div>
        <select aria-label="Evaluation dataset" value={source} onChange={e => setSource(e.target.value)}
          className="max-w-full cursor-pointer rounded-lg border border-line bg-panel px-3 py-2 text-sm">
          {rows.map(r => <option key={r.source} value={r.source}>{sourceName(r.source)}</option>)}
        </select>
      </div>
      <div className="grid grid-cols-2 gap-3 sm:gap-4 md:grid-cols-4" role="group" aria-label="Select a comparison metric">
        {metrics.map(item => (
          <button key={item.key} aria-pressed={metric.key === item.key} onClick={() => setMetric(item)}
            className={cn('cursor-pointer rounded-panel border border-line bg-panel p-4 text-left hover:border-brand/60 sm:p-5',
              metric.key === item.key && 'border-brand/60 bg-brand/5')}>
            <span className="flex items-center justify-between gap-1 text-sm text-muted">
              {item.label}<item.icon className={metric.key === item.key ? 'text-brand' : 'text-muted'} size={17}/>
            </span>
            <span className="mt-3 block font-mono text-2xl font-semibold tracking-tight sm:text-3xl">{percent(selected.metrics[item.key])}</span>
          </button>
        ))}
      </div>
      <div className="mt-5 grid gap-5 xl:grid-cols-[1.15fr_1fr]">
        <Card className="min-w-0" aria-live="polite">
          <h2 className="font-semibold">{metric.label} by dataset</h2>
          <p className="mt-1 text-sm text-muted">{metric.hint}</p>
          <div className="mt-5 space-y-2">
            {rows.map(r => (
              <button key={r.source} aria-pressed={r.source === source} onClick={() => setSource(r.source)}
                className="block w-full cursor-pointer rounded-md py-2 text-left text-sm hover:text-brand">
                <span className="mb-2 flex items-center justify-between gap-2">
                  {sourceName(r.source)}
                  <span className="font-mono">{percent(r.metrics[metric.key])}</span>
                </span>
                <span className="block h-2.5 rounded-full bg-raised">
                  <span className={cn('block h-full rounded-full bg-slate-500', r.source === source && 'bg-brand')}
                    style={{ width: percent(r.metrics[metric.key]) }}/>
                </span>
              </button>
            ))}
          </div>
          <div className="mt-2 flex justify-between font-mono text-xs text-muted"><span>0%</span><span>50%</span><span>100%</span></div>
        </Card>
        <Card className="min-w-0">
          <h2 className="font-semibold">Confusion matrix</h2>
          <p className="mt-1 text-sm text-muted">Actual rows · Predicted columns</p>
          <table className="mt-4 -ml-1 w-full table-fixed border-separate border-spacing-1 text-center text-xs text-muted sm:text-sm">
            <caption className="sr-only">Confusion matrix for {sourceName(source)}</caption>
            <thead><tr><td/><th scope="col" className="w-[36%] py-2 font-medium">Benign</th><th scope="col" className="w-[36%] font-medium">Injection</th></tr></thead>
            <tbody>
              <tr>
                <th scope="row" className="text-left font-medium">Benign</th>
                <td className={cn(cell, 'bg-brand/15 text-brand')}>{count(matrix.true_negatives)}</td>
                <td className={cn(cell, 'bg-injection/10 text-injection')}>{count(matrix.false_positives)}</td>
              </tr>
              <tr>
                <th scope="row" className="text-left font-medium">Injection</th>
                <td className={cn(cell, 'bg-injection/10 text-injection')}>{count(matrix.false_negatives)}</td>
                <td className={cn(cell, 'bg-brand/15 text-brand')}>{count(matrix.true_positives)}</td>
              </tr>
            </tbody>
          </table>
          <p className="mt-4 text-sm text-muted">{count(matrix.false_negatives)} missed injections · {count(matrix.false_positives)} false alarms</p>
        </Card>
      </div>
    </>
  )
}
