import { Link } from 'react-router-dom'
import { ArrowUpRight, RefreshCw, ScanLine } from 'lucide-react'
import { Evaluation } from '../components/overview/Evaluation'
import { Button } from '../components/ui/Button'
import { useOverview } from '../hooks/useOverview'
import { pages } from '../navigation'

export function Overview() {
  const { state, reload } = useOverview()
  return (
    <>
      <div className="mb-7 flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-3xl font-semibold tracking-tight sm:text-4xl">Security overview</h1>
          <p className="mt-2 text-sm text-muted">Model evaluation on a fixed test set, independent of dashboard activity.</p>
        </div>
        <Link to="/scanner" className="flex items-center gap-2 rounded-lg bg-brand px-5 py-3 text-sm font-semibold text-canvas hover:bg-teal-300"><ScanLine size={18}/> Scan prompt</Link>
      </div>
      {state.phase === 'loading' && <p role="status" className="py-10 text-muted">Loading model and test results…</p>}
      {state.phase === 'error' && (
        <div role="alert" className="rounded-panel border border-line bg-panel p-6">
          <h2 className="font-semibold">Evaluation unavailable</h2>
          <p className="mt-2 mb-4 text-sm text-muted">{state.message}</p>
          <Button variant="secondary" onClick={reload}><RefreshCw size={16}/> Retry</Button>
        </div>
      )}
      {state.phase === 'ready' && (
        <>
          <div className="mb-7 flex flex-wrap items-center gap-x-5 gap-y-2 border-y border-line py-4 text-sm text-muted">
            <span className="font-medium text-ink capitalize">{state.model.classifier.replaceAll('_', ' ')} <span className="font-mono text-brand">v{state.model.version}</span></span>
            <span>{state.model.features.method === 'word_tfidf' ? 'Word TF-IDF' : state.model.features.method}</span>
            <span>{state.model.features.feature_count.toLocaleString('en-US')} features</span>
            <span>Threshold: {Number((state.model.decision_threshold * 100).toFixed(2))}%</span>
            <button onClick={reload} aria-label="Refresh evaluation" title="Refresh evaluation" className="ml-auto cursor-pointer p-1 hover:text-brand"><RefreshCw size={16}/></button>
          </div>
          <Evaluation report={state.report}/>
        </>
      )}
      <h2 className="mt-7 mb-4 font-semibold">Analysis tools</h2>
      <div className="grid gap-3 md:grid-cols-3">
        {pages.slice(2).map(({ title, path, icon: Icon }) => (
          <Link key={path} to={path} className="flex items-center gap-3 rounded-xl border border-line bg-panel p-4 text-sm font-medium hover:border-brand/60">
            <Icon size={19} className="shrink-0 text-brand"/>{title}<ArrowUpRight size={16} className="ml-auto shrink-0 text-muted"/>
          </Link>
        ))}
      </div>
    </>
  )
}
