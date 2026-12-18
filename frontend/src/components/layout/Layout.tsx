import { useEffect, useRef, useState } from 'react'
import { Link, NavLink, Outlet, useLocation } from 'react-router-dom'
import { ArrowUpRight, BookOpen, Menu, PanelLeft, RefreshCw, X } from 'lucide-react'
import { cn } from '../../utils/cn'
import { base, pages, repo } from '../../navigation'

function Connection() {
  const [status, setStatus] = useState('Checking')
  const [attempt, setAttempt] = useState(0)
  useEffect(() => {
    const controller = new AbortController()
    const check = async () => {
      try {
        const res = await fetch(base + '/health', {
          signal: AbortSignal.any([controller.signal, AbortSignal.timeout(4000)]),
          cache: 'no-store',
        })
        const data = res.ok && await res.json()
        if (!controller.signal.aborted)
          setStatus(data.status === 'healthy' && data.model_loaded === true ? 'Online' : 'Offline')
      } catch {
        if (!controller.signal.aborted) setStatus('Offline')
      }
    }
    void check()
    const id = window.setInterval(check, 30000)
    return () => { controller.abort(); clearInterval(id) }
  }, [attempt])
  return (
    <button type="button" title="Check API connection" onClick={() => {
      setStatus('Checking')
      setAttempt(n => n + 1)
    }} className="flex cursor-pointer items-center gap-2 py-3 text-xs text-muted hover:text-ink">
      <span className={cn('size-2 rounded-full bg-muted', status === 'Online' && 'bg-benign', status === 'Offline' && 'bg-amber-400')} />
      <span aria-live="polite">API {status}</span>
      <RefreshCw size={13} aria-hidden="true" />
    </button>
  )
}

function Sidebar({ compact = false, close }: { compact?: boolean; close?: () => void }) {
  return (
    <div className="flex h-full flex-col overflow-y-auto bg-panel">
      <div className="flex min-h-19 items-center gap-2 px-5">
        <Link to="/" onClick={close} aria-label="PromptGuard Lab home" className="flex items-center gap-2.5 text-lg font-bold tracking-tight">
          <svg aria-hidden="true" viewBox="0 0 32 36" className="w-8 shrink-0 fill-none stroke-brand" strokeWidth="2.5" strokeLinejoin="round">
            <path d="M16 2 30 7v10q0 10-14 17Q2 27 2 17V7Z" />
            <path d="m9 12 6 5-6 5m8 0h7" />
          </svg>
          {!compact && 'PromptGuard Lab'}
        </Link>
        {close && <button className="ml-auto p-2" aria-label="Close navigation" onClick={close}><X size={20}/></button>}
      </div>
      <nav aria-label="Workspace" className="space-y-1 px-3 pt-7">
        {!compact && <p className="mb-4 px-3 font-mono text-[11px] tracking-widest text-muted">WORKSPACE</p>}
        {pages.map(({ path, title, icon: Icon }) => (
          <NavLink key={path} to={path} end title={title} aria-label={title} onClick={close}
            className={({ isActive }) => cn('flex min-h-11 items-center gap-3 rounded-lg px-3 text-sm font-medium text-muted hover:bg-raised hover:text-ink', compact && 'justify-center', isActive && 'bg-brand/10 text-brand hover:text-brand')}>
            <Icon size={19}/>{!compact && title}
          </NavLink>
        ))}
      </nav>
      <div className="mt-auto p-3 pt-10">
        <a href={base + '/docs'} target="_blank" rel="noreferrer" title="API Documentation" aria-label="API Documentation"
          className="flex items-center gap-3 border-t border-line px-3 py-5 text-sm text-muted hover:text-brand">
          <BookOpen size={18}/>{!compact && <>API Documentation <ArrowUpRight size={15}/></>}
        </a>
      </div>
    </div>
  )
}

export function Layout() {
  const dialog = useRef<HTMLDialogElement>(null)
  const [compact, setCompact] = useState(false)
  const { pathname } = useLocation()
  const title = pages.find(p => p.path === pathname)?.title ?? 'Overview'
  useEffect(() => {
    document.title = title + ' · PromptGuard Lab'
    dialog.current?.close()
    window.scrollTo(0, 0)
  }, [title])
  useEffect(() => {
    const desktop = window.matchMedia('(min-width: 64rem)')
    const close = () => { if (desktop.matches) dialog.current?.close() }
    desktop.addEventListener('change', close)
    return () => desktop.removeEventListener('change', close)
  }, [])
  return (
    <div className="flex min-h-dvh">
      <aside className={cn('sticky top-0 hidden h-dvh shrink-0 border-r border-line lg:block', compact ? 'w-19' : 'w-64')}>
        <Sidebar compact={compact}/>
      </aside>
      <dialog ref={dialog} aria-label="Navigation" onClick={e => { if (e.target === e.currentTarget) e.currentTarget.close() }}
        className="fixed inset-y-0 left-0 m-0 h-dvh max-h-none w-72 max-w-[94vw] bg-panel text-ink backdrop:bg-black/60">
        <Sidebar close={() => dialog.current?.close()}/>
      </dialog>
      <div className="min-w-0 flex-1">
        <header className="flex h-17 items-center gap-2 border-b border-line px-3 sm:gap-5 sm:px-8">
          <button aria-label="Open navigation" className="p-2 lg:hidden" onClick={() => dialog.current?.showModal()}><Menu size={21}/></button>
          <button aria-label={compact ? 'Expand sidebar' : 'Collapse sidebar'} aria-expanded={!compact}
            className="hidden cursor-pointer p-2 text-muted hover:text-ink lg:block" onClick={() => setCompact(!compact)}><PanelLeft size={19}/></button>
          <span className="min-w-0 flex-1 truncate text-sm font-medium">{title}</span>
          <Connection />
          <a href={repo} target="_blank" rel="noreferrer" className="flex items-center gap-1 border-l border-line pl-2 text-xs text-muted hover:text-brand sm:pl-5">GitHub <ArrowUpRight size={14}/></a>
        </header>
        <main className="mx-auto w-full max-w-6xl px-4 py-7 sm:px-9 sm:py-10"><Outlet/></main>
      </div>
    </div>
  )
}
