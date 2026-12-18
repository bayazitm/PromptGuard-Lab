import { LayoutDashboard, ScanLine, Layers, ChartColumn, Fingerprint } from 'lucide-react'

export const base = (import.meta.env.VITE_API_URL || 'http://127.0.0.1:8000').replace(/\/+$/, '')
export const repo = 'https://github.com/bayazitm/PromptGuard-Lab'
export const pages = [
  { path: '/', title: 'Overview', icon: LayoutDashboard },
  { path: '/scanner', title: 'Prompt Scanner', icon: ScanLine },
  { path: '/explain', title: 'Explainability', icon: Fingerprint },
  { path: '/batch', title: 'Batch Analysis', icon: Layers },
  { path: '/performance', title: 'Model Performance', icon: ChartColumn },
]
