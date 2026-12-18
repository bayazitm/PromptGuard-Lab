import { Explainability } from './pages/Explainability'
import { useState } from 'react'
import { Scanner } from './pages/Scanner'
import { BrowserRouter, Navigate, Route, Routes } from 'react-router-dom'
import { Layout } from './components/layout/Layout'
import { Overview } from './pages/Overview'
import { Tool } from './pages/Tool'

export default function App() {
  const [draft, setDraft] = useState('')
  return (
    <BrowserRouter>
      <Routes>
        <Route element={<Layout />}>
          <Route index element={<Overview />} />
          <Route path="scanner" element={<Scanner onExplain={setDraft} />} />
          <Route path="explain" element={<Explainability initialText={draft} clearDraft={setDraft} />} />
          <Route path="batch" element={<Tool key="batch" endpoint="batch" />} />
          <Route path="performance" element={<Tool key="metrics" endpoint="metrics" />} />
          <Route path="*" element={<Navigate replace to="/" />} />
        </Route>
      </Routes>
    </BrowserRouter>
  )
}
