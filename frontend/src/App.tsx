import { BrowserRouter, Navigate, Route, Routes } from 'react-router-dom'
import { Layout } from './components/layout/Layout'
import { Overview } from './pages/Overview'
import { Tool } from './pages/Tool'

export default function App() {
  return (
    <BrowserRouter>
      <Routes>
        <Route element={<Layout />}>
          <Route index element={<Overview />} />
          <Route path="scanner" element={<Tool key="predict" endpoint="predict" />} />
          <Route path="explain" element={<Tool key="explain" endpoint="explain" />} />
          <Route path="batch" element={<Tool key="batch" endpoint="batch" />} />
          <Route path="performance" element={<Tool key="metrics" endpoint="metrics" />} />
          <Route path="*" element={<Navigate replace to="/" />} />
        </Route>
      </Routes>
    </BrowserRouter>
  )
}
