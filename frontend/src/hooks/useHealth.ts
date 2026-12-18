import { useEffect, useState } from 'react'
import { promptguard } from '../services/promptguard'

export function useHealth() {
  const [status, setStatus] = useState<'Checking' | 'Online' | 'Offline'>('Checking')
  const [attempt, setAttempt] = useState(0)

  useEffect(() => {
    const controller = new AbortController()
    const { signal } = controller
    async function check() {
      try {
        const data = await promptguard.health(signal)
        if (!signal.aborted) {
          setStatus(data.status === 'healthy' && data.model_loaded === true ? 'Online' : 'Offline')
        }
      } catch {
        if (!signal.aborted) setStatus('Offline')
      }
    }
    void check()
    const id = window.setInterval(check, 30000)
    return () => {
      controller.abort()
      window.clearInterval(id)
    }
  }, [attempt])

  function refresh() {
    setStatus('Checking')
    setAttempt(n => n + 1)
  }

  return { status, refresh }
}
