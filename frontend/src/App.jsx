import React, { useEffect, useState } from 'react'
import Navbar from './components/Navbar'
import HomePage from './pages/HomePage'
import PredictPage from './pages/PredictPage'
import EvaluationPage from './pages/EvaluationPage'
import AuthPage from './pages/AuthPage'
import AboutPage from './pages/AboutPage'
import { getHealth, getMetrics } from './services/api'

export default function App() {
  const [page, setPage] = useState('home')
  const [health, setHealth] = useState(null)
  const [metrics, setMetrics] = useState(null)
  const [metricsLoading, setMetricsLoading] = useState(true)
  const [metricsError, setMetricsError] = useState('')
  const [user, setUser] = useState(() => {
    try {
      const saved = localStorage.getItem('roadvision_user')
      return saved ? JSON.parse(saved) : null
    } catch {
      return null
    }
  })

  useEffect(() => {
    getHealth().then(setHealth).catch(() => {})
    setMetricsLoading(true)
    getMetrics()
      .then((d) => {
        setMetrics(d)
        setMetricsError('')
      })
      .catch((err) => setMetricsError(err.message))
      .finally(() => setMetricsLoading(false))
  }, [])

  const handleAuthSuccess = (data) => {
    localStorage.setItem('roadvision_token', data.token)
    localStorage.setItem('roadvision_user', JSON.stringify(data.user))
    setUser(data.user)
    setPage('home')
  }

  const handleLogout = () => {
    localStorage.removeItem('roadvision_token')
    localStorage.removeItem('roadvision_user')
    setUser(null)
    setPage('login')
  }

  return (
    <div className="app-shell">
      <Navbar page={page} setPage={setPage} user={user} onLogout={handleLogout} health={health} />
      <main className="container">
        {page === 'home' && <HomePage metrics={metrics} health={health} setPage={setPage} />}
        {page === 'predict' && <PredictPage />}
        {page === 'evaluation' && (
          <EvaluationPage metrics={metrics} loading={metricsLoading} error={metricsError} />
        )}
        {page === 'about' && <AboutPage />}
        {(page === 'login' || page === 'register') && (
          <AuthPage mode={page} setPage={setPage} onAuthSuccess={handleAuthSuccess} />
        )}
      </main>
      <footer className="footer">
        RoadVision AI &bull; Flask + PyTorch + React/Vite &bull; Road Damage Detection &amp; Maintenance Prioritisation
      </footer>
    </div>
  )
}
