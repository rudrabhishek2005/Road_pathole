import React, { useState } from 'react'
import { loginUser, registerUser } from '../services/api'

export default function AuthPage({ mode, setPage, onAuthSuccess }) {
  const isRegister = mode === 'register'
  const [name, setName] = useState('')
  const [email, setEmail] = useState(isRegister ? '' : 'inspector@roadvision.ai')
  const [password, setPassword] = useState(isRegister ? '' : 'RoadVision@2026')
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')

  const handleSubmit = async (e) => {
    e.preventDefault()
    setLoading(true)
    setError('')
    try {
      const data = isRegister
        ? await registerUser(name, email, password)
        : await loginUser(email, password)
      onAuthSuccess(data)
    } catch (err) {
      setError(err.message)
    } finally {
      setLoading(false)
    }
  }

  return (
    <div style={{ maxWidth: '440px', margin: '2rem auto' }}>
      <div className="card">
        <h2 style={{ marginBottom: '0.4rem' }}>{isRegister ? 'Create Inspector Account' : 'Inspector Sign In'}</h2>
        <p style={{ color: 'var(--text-muted)', fontSize: '0.88rem', marginBottom: '1rem' }}>
          {isRegister
            ? 'Register to submit road inspections and manage GIS maintenance priorities.'
            : 'Demo credentials pre-filled for quick access.'}
        </p>

        {error && <div className="alert-error">{error}</div>}

        <form onSubmit={handleSubmit} style={{ display: 'flex', flexDirection: 'column', gap: '0.85rem' }}>
          {isRegister && (
            <div>
              <label style={{ fontSize: '0.82rem', color: 'var(--text-muted)' }}>Full Name</label>
              <input
                className="input"
                type="text"
                required
                value={name}
                onChange={(e) => setName(e.target.value)}
                placeholder="Chakrala Nikitha"
              />
            </div>
          )}

          <div>
            <label style={{ fontSize: '0.82rem', color: 'var(--text-muted)' }}>Email Address</label>
            <input
              className="input"
              type="email"
              required
              value={email}
              onChange={(e) => setEmail(e.target.value)}
              placeholder="inspector@roadvision.ai"
            />
          </div>

          <div>
            <label style={{ fontSize: '0.82rem', color: 'var(--text-muted)' }}>Password</label>
            <input
              className="input"
              type="password"
              required
              minLength={6}
              value={password}
              onChange={(e) => setPassword(e.target.value)}
              placeholder="Minimum 6 characters"
            />
          </div>

          <button type="submit" className="btn btn-primary" disabled={loading}>
            {loading ? 'Submitting...' : isRegister ? 'Register Account' : 'Sign In'}
          </button>
        </form>

        <p style={{ marginTop: '1rem', fontSize: '0.86rem', color: 'var(--text-muted)', textAlign: 'center' }}>
          {isRegister ? 'Already have an account? ' : 'Need an inspector account? '}
          <a
            href="#auth"
            onClick={(e) => {
              e.preventDefault()
              setPage(isRegister ? 'login' : 'register')
            }}
          >
            {isRegister ? 'Login' : 'Register'}
          </a>
        </p>
      </div>
    </div>
  )
}
