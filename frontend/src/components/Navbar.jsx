import React from 'react'

const NAV_ITEMS = [
  { id: 'home', label: 'Home' },
  { id: 'predict', label: 'Upload & Predict' },
  { id: 'evaluation', label: 'Model Evaluation' },
  { id: 'about', label: 'About & Paper' },
]

export default function Navbar({ page, setPage, user, onLogout, health }) {
  return (
    <header className="navbar">
      <div className="brand" style={{ cursor: 'pointer' }} onClick={() => setPage('home')}>
        <span className="brand-badge">RoadVision AI</span>
        <span>Road Damage &amp; Maintenance Prioritisation</span>
      </div>

      <nav className="nav-links">
        {NAV_ITEMS.map((item) => (
          <button
            key={item.id}
            className={`nav-btn ${page === item.id ? 'active' : ''}`}
            onClick={() => setPage(item.id)}
          >
            {item.label}
          </button>
        ))}

        <span
          className={`badge ${health?.model_loaded ? 'badge-low' : 'badge-high'}`}
          title={health?.model_name || 'Backend Status'}
          style={{ marginLeft: '0.25rem' }}
        >
          {health?.model_loaded ? 'API Ready' : 'API Connecting'}
        </span>

        {user ? (
          <>
            <span style={{ fontSize: '0.82rem', color: 'var(--text-muted)', marginLeft: '0.35rem' }}>
              {user.name}
            </span>
            <button className="nav-btn danger" onClick={onLogout}>
              Logout
            </button>
          </>
        ) : (
          <>
            <button
              className={`nav-btn ${page === 'login' ? 'active' : ''}`}
              onClick={() => setPage('login')}
            >
              Login
            </button>
            <button
              className={`nav-btn ${page === 'register' ? 'active' : ''}`}
              onClick={() => setPage('register')}
            >
              Register
            </button>
          </>
        )}
      </nav>
    </header>
  )
}
